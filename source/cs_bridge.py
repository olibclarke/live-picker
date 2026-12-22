#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Move micrographs and reviewed coordinates between CryoSPARC v5 and the local picker.

  python cs_bridge.py export P1 J9 ./sample --limit 3 --diameter 550
  python cs_bridge.py export P1 J9:exposures ./sample2 --bin 8 --masks J9 --denoised J10 --references J12 --refine-centres
  python cs_bridge.py publish P1 W5 ./sample ./picks.json
  python cs_bridge.py publish P1 W5 ./sample ./picks.json --publish

Publish checks the source and destination without creating anything by default.
Only --publish creates a new External location output. No extraction or Live edits.
Use a matching cryosparc-tools v5 release, NumPy, SciPy, mrcfile and Pillow.
"""
import argparse
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
import warnings

import numpy as np


RAW = "micrograph_blob"
DENOISED = "micrograph_blob_denoised"
NATIVE = {"carbongold", "intrinsicice", "extrinsicice"}
MAX_SAMPLE_IMAGES = 256


def ident(value, prefix):
    number = str(value).upper().removeprefix(prefix)
    if not re.fullmatch(r"[1-9][0-9]*", number):
        raise ValueError(f"Expected {prefix} followed by a positive integer")
    return prefix + number


def uid(value):
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value) or int(value) >= 2**64:
        raise ValueError("Micrograph UIDs must be decimal uint64 strings")
    return value


def positive(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {field}")
    return value


def read_json(path):
    return Path(path).expanduser().read_text(encoding="utf-8")


@dataclass(frozen=True)
class Login:
    """Select exactly one cryosparc-tools session, including for later batch calls."""
    url: str
    email: str
    failure = "CryoSPARC connection failed. Check the server and VPN, or restart with --login to renew the session."

    def open(self, client_type):
        # Never mix an ambient password, host or different saved account
        # into the selected session, even after that session expires.
        return client_type(base_url=self.url, email=self.email,
                           password=None, host=None, base_port=None)


_login_lock = Lock()


def client(instance_info, *, masks=False):
    """Check account, health and version without opening a project or creating jobs."""
    worker = os.environ.get("LIVE_PICKER_SERVER_WORKER") == "1"
    if worker:
        # A missing login must never fall through to either instance_info.json
        # or the SDK's saved CLI account, even if one exists in this HOME.
        from server_auth import _WorkerLogin
        if type(instance_info) is not _WorkerLogin:
            raise RuntimeError(_WorkerLogin.failure)
    try:
        from cryosparc.tools import CryoSPARC
    except ImportError:
        raise RuntimeError("Install the cryosparc-tools release matching your v5 server") from None
    try:
        if worker:
            # Worker logins use a token in memory and never read the SDK token store.
            cs = instance_info.open(CryoSPARC)
        else:
            # catch_warnings changes process-wide state on Python 3.11/3.12.
            with _login_lock, warnings.catch_warnings():
                # SDK validation warnings can contain values from the token store.
                warnings.filterwarnings("ignore", category=UserWarning, module=r"cryosparc\.auth")
                if isinstance(instance_info, Login):
                    cs = instance_info.open(CryoSPARC)
                else:
                    settings = json.loads(read_json(instance_info))
                    if not (settings.get("host") or settings.get("base_url")):
                        raise ValueError("Missing server in settings")
                    cs = CryoSPARC(**settings)
        # test_connection() prints the server URL. Call its health endpoint
        # directly so overlapping requests never swap or close sys.stdout.
        if cs.api.health() != "OK":
            raise RuntimeError()
        version = str(cs.api.config.get_version())
    except Exception:
        if isinstance(instance_info, Login):
            raise RuntimeError(instance_info.failure) from None
        raise RuntimeError("CryoSPARC connection failed. Check --instance-info and the server connection.") from None
    match = re.match(r"v?5\.(\d+)", version)
    if not match or (masks and int(match[1]) < 1):
        raise RuntimeError("Use CryoSPARC v5 with matching tools. Native junk masks require v5.1 or newer.")
    return cs, version


def list_projects(*, instance_info=None):
    """Return only project IDs and titles visible to the selected CryoSPARC account."""
    if instance_info is None:
        instance_info = Path.home() / "instance_info.json"
    cs, _ = client(instance_info)
    projects = {}
    try:
        # find_projects() paginates as the signed-in user. Never share this
        # result across sessions or fetch a separate project for every row.
        for project in cs.find_projects():
            key = project.uid
            if isinstance(key, str) and re.fullmatch(r"P[1-9][0-9]*", key):
                projects[key] = (project.title or "").strip()
    except Exception:
        # SDK errors can include server details, even on a later page.
        raise RuntimeError("Could not list CryoSPARC projects. Enter a project ID or try again.") from None
    return [dict(project=key, title=projects[key]) for key in sorted(projects, key=lambda p: int(p[1:]))]


def connect(options):
    cs, version = client(options.instance_info, masks=getattr(options, "masks", None))
    if getattr(options, "auto_masks", False):
        options.native_masks_available = int(re.match(r"v?5\.(\d+)", version)[1]) >= 1
    print(f"CryoSPARC {version}", flush=True)
    return cs.find_project(options.project)


def columns(ds):
    return set(ds.fields() if hasattr(ds, "fields") else ds.keys())


class OutputChoice(ValueError):
    """Multiple valid groups. Browser probes can request a choice before any image reads."""
    def __init__(self, job, field, groups):
        choices = [dict(endpoint=f"{job.uid}:{key}", count=job.outputs[key].num_items)
                   for key in groups]
        self.prompt = dict(field=field, job=job.uid, choices=choices)
        super().__init__(f"Choose a {job.uid} output. Compatible outputs are " +
                         ", ".join(item["endpoint"] for item in choices))


def source(project, endpoint, kind, required, optional=(), *, field="job", auto_masks=False, review_ctf=False):
    job_id, _, name = endpoint.partition(":")
    job = project.find_job(ident(job_id, "J"))
    matches = {}
    for group, spec in job.outputs.items():
        present = {slot.name for slot in (*spec.slots, *spec.results)}
        if spec.type == kind and spec.num_items != 0 and set(required) <= present:
            matches[group] = present
    if not name and len(matches) == 1:
        name = next(iter(matches))
    if not name and len(matches) > 1 and __name__ == "__main__" and sys.stdin.isatty():
        print(f"Select a {kind} output for {job.uid}")
        for i, key in enumerate(matches, 1):
            print(i, key, job.outputs[key].num_items)
        answer = input("Output number or name (Enter cancels) ").strip()
        name = dict(enumerate(matches, 1)).get(int(answer), "") if answer.isdecimal() else answer
    elif not name and len(matches) > 1:
        raise OutputChoice(job, field, matches)
    if name not in matches:
        if not matches:
            raise ValueError(f"{job.uid} has no nonempty {kind} output containing {', '.join(required)}.")
        choices = ", ".join(f"{job.uid}:{key}" for key in matches) or "none"
        raise ValueError(f"Select an output containing {', '.join(required)}. Compatible outputs are {choices}")
    slots = [s for s in (*required, *optional) if s in matches[name]]
    def load_slots(requested):
        # A broken optional CTF passthrough must not disable a usable image
        # source, denoising, or masks. Keep production and publish reads strict.
        if review_ctf and "ctf" in matches[name]:
            try:
                return job.load_output(name, slots=requested+["ctf"])
            except Exception:
                pass
        return job.load_output(name, slots=requested)

    mask_warning = None
    if auto_masks and "annotation_blob" in matches[name]:
        # Only request annotations on the chosen exposure group. An absent
        # optional result must never change which micrographs we load.
        mask_slots = ["annotation_blob"]
        if "junk_mask_params" in matches[name]:
            mask_slots.append("junk_mask_params")
        try:
            data = load_slots(slots+mask_slots)
        except Exception:
            data = load_slots(slots)
            mask_warning = "Could not load annotation metadata. Continuing without automatic junk masks."
        if "annotation_blob/is_annotated" not in columns(data):
            mask_warning = "Missing annotation metadata. Continuing without automatic junk masks."
    else:
        data = load_slots(slots)
    ids = np.asarray(data["uid"])
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or (ids < 0).any() or np.unique(ids).size != len(ids):
        raise ValueError(f"Invalid or duplicate UIDs in {job.uid}:{name}")
    return SimpleNamespace(job=job, group=name, endpoint=f"{job.uid}:{name}", data=data,mask_warning=mask_warning,
                           rows={str(int(u)): i for i, u in enumerate(ids)} if kind == "exposure" else {})


def geometry(ds, i, slot=RAW):
    shape = tuple(map(int, ds[slot+"/shape"][i]))
    idx = int(ds[slot+"/idx"][i])
    path = os.fsdecode(ds[slot+"/path"][i])
    pixel = positive(float(ds[slot+"/psize_A"][i]), "pixel size")
    if len(shape) != 2 or min(shape) <= 0 or not path or idx < 0:
        raise ValueError("Invalid micrograph dimensions, path or stack index")
    return dict(file=path, idx=idx, native_shape=list(shape), native_psize_A=pixel)


def same_exposure(row, ds, i):
    g = geometry(ds, i)
    if (any(row[k] != g[k] for k in ("file", "idx", "native_shape"))
            or not math.isclose(row["native_psize_A"], g["native_psize_A"], rel_tol=1e-6)):
        raise ValueError(f"Aligned image changed or mismatched for UID {row['uid']}")


def validate_denoised_mapping(project, raw, denoised, *, automatic=False):
    """Check plane identity across UIDs before sampling, training or publishing.

    Different indices of one stack are valid. A complete passthrough may
    be ignored during automatic discovery, but a mixed source is ambiguous.
    Compare metadata only, including CryoSPARC's '>' project-relative paths.
    """
    root = None

    def planes(src, slot):
        nonlocal root
        paths, indices = src.data[slot+"/path"], src.data[slot+"/idx"]
        for key, i in src.rows.items():
            name = os.fsdecode(paths[i]).removeprefix(">")
            if not name or int(indices[i]) < 0:
                raise ValueError(f"Invalid {slot} path or stack index in {src.endpoint} at source index {i}.")
            name = os.path.normpath(name)
            if os.path.isabs(name):
                if root is None:
                    root = os.path.normpath(project.dir).rstrip(os.sep) + os.sep
                name = name.removeprefix(root)
            yield key, (name, int(indices[i]))

    aligned = dict(planes(raw, RAW))
    raw_planes = set(aligned.values())
    if denoised is not raw:
        # Even shared UIDs can point to distinct raw files in the two jobs.
        raw_planes.update(plane for _, plane in planes(denoised, RAW))
    passthrough = automatic
    seen = {}
    alias = None
    for key, plane in planes(denoised, DENOISED):
        i = denoised.rows[key]
        if plane in seen:
            raise ValueError(f"{denoised.endpoint} uses the same denoised image for source indices "
                             f"{seen[plane]} and {i}. Check the denoised job or use raw images.")
        seen[plane] = i
        passthrough = passthrough and aligned.get(key) == plane
        if plane in raw_planes:
            alias = i
    if alias is not None:
        if passthrough:
            return False
        raise ValueError(f"{denoised.endpoint} points to an aligned raw image at denoised source "
                         f"index {alias}. Check the denoised job or use raw images.")
    return True


def _completed(src):
    """Identify the completed job run without any per-image filesystem access."""
    model = getattr(src.job, "model", None)
    status = getattr(src.job, "status", None) or getattr(model, "status", None)
    if status != "completed":
        if status in ("killed", "failed", "aborted", "stopped", "kill_requested"):
            raise InterruptedError(f"CryoSPARC job {src.job.uid} is {status}")
        raise ValueError(f"Choose a completed source. Status of {src.endpoint} is {status or 'unknown'}.")
    revision = {}
    count = getattr(model, "completed_count", None)
    if type(count) is int:
        revision["completed_count"] = count
    stamp = getattr(model, "completed_at", None)
    if isinstance(stamp, datetime):
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(timezone.utc)
        stamp = stamp.isoformat()
    if isinstance(stamp, str) and stamp:
        revision["completed_at"] = stamp
    return revision


def _revisions(raw, denoised):
    revisions = {}
    for parent in (raw, denoised):
        if parent is not None and (revision := _completed(parent)):
            revisions[parent.endpoint] = revision
    return revisions


def check_extent(native, denoised):
    pix = denoised["native_psize_A"]
    fov = np.asarray(native["native_shape"])*native["native_psize_A"]
    if not np.allclose(np.asarray(denoised["native_shape"])*pix, fov, rtol=0, atol=pix*1.001):
        raise ValueError("Denoised and native fields of view disagree. Padded images are unsupported.")


def _check_denoised(item, ds, index, *, require_snapshot=True):
    expected = item.get("denoised_input")
    if expected is None and require_snapshot:
        raise ValueError("This older run did not record its denoised source images. Start a new run.")
    info = geometry(ds,index,DENOISED)
    check_extent(item,info)
    if expected is not None and expected != info:
        raise ValueError(f"Denoised image changed for UID {item['uid']}. Start a new run.")
    return info


@contextlib.contextmanager
def _worker_mount(remote, path):
    """Pin mounted files through the final read, including mmap reopens."""
    # Never validate a resolved path then let MRC/NumPy reopen the original
    # name. A path component could have been replaced with a symlink by then.
    with contextlib.ExitStack() as stack:
        def acquire(name, flags, parent=None):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        try:
            directory = acquire(remote, os.O_DIRECTORY)
            for name in path.parts[:-1]:
                directory = acquire(name, os.O_DIRECTORY, directory)
            fd = acquire(path.name, os.O_NONBLOCK | os.O_NOCTTY, directory)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Expected a regular project file")
        except FileNotFoundError:
            yield None  # Unmounted host. Use the signed-in project API.
            return
        except OSError:
            # In particular, don't retry symlink paths through the API.
            raise ValueError("Cannot safely open the mounted project file") from None
        if Path("/proc/self/fd").is_dir():
            yield Path("/proc/self/fd") / str(fd)
        else:
            # /dev/fd on macOS shares offsets across opens, breaking np.load.
            with tempfile.TemporaryDirectory() as temp:
                target = Path(temp)/path.name
                with os.fdopen(fd, "rb", closefd=False) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                yield target


@contextlib.contextmanager
def local_file(project, stored, override):
    """Prefer mounted project files. Fetch one file through the project API if needed."""
    path = Path(stored.removeprefix(">"))
    remote = Path(project.dir)
    worker = os.environ.get("LIVE_PICKER_SERVER_WORKER") == "1"
    if worker and (override is not None or remote.anchor != "/" or not remote.name
                   or ".." in remote.parts or ".." in path.parts
                   or (path.is_absolute() and not path.is_relative_to(remote))):
        raise ValueError("Expected a file inside the CryoSPARC project")
    if path.is_absolute():
        if path.is_relative_to(remote):
            path = path.relative_to(remote)
        elif path.is_file():
            yield path
            return
        else:
            raise ValueError("Absolute file outside the project is unavailable on this host")
    if ".." in path.parts or not path.name:
        raise ValueError("Invalid project-relative path")
    if worker:
        # Avoid a second interpretation by the SDK/HTTP layer.
        name = path.as_posix()
        if (not name.isprintable() or name.startswith(">") or any(c in name for c in "\\%?#")
                or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", name)):
            raise ValueError("Invalid CryoSPARC project path")
        with _worker_mount(remote, path) as local:
            if local is not None:
                yield local
                return
    else:
        local = (override.expanduser() if override else remote)/path
        if local.is_file():
            yield local
            return
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)/path.name
        project.download_file(path.as_posix(), target)
        yield target


# Paired readers may decode independent images concurrently. Keep the SDK
# dataset, project handle and fallback downloads on a serial access path.
_source_lock = Lock()


def _bin_raw(plane, factor):
    """Average complete native bins using the same float32 sums as NumPy."""
    h, w = plane.shape
    bh, bw = h//factor, w//factor
    bins = np.asarray(plane[:bh*factor, :bw*factor]).reshape(bh, factor, bw, factor)
    # With one output column NumPy can collapse both reduction axes.
    # Unusual layouts and large factors also use the original reduction.
    if (not 2 <= factor <= 8 or bw <= 1 or not plane.flags.c_contiguous
            or plane.dtype.kind not in "fiu" or plane.dtype.itemsize > 4):
        return bins.mean((1, 3), dtype=np.float32)

    out = np.empty((bh, bw), dtype=np.float32)
    # Work in short strips so adjacent column reads reuse the same cache
    # lines, including on half-precision memory-mapped micrographs.
    for start in range(0, bh, 32):
        block = bins[start:start+32]
        if factor == 8:
            # NumPy switches to pairwise summation at eight elements.
            pairs = [np.add(block[..., i], block[..., i+1], dtype=np.float32)
                     for i in range(0, 8, 2)]
            span = (pairs[0] + pairs[1]) + (pairs[2] + pairs[3])
        else:
            span = np.add(block[..., 0], block[..., 1], dtype=np.float32)
            for i in range(2, factor):
                np.add(span, block[..., i], out=span, dtype=np.float32)
        span.sum(axis=1, out=out[start:start+32], dtype=np.float32)
    out /= factor*factor
    return out


class UnusableImage(ValueError):
    """The file and geometry were valid, but the input cannot be normalized."""
    problems = {
        "constant": ("Constant pixels", "all pixels are equal"),
        "near_constant": ("Nearly constant pixels", "pixel variation is within float32 rounding error"),
        "nonfinite": ("NaN or infinity", "contains NaN or infinity"),
    }

    def __init__(self, reason, filename=""):
        if not isinstance(reason, str) or reason not in self.problems:
            raise ValueError("Unknown image problem")
        self.reason = reason
        name = f" {Path(filename).name}" if filename else ""
        super().__init__(f"Invalid or constant image{name} ({self.problems[reason][1]}).")


def check_pixels(plane, filename=""):
    # A float32 reduction can give a nonzero standard deviation for a
    # constant plane. Check the actual input range, including NaNs.
    lo, hi = float(plane.min()), float(plane.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise UnusableImage("nonfinite", filename)
    if lo == hi:
        raise UnusableImage("constant", filename)
    # Resampling can introduce a few float32 steps of error on a flat
    # background. Local normalization would amplify that into texture.
    # Compare full range to signal magnitude, never an absolute intensity.
    if hi-lo <= 4 * float(np.finfo(np.float32).eps) * max(abs(lo), abs(hi)):
        raise UnusableImage("near_constant", filename)


@contextlib.contextmanager
def open_mrc(path, filename, *, permissive=False):
    """Map a real-valued MRC. Structural and read errors must stop the run."""
    import mrcfile
    name = Path(filename).name
    try:
        handle = mrcfile.mmap(path, mode="r", permissive=permissive)
    except (ValueError, OverflowError, EOFError, OSError) as exc:
        raise ValueError(f"Cannot read MRC {name}. Check the header, file size and access. "
                         "The file may be truncated.") from exc
    with handle:
        # In permissive mode mrcfile may warn and leave data unset instead
        # of raising on a short file or an unsupported header.
        if handle.data is None or not handle.data.size:
            raise ValueError(f"Cannot read MRC data for {name}. Check for a truncated file or invalid header.")
        if handle.data.dtype.kind not in "fiu":
            raise ValueError(f"Unsupported MRC data type for {name}. Use a real-valued micrograph.")
        yield handle


def load_plane(project, info, native, factor, override, denoised=False):
    h, w = native["native_shape"]
    bh, bw = h//factor, w//factor
    if not min(bh, bw):
        raise ValueError("Binning factor exceeds field dimensions")
    with contextlib.ExitStack() as stack:
        with _source_lock:
            path = stack.enter_context(local_file(project, info["file"], override))
        f = stack.enter_context(open_mrc(path, info["file"], permissive=True))
        plane, idx = f.data, info["idx"]
        if plane.ndim == 3 and idx < len(plane):
            plane = plane[idx]
        elif plane.ndim != 2 or idx:
            raise ValueError(f"Invalid MRC stack index {idx} for {Path(info['file']).name}")
        if list(plane.shape) != info["native_shape"] or tuple(int(getattr(f.header, k)) for k in
                ("mapc","mapr","maps")) != (1,2,3):
            raise ValueError(f"MRC shape or axis order disagrees with the source for {Path(info['file']).name}")
        if denoised:
            from PIL import Image
            check_extent(native,info)
            # Full extents map the same physical field. Exclude the same incomplete
            # right and bottom bins as the native image, including fractional pixels.
            box = (0., 0., plane.shape[1]*bw*factor/w, plane.shape[0]*bh*factor/h)
            result = np.asarray(Image.fromarray(np.asarray(plane, dtype=np.float32)).resize(
                (bw,bh), Image.Resampling.LANCZOS, box=box))
        else:
            result = _bin_raw(plane, factor)
    check_pixels(result, info["file"])
    return result


def _mask_plan(src, i, classes, auto):
    """Metadata only. Configured class selections, including disabled ones, take precedence."""
    d = src.data
    keys = columns(d)
    def get(key, default=None):
        return d[key][i] if key in keys else default
    def label(text):
        key = re.sub("[^a-z0-9]", "", text.lower())
        return "carbongold" if key == "goldcarbon" else key
    if not get("annotation_blob/is_annotated"):
        return None
    info = geometry(d, i)
    names = [label(s) for s in os.fsdecode(get("annotation_blob/label_names")).split(",")]
    n = int(get("annotation_blob/num_labels"))
    if n <= 0 or len(names) != n or len(set(names)) != n or not all(names):
        raise ValueError("Invalid annotation class names")
    count = get("junk_mask_params/num_labels", 0)
    fallback = False
    if count:
        flags = np.asarray(get("junk_mask_params/label_is_junk"))
        if (count != n or flags.ndim != 1 or len(flags) < n
                or not np.isin(flags, [0,1]).all()):
            raise ValueError("Inconsistent junk mask selection")
        selected = {names[j] for j in range(n) if flags[j]}
        dilation = float(get("junk_mask_params/dilation_radius_A"))
        soft = float(get("junk_mask_params/soft_pad_width_A"))
    else:
        if "junk_mask_params/label_is_junk" in keys and "junk_mask_params/num_labels" not in keys:
            raise ValueError("Incomplete junk mask selection")
        spec = getattr(getattr(getattr(src,"job",None),"model",None),"spec",None)
        par = getattr(spec,"params",None)
        def option(key,default=None):
            return par.get(key,default) if isinstance(par,dict) else getattr(par,key,default)
        enabled = [option(f"enable_cat{j}") for j in range(1,n)]
        if classes:
            selected = {label(s) for s in classes.split(",")}
        elif any(v is not None for v in enabled):
            selected = {names[j] for j,flag in enumerate(enabled,1) if flag}
        elif auto:
            # Curate Exposures can pass through labels without the detector
            # job's junk_mask_params. Never infer a class from its numeric ID.
            selected = NATIVE.intersection(names)
            if not selected:
                raise ValueError("No native carbon/gold or ice classes in this annotation")
            fallback = True
        else:
            raise ValueError("No junk classes configured. Specify --mask-classes for this native mask.")
        # Bare annotations have no configured dilation. An extra 50 Å can
        # erase small ice inclusions. Still exclude one label cell at edges.
        dilation = 0. if fallback else float(option("dilation_radius_A",50.))
        soft = 0. if fallback else float(option("soft_pad_width_A",0.))
    if not selected:
        return None
    margin = abs(dilation)+soft
    if not selected.issubset(NATIVE.intersection(names)) or not np.isfinite(margin) or soft < 0:
        raise ValueError("Only native carbon/gold and ice masks with valid margins are supported")
    suffix = "" if get("annotation_blob/path") else "_small"
    path = os.fsdecode(get("annotation_blob/path"+suffix,""))
    grid = positive(float(get("annotation_blob/psize_A"+suffix)), "annotation pixel size")
    dims = tuple(map(int,get("annotation_blob/shape"+suffix)))
    idx = int(get("annotation_blob/idx",0))
    pitch = info["native_psize_A"]
    if (not path or idx<0 or len(dims)!=2 or min(dims)<1 or
            not np.allclose(np.array(info["native_shape"])*pitch,np.array(dims)*grid,
                            rtol=0,atol=max(grid,pitch)*1.001)):
        raise ValueError("Invalid annotation path, stack index or field of view")
    return SimpleNamespace(path=path,idx=idx,dims=dims,grid=grid,pitch=pitch,shape=info["native_shape"],
                           active=np.array([name in selected for name in names]),fallback=fallback,
                           pad=1+math.ceil(margin/grid))


def mask_interior(project, src, i, factor, override, classes=None, *, auto=False):
    """Weak negatives from selected native classes, with a protected boundary."""
    from scipy.ndimage import minimum_filter
    plan = _mask_plan(src,i,classes,auto)
    if plan is None:
        return None
    with local_file(project, plan.path, override) as filename:
        labels = np.load(filename, mmap_mode="r", allow_pickle=False)
        if not isinstance(labels,np.ndarray):
            labels.close()
            raise ValueError("Expected a single annotation array")
        idx = plan.idx
        if labels.ndim == 3 and 0 <= idx < len(labels):
            labels = labels[idx]
        elif labels.ndim != 2 or idx:
            raise ValueError("Invalid annotation stack index")
        if (plan.dims != labels.shape or labels.dtype.kind not in "uib"
                or labels.min() < 0 or labels.max() >= len(plan.active)):
            raise ValueError("Invalid annotation grid or labels")
        if min(plan.dims)<=2*plan.pad:
            return np.zeros(tuple(side//factor for side in plan.shape),dtype=bool)
        active = plan.active[labels.astype(np.uint8) if labels.dtype.kind=="b" else labels]
        core = minimum_filter(active, size=2*plan.pad+1, mode="constant", cval=0)
    # Each native pixel in the bin must lie in the eroded label interior.
    # A rounded annotation grid may end a fraction of a cell short. Preserve
    # physical pitch and map out-of-bounds pixels to the eroded (false) edge.
    for axis in (1,0):
        size = plan.shape[axis]
        idx = ((np.arange(size//factor*factor)+.5)*plan.pitch/plan.grid).astype(np.intp)
        np.minimum(idx,core.shape[axis]-1,out=idx)
        core = np.take(core, idx.reshape(-1,factor), axis=axis).all(axis=axis+1)
    return core


def reference_columns(src, alignment):
    # Resolve Dataset columns once. In particular, avoid rebuilding the whole
    # path column for each particle on controllers with lazy string access.
    available = columns(src.data)
    names = ["location/"+name for name in ("micrograph_uid","micrograph_path","micrograph_shape",
             "micrograph_psize_A","center_x_frac","center_y_frac")]
    if "location/micrograph_idx" in available:
        names.append("location/micrograph_idx")
    if alignment:
        names.extend([f"alignments{alignment}/psize_A",f"alignments{alignment}/shift"])
    names.append("uid")
    missing = set(names)-available
    if missing:
        raise ValueError(f"{src.endpoint} is missing " + ", ".join(sorted(missing)))
    data = {key:src.data[key] for key in names}
    ids = np.asarray(data["location/micrograph_uid"])
    if (ids.shape != (len(data["uid"]),) or ids.dtype.kind not in "ui" or np.any(ids < 0)
            or any(len(column)!=len(ids) for column in data.values())):
        raise ValueError("Invalid reference micrograph UIDs")
    data["location/micrograph_uid"] = ids.astype(np.uint64, copy=False)
    return data


def reference_fraction(d, j, info, alignment, *, skip_off_grid=False):
    def value(key):
        return d["location/"+key][j]
    shape = np.asarray(info["native_shape"])
    pix = info["native_psize_A"]
    if (not np.array_equal(value("micrograph_shape"),shape)
            or not math.isclose(float(value("micrograph_psize_A")),pix,rel_tol=1e-6)
            or ("location/micrograph_idx" in d and value("micrograph_idx")!=info["idx"])
            or Path(os.fsdecode(value("micrograph_path"))).name != Path(info["file"]).name):
        raise ValueError("Reference particle image geometry or basename mismatch")
    frac = np.array([value("center_x_frac"), value("center_y_frac")], dtype=np.float64)
    if skip_off_grid and not np.all((frac >= 0) & (frac < 1)):
        return None
    if alignment:
        scale = positive(float(d[f"alignments{alignment}/psize_A"][j]), "alignment pixel size")
        shift = np.asarray(d[f"alignments{alignment}/shift"][j], dtype=np.float64)
        if shift.shape != (2,):
            raise ValueError(f"Expected x and y for each {alignment} alignment shift.")
        frac -= shift*scale/(pix*shape[::-1])
    if not np.all((frac >= 0) & (frac < 1)):
        if skip_off_grid:
            return None
        raise ValueError("Invalid or off-image reference centre")
    return frac.tolist()


def assign_refs(src, by_uid, refine, *, data=None):
    alignment = "3D" if refine else None
    if data is None:
        data = reference_columns(src,alignment)
    ids = data["location/micrograph_uid"]
    rows = np.flatnonzero(np.isin(ids, np.array(list(map(int, by_uid)),dtype=np.uint64)))
    for j in rows:
        info = by_uid[str(int(ids[j]))]
        info["refs"].append(reference_fraction(data,j,info,alignment))
        if "ref_uids" in info:
            info["ref_uids"].append(str(int(data["uid"][j])))
    print(f"Matched {len(rows)} reference picks. {len(ids)-len(rows)} outside this export.", flush=True)


def review_bin(span, shape, count, filament):
    h,w = shape
    factor = max(1,round(span/(12.8 if filament else 96)))
    # Review keeps all these images in memory. Batch prediction streams separately.
    while (h//factor)*(w//factor)*count>180_000_000:
        factor += 1
    return factor


def on_review_grid(frac, info, factor):
    # Same native pixel-centre convention as sample_model.locations. Partial bins
    # at the bottom and right are dropped by the micrograph reader.
    return all(p*n+.5 < n//factor*factor for p,n in zip(frac,info["native_shape"][::-1]))


def _labelled_rows(raw, rows, data, args, count):
    """Yield rows in the supplied order if a reference centre lands on the review grid."""
    ids = data["location/micrograph_uid"]
    order = np.argsort(ids,kind="stable")
    ordered = ids[order]
    keys = np.fromiter((int(key) for key,_ in rows),dtype=np.uint64,count=len(rows))
    lo,hi = ordered.searchsorted(keys),ordered.searchsorted(keys,side="right")
    for k in np.flatnonzero(hi>lo):
        info = geometry(raw.data,rows[k][1])
        factor = review_bin(args.diameter/info["native_psize_A"],info["native_shape"],count,False)
        if any(on_review_grid(reference_fraction(data,j,info,"3D" if args.refine_centres else None),info,factor)
               for j in order[lo[k]:hi[k]]):
            yield rows[k]


def training_rows(raw, rows, data, args):
    """Select the first N usable labelled fields, then fill the test split in source order."""
    selected = []
    count = min(args.limit,len(rows))
    for row in _labelled_rows(raw,rows,data,args,count):
        selected.append(row)
        if len(selected)==args.training:
            break
    if len(selected)<args.training:
        raise ValueError(f"Found {len(selected)} training images with usable picks from {args.references} "
                         f"after skipping {args.offset}. Reduce the training count or offset, "
                         "or choose a particle job that matches the micrographs.")
    used = set(selected)
    return selected + [row for row in rows if row not in used][:count-len(selected)]


def _exposure_info(raw, extras, key, i):
    item = dict(uid=key, **geometry(raw.data, i), raw=None, denoised=None, mask=None, refs=[])
    item["name"] = Path(item["file"]).stem
    for extra in extras.values():
        if key not in extra.rows:
            raise ValueError(f"{extra.endpoint} missing requested exposure UID {key}")
        same_exposure(item, extra.data, extra.rows[key])
    if (denoised := extras.get("denoised")) is not None:
        # The "denoised" field is reserved for the optional local .npy copy.
        item["denoised_input"] = geometry(denoised.data,denoised.rows[key],DENOISED)
        check_extent(item,item["denoised_input"])
    return item


def _defocus_pair(df1, df2):
    """Preserve signed Å values. A zero-filled CTF record has no estimate."""
    if not all(isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool)
               for v in (df1, df2)):
        return {}
    if not math.isfinite(df1) or not math.isfinite(df2) or (df1 == 0 and df2 == 0):
        return {}
    return dict(df1_A=float(df1), df2_A=float(df2))


def _source_defocus(raw, items):
    """Match the exposure metadata used for export when available."""
    result = {}
    parent = inspector_parent(raw)
    sources = (parent,) if parent else (raw,raw.denoised)
    for src in sources:
        if src is None:
            continue
        if len(result) == len(items):
            break
        if not {"ctf/df1_A", "ctf/df2_A"} <= columns(src.data):
            continue
        first, second = src.data["ctf/df1_A"], src.data["ctf/df2_A"]
        for item in items:
            key = item["uid"]
            if key in result:
                continue
            i = src.rows[key]  # Already validated against the aligned parent.
            try:
                pair = _defocus_pair(first[i], second[i])
            except (IndexError, TypeError, ValueError, OverflowError):
                continue
            if pair:
                result[key] = pair
    return result


def _preview_revision(item, revisions):
    """Bind a server-side preview to its raw and optional denoised plane."""
    return (revisions, item["file"], item["idx"], item["native_shape"],
            item["native_psize_A"], item.get("denoised_input"))


def _gallery_rows(raw, extras, rows, data, args):
    """Revalidate every displayed slot, then replace requested slots without moving others."""
    if not isinstance(args.selection,list) or len(args.selection)!=min(args.limit,len(rows)):
        raise ValueError("The number of selected images changed. Preview the sample again.")
    chosen = []
    displayed = set()
    for row in args.selection:
        if not isinstance(row,dict) or type(row.get("source_index")) is not int:
            raise ValueError("Expected a source index and micrograph UID for each selected image.")
        i, key = row["source_index"], uid(row.get("uid"))
        if i<args.offset or raw.rows.get(key)!=i:
            raise ValueError(f"Source index {i} no longer matches the preview. Check the source and selection.")
        if i in displayed:
            raise ValueError("Duplicate source index in the selected images.")
        displayed.add(i)
        chosen.append((key,i))
    if not args.replace:
        return chosen, 0

    # No current image may reappear, even one being replaced. Prioritize
    # unused history, then permit previous rounds when the pool runs out.
    previous = set(args.exclude)
    fresh, older = [], []
    for key,i in rows:
        if i not in displayed and all(key in extra.rows for extra in extras.values()):
            (older if i in previous else fresh).append((key,i))
    rng = np.random.default_rng()
    rng.shuffle(fresh)
    rng.shuffle(older)
    pool = fresh+older
    first = geometry(raw.data,chosen[0][1])
    used = set()

    def eligible(candidates):
        for key,i in candidates:
            if i in used:
                continue
            try:
                item = _exposure_info(raw,extras,key,i)
                if (item["native_shape"]!=first["native_shape"] or
                        not math.isclose(item["native_psize_A"],first["native_psize_A"],rel_tol=1e-6)):
                    continue
                if args.masks:
                    mask = extras["mask"]
                    _mask_plan(mask,mask.rows[key],args.mask_classes,True)
            except (ValueError,TypeError,IndexError,OverflowError):
                continue
            yield key,i

    # Fill training slots first in case only a few exposures carry labels.
    # Test slots can use any remaining compatible micrograph.
    for train in (True,False):
        slots = [i for i in args.replace if (i<args.training)==train]
        if not slots or not pool:
            continue
        candidates = (_labelled_rows(raw,pool,data,args,len(chosen))
                      if train and args.match_training else pool)
        for slot,row in zip(slots,eligible(candidates)):
            chosen[slot] = row
            used.add(row[1])
    return chosen, len(args.replace)-len(used)


def review_plan(raw, extras, items, args):
    """Plan a browser sample using metadata only. Never fetch MRCs or create jobs."""
    for parent in (raw,*extras.values()):
        if getattr(parent.job,"status","completed")!="completed":
            raise ValueError(f"Choose a completed job. {parent.endpoint} is {parent.job.status}.")
    total = len(raw.rows)
    source_name = f"{args.project}/{raw.endpoint}"
    images = "image" if total==1 else "images"
    available = f"{source_name} contains {total:,} {images}."
    if args.offset:
        remaining = total-args.offset
        verb = "remains" if remaining==1 else "remain"
        available += f" After skipping {args.offset:,}, {remaining:,} {verb}."
    if args.training>len(items):
        raise ValueError(f"{available} You requested {args.training} training images. "
                         "Check the source job and output or reduce the training count."
                         + (" You can also skip fewer images." if args.offset else ""))
    first = items[0]
    h,w = first["native_shape"]
    pixel = first["native_psize_A"]
    for item in items:
        if item["native_shape"]!=[h,w] or not math.isclose(item["native_psize_A"],pixel,rel_tol=1e-6):
            raise ValueError("Choose micrographs with common dimensions and pixel size.")
    span = positive(args.diameter,"diameter in Å")/pixel
    if not 8<=span<min(h,w)/2:
        raise ValueError(f"At {pixel:g} Å/px use a particle diameter from {8*pixel:g} to under {min(h,w)*pixel/2:g} Å.")
    filament = getattr(args,'mode','particle')=='filament'
    factor = review_bin(span,(h,w),len(items),filament)
    if span/factor<8 or min(h,w)//factor<64:
        raise ValueError("Review images are too small at this sampling. Reduce the field count or check the diameter.")
    review = not filament and 56<=span/factor<=160
    if not review and args.encoder!="cnn":
        raise ValueError("A frozen Review encoder needs 56–160 pixels across the particle. Use the default and open Teach.")
    raw.denoised = extras.get("denoised")
    parent = inspector_parent(raw)
    if filament:
        if args.training!=1 or args.references or args.masks:
            raise ValueError("Filaments use traces from the first image. Leave particle references and masks empty.")
        if parent is None:
            raise ValueError("Filament picking requires aligned micrographs with CTF and microscope metadata.")
        if positive(args.spacing_A,'segment spacing')<pixel*factor:
            raise ValueError(f"Choose spacing of at least one working pixel ({pixel*factor:g} Å).")
    workspaces = getattr(getattr(raw.job,"model",None),"workspace_uids",None) or []
    workspace = ident(workspaces[0],"W") if len(workspaces)==1 else None
    warnings = []
    if len(items)<args.limit:
        warnings.append(available + f" Using {len(items)} of the {args.limit} requested images.")
    if len(items)==args.training:
        warnings.append("All images are training fields. Reserve a test image to check generalization.")
    if parent is None:
        warnings.append("Missing CTF or microscope metadata. Use a Patch CTF output as the main job for Inspect Particle Picks.")
    elif parent.endpoint!=raw.endpoint:
        warnings.append(f"Using CTF and microscope metadata from {parent.endpoint}. The aligned source lacks a complete set.")
    if len(workspaces)>1:
        warnings.append("This job is linked to multiple workspaces. Choose the destination when publishing.")
    return dict(mode='filament' if filament else 'particle',spacing_A=args.spacing_A if filament else None,
                project=args.project,job=raw.endpoint,count=len(raw.rows),native_shape=[h,w],
                native_psize_A=pixel,bin=factor,fields=len(items),training=args.training,
                denoised=raw.denoised.endpoint if raw.denoised else None,
                masks=extras["mask"].endpoint if "mask" in extras else None,workspace=workspace,
                can_inspect=parent is not None,review_available=review,warnings=warnings)


def _review_masks(review,raw,mask,items,args):
    """Inspect annotation metadata only. Actual nonempty interiors are counted during export."""
    if raw.mask_warning:
        review["mask_warnings"] = [raw.mask_warning]
    if mask is None:
        return
    eligible = 0
    issues = []
    for row in items[:args.training]:
        try:
            plan = _mask_plan(mask,mask.rows[row["uid"]],args.mask_classes,True)
        except (ValueError,TypeError,IndexError,OverflowError) as exc:
            if args.masks:
                raise ValueError("Invalid junk mask metadata. Check the selected mask output.") from exc
            issues.append(str(exc) if isinstance(exc,ValueError) else "Incomplete annotation metadata")
            continue
        if plan is not None:
            eligible += 1
            if plan.fallback:
                review["mask_default"] = True
    review.update(mask_annotated=eligible,mask_automatic=not args.masks,mask_warnings=[])
    if issues:
        review["mask_warnings"].append(f"Skipped {len(issues)} training masks. {issues[0]}.")
    if not eligible and not issues:
        review["mask_warnings"].append("No enabled junk annotations on the selected training images.")


def prepare(project, args):
    match_training = getattr(args,"match_training",False)
    if type(match_training) is not bool or (match_training and (
            getattr(args,"mode","particle")!="particle" or not args.references
            or type(getattr(args,"training",None)) is not int or type(args.limit) is not int
            or not 1<=args.training<=args.limit<=MAX_SAMPLE_IMAGES or args.diameter is None)):
        raise ValueError("Choose a particle reference job and valid training and sample counts.")
    if args.diameter is not None:
        positive(args.diameter, "particle diameter")
    if args.bin is not None and (type(args.bin) is not int or args.bin < 1):
        raise ValueError("Binning must be a positive integer")
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Invalid offset or limit")
    auto = getattr(args,"auto_denoised",False) and not args.denoised
    discover_masks = (getattr(args,"auto_masks",False) and not args.masks
                      and getattr(args,"mode","particle")=="particle")
    auto_masks = discover_masks and getattr(args, "native_masks_available", True)
    review_ctf = (getattr(args,"training",None) is not None and
                  (getattr(args,"gallery",False) or getattr(args,"folder",None) is not None))
    raw = source(project, args.job, "exposure", [RAW], [DENOISED] if auto else [],
                 auto_masks=auto_masks, review_ctf=review_ctf)
    if discover_masks and not auto_masks:
        raw.mask_warning = "Native junk masks require CryoSPARC 5.1 or newer. Continuing without masks."
    extras = {}
    if args.masks:
        extras["mask"] = source(project, args.masks, "exposure", [RAW,"annotation_blob"], ["junk_mask_params"], field="masks")
    elif auto_masks and not raw.mask_warning and "annotation_blob/is_annotated" in columns(raw.data):
        extras["mask"] = raw
    if args.denoised:
        extras["denoised"] = source(project, args.denoised, "exposure", [RAW,DENOISED],
                                    field="denoised", review_ctf=review_ctf)
    elif auto and DENOISED+"/path" in columns(raw.data):
        extras["denoised"] = raw
    if "denoised" in extras and not validate_denoised_mapping(project, raw, extras["denoised"], automatic=auto):
        del extras["denoised"]
    endpoints = {k: v.endpoint for k,v in extras.items()}
    revisions = _revisions(raw,extras.get("denoised"))
    rows = list(raw.rows.items())[args.offset:]
    if not rows:
        raise ValueError(f"No exposures in requested range for {args.project}/{raw.endpoint}. "
                         f"The output contains {len(raw.rows):,} exposures and you skipped {args.offset:,}.")
    ref_data = None
    if args.references:
        slots = ["location"] + (["alignments3D"] if args.refine_centres else [])
        refs = source(project,args.references,"particle",slots,field="references")
        if getattr(args,"training",None) is not None and getattr(refs.job,"status","completed")!="completed":
            raise ValueError("Choose a completed reference job.")
        endpoints["references"] = refs.endpoint
        ref_data = reference_columns(refs,"3D" if args.refine_centres else None)
    kept = 0
    exact = getattr(args,"selection",None) is not None
    if exact:
        rows,kept = _gallery_rows(raw,extras,rows,ref_data,args)
    elif match_training:
        rows = training_rows(raw,rows,ref_data,args)
    elif args.limit:
        rows = rows[:args.limit]
    items = []
    for slot,(key,i) in enumerate(rows):
        item = _exposure_info(raw,extras,key,i)
        if exact and args.selection[slot]["source_index"] == i:
            if args.selection[slot].get("image_revision") != _preview_revision(item,revisions):
                raise ValueError(f"Image at source index {i} changed. Preview the images again.")
        if match_training or exact or getattr(args,"gallery",False):
            item["source_index"] = i
        items.append(item)
    factor = args.bin or (max(1, round(args.diameter/(96*items[0]["native_psize_A"]))) if args.diameter else 1)
    review = None
    if getattr(args,"training",None) is not None:
        review = review_plan(raw,extras,items,args)
        if review_ctf:
            estimates = _source_defocus(raw,items)
            for item in items:
                item.update(estimates.get(item["uid"],{}))
            review["defocus_checked"] = True
        _review_masks(review,raw,extras.get("mask"),items,args)
        factor = review["bin"]
        if kept:
            review["warnings"].append(
                f"Kept {kept} of {len(args.replace)} requested images. "
                "No other eligible replacements were available outside the displayed sample.")
    for item in items:
        item.update(shape=[n//factor for n in item["native_shape"]], psize_A=item["native_psize_A"]*factor)
        if min(item["shape"]) <= 0:
            raise ValueError("Binning factor exceeds the micrograph")
    if args.references:
        for item in items:
            item["ref_uids"] = []
        assign_refs(refs,{item["uid"]:item for item in items},args.refine_centres,data=ref_data)
        if review is not None:
            counts = [sum(on_review_grid(f,item,factor) for f in item["refs"]) for item in items[:args.training]]
            if match_training and not all(counts):
                raise ValueError("A selected training image has no usable reference picks. Preview the selection again.")
            review.update(references=refs.endpoint,training_picks=sum(counts),
                          training_with_picks=sum(n>0 for n in counts),match_training=match_training)
            if not any(item["refs"] for item in items):
                review["warnings"].append("No reference locations matched this subset.")
            elif not any(counts):
                review["warnings"].append("No usable picks on training images. Try choosing training images with reference picks.")
    manifest = dict(version=1, project=args.project, job=raw.job.uid, group=raw.group,
                    sources=endpoints, bin=factor, diameter_A=args.diameter,
                    refined_centres=args.refine_centres, images=items)
    if revisions:
        manifest["source_revisions"] = revisions
    if review is not None:
        manifest["review"] = review
    return manifest, extras


def _gallery(project, manifest, extras, override):
    """Snapshot selected metadata only. The reader does no work until its slot is requested."""
    denoised = extras.get("denoised")
    factor = manifest["bin"]
    rows, planes = [], []
    for item in manifest["images"]:
        key = item["uid"]
        row = dict(source_index=item["source_index"],uid=key,filename=Path(item["file"]).name,
                   image_revision=_preview_revision(item,manifest.get("source_revisions",{})))
        if "df1_A" in item:
            row.update(df1_A=item["df1_A"],df2_A=item["df2_A"])
        if "ref_uids" in item:
            row["picks"] = sum(on_review_grid(f,item,factor) for f in item["refs"])
        rows.append(row)
        native = {k:item[k] for k in ("uid","source_index","file","idx","shape","psize_A",
                                      "native_shape","native_psize_A")}
        info = item["denoised_input"] if denoised else native
        planes.append((info,native))

    use_denoised = denoised is not None
    needs_raw = use_denoised and manifest["review"]["mode"] != "filament"
    def read(slot):
        if type(slot) is not int or not 0<=slot<len(planes):
            raise ValueError("Unknown preview image")
        info,native = planes[slot]
        image = load_plane(project, info, native, factor, override, use_denoised)
        if needs_raw:
            # The particle editor also saves the aligned plane. Flag the slot
            # while it can still be replaced, even if its preview looks good.
            load_plane(project, native, native, factor, override)
        return image
    return manifest["review"],rows,read


def open_source(project, job, *, bin=None, diameter=None, denoised=None, instance_info=None,
                project_dir=None, limit=None, offset=0, probe=False):
    """Read-only streaming interface. No image IO until read(index) is called.

    The manifest has the export geometry, UIDs and source endpoints. No local
    .npy paths are assigned. Saving just manifest.json is sufficient for publish.
    """
    options = SimpleNamespace(project=ident(project, "P"), job=job, bin=bin, diameter=diameter,
                              denoised=denoised, masks=None, references=None, refine_centres=False,
                              instance_info=instance_info or Path.home()/"instance_info.json",
                              limit=limit, offset=offset)
    cs_project = connect(options)
    manifest, extras = prepare(cs_project, options)
    if probe:
        src = reload_source(cs_project,manifest)
        return manifest,inspector_parent(src) is not None
    override = Path(project_dir) if project_dir else None
    def read(index):
        item = manifest["images"][index]
        info = item
        if denoised:
            d = extras["denoised"]
            with _source_lock:
                info = _check_denoised(item,d.data,d.rows[item["uid"]])
        return load_plane(cs_project, info, item, manifest["bin"], override, bool(denoised))
    return manifest, read


def export(project, args, *, progress=None):
    manifest, extras = prepare(project, args)
    items, factor = manifest["images"], manifest["bin"]
    review = manifest.get("review")
    failed = 0
    usable = 0
    dest = args.folder.expanduser().absolute()
    if dest.exists():
        raise ValueError(f"Choose a new directory. {dest} already exists.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        original = not (getattr(args,'mode',None)=='filament' and 'denoised' in extras)
        for kind in ("raw", *extras):
            (stage/kind).mkdir()
        if progress is not None:
            progress(0, len(items))
        for idx, info in enumerate(items):
            key = info["uid"]
            # Review navigation uses the primary output's zero-based row, independent
            # of the MRC stack index. Keep streamed batch manifests unchanged.
            info.setdefault("source_index",args.offset + idx)
            if original:
                image = load_plane(project, info, info, factor, args.project_dir)
                info["raw"] = f"raw/{idx}.npy"
                np.save(stage/info["raw"], image)
            for kind, extra in extras.items():
                i = extra.rows[key]
                if kind == "denoised":
                    plane = load_plane(project, info["denoised_input"], info, factor, args.project_dir, True)
                else:
                    if review and review["mask_automatic"] and idx>=args.training:
                        continue
                    try:
                        plane = mask_interior(project, extra, i, factor, args.project_dir, args.mask_classes,
                                              auto=bool(review or getattr(args,"auto_masks",False)))
                    except Exception as exc:
                        # File access may also fail in the remote download client.
                        # Only optional discovery may continue without a mask.
                        if not (review and review["mask_automatic"]):
                            raise
                        print(f"UID {key} mask omitted ({type(exc).__name__}).", flush=True)
                        failed += 1
                        continue
                    if plane is None or not plane.any():
                        continue
                    if review and idx<args.training:
                        usable += 1
                info[kind] = f"{kind}/{idx}.npy"
                np.save(stage/info[kind], plane)
            if progress is not None:
                progress(idx+1, len(items))
            print(f"{idx+1}/{len(items)}  {key}  {info['shape']}  {info['psize_A']:.4g} Å/px", flush=True)
        if review and "mask" in extras:
            review["mask_usable"] = usable
            if failed:
                review["mask_warnings"] = [f"Skipped {failed} invalid or unreadable training masks."]
            if not usable and not review["mask_warnings"]:
                review["mask_warnings"].append("No labelled junk remained inside the protected mask boundaries.")
        (stage/"manifest.json").write_text(json.dumps(manifest,allow_nan=False,indent=2)+"\n")
        stage.rename(dest)
    print(f"Exported {dest/'manifest.json'}")
    return manifest


def export_subset(project, job, folder, *, bin=None, diameter=None, masks=None, mask_classes=None,
                  denoised=None, references=None, refine_centres=False, instance_info=None,
                  project_dir=None, limit=None, offset=0, auto_denoised=False, auto_masks=False, training=None,
                  encoder="cnn", probe=False, mode='particle', spacing_A=None, match_training=False,
                  gallery=False, selection=None, replace=None, exclude=None, progress=None):
    """Export in source order, prioritizing labelled images or replaying a reviewed selection.

    A gallery probe returns (review, rows, read). Each row identifies a zero-based
    source index and decimal-string UID. read(slot) loads only that slot. Pass
    rows back as selection, with replace set to the slot indices to shuffle.
    The optional exclude list contains previously viewed source indices.
    An export validates and preserves the exact selected micrographs and order.
    progress(done, total) counts complete micrographs including all requested planes.
    """
    if refine_centres and not references:
        raise ValueError("--refine-centres requires --references")
    if mask_classes and not masks:
        raise ValueError("--mask-classes requires --masks")
    if type(auto_masks) is not bool:
        raise ValueError("Choose whether to discover junk masks automatically.")
    if type(gallery) is not bool or (gallery and not probe):
        raise ValueError("Use a read-only probe to preview micrographs.")
    if gallery or selection is not None:
        if (type(limit) is not int or type(training) is not int or type(offset) is not int
                or not 1<=training<=limit<=MAX_SAMPLE_IMAGES or offset<0 or diameter is None):
            raise ValueError("Check sample size, training count, starting offset and diameter.")
    replace = [] if replace is None else replace
    exclude = [] if exclude is None else exclude
    if (not isinstance(replace,list) or not isinstance(exclude,list)
            or ((replace or exclude) and (not gallery or not isinstance(selection,list)))
            or len(replace)>MAX_SAMPLE_IMAGES or len(exclude)>1000
            or any(type(i) is not int or not 0<=i<len(selection) for i in replace)
            or len(set(replace))!=len(replace)
            or any(type(i) is not int or i<0 for i in exclude)):
        raise ValueError("Check replacement slots and previously previewed source indices.")
    args = SimpleNamespace(project=ident(project,"P"), job=job, folder=None if probe else Path(folder),
                           auto_denoised=auto_denoised,training=training,encoder=encoder,mode=mode,spacing_A=spacing_A,
                           match_training=match_training,auto_masks=auto_masks,
                           gallery=gallery,selection=selection,replace=replace,exclude=exclude,
                           bin=bin, diameter=diameter, masks=masks, mask_classes=mask_classes,
                           denoised=denoised, references=references, refine_centres=refine_centres,
                           instance_info=instance_info or Path.home()/"instance_info.json",
                           project_dir=Path(project_dir) if project_dir else None, limit=limit, offset=offset)
    controller = connect(args)
    if probe:
        manifest,extras = prepare(controller,args)
        if gallery:
            return _gallery(controller,manifest,extras,args.project_dir)
        return manifest["review"]
    return export(controller,args,progress=progress)


def validate_manifest(manifest, project):
    if manifest["version"] != 1 or manifest["project"] != project:
        raise ValueError("Wrong project or unsupported manifest")
    if manifest.get("bridge")=="relion":
        job = Path(manifest["job"])
        if (job.is_absolute() or ".." in job.parts or job.suffix.lower()!=".star"
                or manifest["group"]!="micrographs" or Path(project).is_absolute() or ".." in Path(project).parts):
            raise ValueError("Invalid RELION project or STAR file")
    elif ident(manifest["job"],"J") != manifest["job"] or not manifest["group"]:
        raise ValueError("Missing source endpoint")
    images, factor = manifest["images"], manifest["bin"]
    if (not images or type(factor) is not int or factor <= 0
            or len({uid(item["uid"]) for item in images}) != len(images)):
        raise ValueError("Empty images, repeated exposure or invalid bin")
    for item in images:
        dims = item["native_shape"]
        native = positive(item["native_psize_A"], "native pixel size")
        if (len(dims) != 2 or any(type(n) is not int or n < factor for n in dims)
                or item["shape"] != [n//factor for n in dims]
                or not math.isclose(item["psize_A"], native*factor, rel_tol=1e-6)
                or not isinstance(item["file"], str) or not item["file"]
                or type(item["idx"]) is not int or item["idx"] < 0):
            raise ValueError("Invalid manifest geometry or aligned path")


def skip_reason(event):
    """A skipped image always has its own typed, empty row in the checkpoint."""
    if "skip_reason" not in event:
        return None
    reason = event["skip_reason"]
    if not isinstance(reason, str) or reason not in UnusableImage.problems or event.get("xy") != []:
        raise ValueError("Invalid skipped micrograph record")
    return reason


def skip_summary(skipped, images):
    """Keep dashboard and job warnings short even for a large masked region."""
    parts = []
    for reason, (label, _) in UnusableImage.problems.items():
        indices = [images[i].get("source_index", i) for i, why in skipped.items() if why == reason]
        if indices:
            examples = ", ".join(map(str, indices[:8]))
            extra = f" and {len(indices)-8:,} more" if len(indices)>8 else ""
            noun = "index" if len(indices) == 1 else "indices"
            parts.append(f"{label} at source {noun} {examples}{extra} (zero-based).")
    count = len(skipped)
    return f"Skipped {count:,} of {len(images):,} images. " + " ".join(parts)


def read_picks(path, images, *, complete=False, with_scores=False, skipped=None):
    """Map exact decimal UIDs to exposure row indices. Never convert UIDs to floats."""
    rows = {f["uid"]: i for i, f in enumerate(images)}
    path = Path(path).expanduser()
    diameter = None
    stats,schema = {},None
    segments,tracks = {},set()
    filament_axes = None
    if path.suffix.lower() == ".jsonl":
        ids, xy, seen = [], [], set()
        excluded = {}
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                key = uid(event["uid"])
                if key not in rows or key in seen:
                    raise ValueError(f"Unknown or repeated exposure event {key}")
                seen.add(key)
                reason = skip_reason(event)
                if reason:
                    excluded[rows[key]] = reason
                columns_here = tuple(k for k in ("scores","score_gaps","overlap","filament","power") if k in event)
                if schema is None:
                    schema = columns_here
                    stats={k:[] for k in schema if k in ("scores","score_gaps","overlap")}
                if columns_here!=schema or schema not in ((),("scores",),("scores","score_gaps"),
                                                         ("scores","overlap"),("scores","filament","power")):
                    raise ValueError("Inconsistent score columns in batch")
                if "score_gaps" in schema and "yolo_scores" in event:
                    raise ValueError("Species score gaps require original YOLO scores")
                if "filament" in schema:
                    from filament_native import axis_config, event_columns
                    axes = axis_config(event)
                    if filament_axes is not None and axes!=filament_axes:
                        raise ValueError("Filament score mapping changed within a batch")
                    filament_axes = axes
                    for name, arr in event_columns(event, tracks).items():
                        segments.setdefault(name,[]).append(arr)
                for column in stats:
                    a = _score_vector(event[column],column)
                    if a.shape!=(len(event["xy"]),):
                        raise ValueError(f"Invalid {column} for exposure {key}")
                    if len(a):
                        stats[column].append(a)
                if event["xy"] == []:
                    continue
                points = np.asarray(event["xy"])
                if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "fiu":
                    raise ValueError("Each xy must be a list of numeric [x_frac,y_frac] pairs")
                xy.append(points.astype(np.float64, copy=False))
                ids.append(np.full(len(points), rows[key], dtype=np.intp))
        if complete and seen != set(rows):
            raise ValueError("Incomplete JSONL. Include one record per micrograph, even when xy is empty.")
        if excluded and len(excluded) == len(rows):
            raise ValueError("All micrographs were unusable. Check the source images.")
        if skipped is not None:
            skipped.update(excluded)
        if ids:
            indices, coords = np.concatenate(ids), np.concatenate(xy)
        elif complete and seen:
            # A monitored run has already allocated a job. Publish its typed
            # empty output only after validating every image and score column.
            indices, coords = np.empty(0,np.intp), np.empty((0,2),np.float32)
        else:
            raise ValueError("No picks supplied")
    else:
        obj = json.loads(read_json(path))
        picks = obj["picks"]
        diameter = obj.get("diameter_A")
        if not picks:
            raise ValueError("No picks supplied")
        # The integer index is computed once per distinct exposure in NumPy.
        pick_ids = np.fromiter((int(uid(p["uid"])) for p in picks), np.uint64, count=len(picks))
        keys, inverse = np.unique(pick_ids, return_inverse=True)
        if any(str(k) not in rows for k in keys):
            raise ValueError("Pick refers to an unknown exposure")
        indices = np.asarray([rows[str(k)] for k in keys], dtype=np.intp)[inverse]
        def pair(p):
            x, y = p["x_frac"], p["y_frac"]
            if type(x) not in (float,int) or type(y) not in (float,int):
                raise ValueError("Expected numeric x_frac and y_frac")
            return x, y
        coords = np.fromiter(map(pair,picks), dtype=np.dtype((np.float64,2)), count=len(picks))
    coords = _pick_coordinates(indices, coords, segments)
    if with_scores:
        result = {k:np.concatenate(v) if v else _score_vector([],k) for k,v in stats.items()}
        if segments:
            result["filament"] = segments
            result["filament_axes"] = filament_axes
        return indices,coords,diameter,result
    return indices, coords, diameter


def _pick_coordinates(indices, coords, segments=None):
    if coords.shape != (len(indices), 2) or coords.dtype.kind not in "fiu":
        raise ValueError("Expected one numeric [x_frac,y_frac] pair per pick")
    if not np.all((coords >= 0) & (coords < 1)):
        raise ValueError("Coordinates must be finite fractions in [0,1)")
    coords = coords.astype(np.float32)
    if (coords >= 1).any():
        raise ValueError("Coordinate rounds outside the exposure at float32 precision")
    # Distinct filaments may cross at exactly the same centre. event_columns
    # already guarantees a unique uint64 identifier per track across exposures.
    group = np.concatenate(segments["filament/filament_uid"]) if segments else indices
    order = np.lexsort((coords[:,1],coords[:,0],group))
    same_group = group[order[1:]] == group[order[:-1]]
    if np.any(same_group & np.all(coords[order[1:]] == coords[order[:-1]],axis=1)):
        raise ValueError("Duplicate pick at CryoSPARC coordinate precision")
    return coords


def location_columns(src, items, rows, xy):
    """Form all location columns from the reloaded native exposure metadata."""
    src = inspector_parent(src) or src
    d = src.data
    index = np.array([src.rows[f["uid"]] for f in items], dtype=np.intp)[rows]
    paths = np.asarray([f["file"] for f in items], dtype=object)
    values = {"micrograph_uid": np.asarray(d["uid"],dtype=np.uint64)[index],
              "micrograph_path": paths[rows],
              "micrograph_shape": np.asarray(d[RAW+"/shape"])[index],
              "micrograph_psize_A": np.asarray(d[RAW+"/psize_A"])[index],
              "center_x_frac": xy[:,0], "center_y_frac": xy[:,1]}
    for field in ("ctf/exp_group_id","mscope_params/exp_group_id",RAW+"/exp_group_id"):
        if field in columns(d):
            values["exp_group_id"] = np.asarray(d[field])[index]
            break
    return {"location/"+key: arr for key,arr in values.items()}


def _check_exposures(src, images):
    for item in images:
        key = item["uid"]
        if key not in src.rows:
            raise ValueError(f"Source no longer contains exposure UID {key}")
        same_exposure(item, src.data, src.rows[key])


def _check_revisions(src,manifest):
    revisions = _revisions(src,src.denoised)
    for endpoint,revision in manifest.get("source_revisions",{}).items():
        if revisions.get(endpoint)!=revision:
            raise ValueError(f"Source {endpoint} changed since this run was prepared. Start a new run.")


def _validate_snapshot(src, manifest, *, labels_only=False):
    _check_revisions(src,manifest)
    _check_exposures(src, manifest["images"])
    d = src.denoised
    if d is not None:
        for item in manifest["images"]:
            key = item["uid"]
            if key not in d.rows:
                raise ValueError(f"Denoised input missing exposure UID {key}")
            same_exposure(item, d.data, d.rows[key])
            # Legacy training labels are already on the aligned native grid.
            # Inference and delayed publication must prove which plane was used.
            _check_denoised(item,d.data,d.rows[key],require_snapshot=not labels_only)


def reload_source(project, manifest, *, review_ctf=False, labels_only=False):
    optional = [] if review_ctf else ["ctf","mscope_params"]
    aligned = manifest["job"]+":"+manifest["group"]
    endpoint = manifest.get("sources",{}).get("denoised")
    paired = endpoint == aligned and not review_ctf
    src = source(project, aligned, "exposure", [RAW,DENOISED] if paired else [RAW],
                 optional, review_ctf=review_ctf)
    src.denoised = src if paired else None
    if endpoint and endpoint!=aligned:
        # No need to load a potentially broken, stale CTF passthrough when
        # the aligned job already has all the optics needed by Inspect.
        fallback = inspector_parent(src) is None
        src.denoised = source(project, endpoint, "exposure", [RAW,DENOISED],
                              optional if fallback else [], review_ctf=review_ctf and fallback)
    _validate_snapshot(src,manifest,labels_only=labels_only or review_ctf)
    if src.denoised is not None and not (labels_only or review_ctf):
        validate_denoised_mapping(project, src, src.denoised)
    return src


def review_defocus(manifest, *, instance_info=None):
    """Return display metadata by UID without editing a saved sample or its identity.

    Legacy samples may need a read-only metadata lookup. Validate their saved
    paths, stack indices and geometry before using any current exposure values.
    """
    project = ident(manifest["project"],"P")
    validate_manifest(manifest,project)
    images = manifest["images"]
    found = {}
    for row in images:
        pair = _defocus_pair(row.get("df1_A"),row.get("df2_A"))
        if pair:
            found[row["uid"]] = pair
    if len(found) == len(images) or manifest.get("review",{}).get("defocus_checked"):
        return found
    options = SimpleNamespace(project=project,instance_info=instance_info or Path.home()/"instance_info.json")
    src = reload_source(connect(options),manifest,review_ctf=True)
    return {**_source_defocus(src,images),**found}


def verify_output(project, job_id, particle_ids, values, *, name="particles"):
    # A new controller verifies the finalized location slot by uint64 particle ID.
    slots=["location"]+(["pick_stats"] if "pick_stats/ncc_score" in values else [])
    if "filament/filament_uid" in values:
        slots.extend(["filament","ctf"])
    saved = project.find_job(job_id).load_output(name,slots=slots)
    expected, observed = np.argsort(particle_ids), np.argsort(saved["uid"])
    if not np.array_equal(particle_ids[expected], np.asarray(saved["uid"])[observed]):
        raise RuntimeError(f"{job_id} {name} particle UID read-back failed")
    for key, arr in values.items():
        actual = np.asarray(saved[key])[observed]
        if key in ("location/micrograph_path","ctf/type") and actual.dtype.kind in "SO":
            actual = np.asarray([os.fsdecode(v) for v in actual],dtype=object)
        if not np.array_equal(actual, arr[expected]):
            raise RuntimeError(f"{job_id} {name} read-back failed for {key}")


def inspector_parent(src):
    """The selected aligned job owns CTF and optics, including after CTF reprocessing."""
    for parent in (src,src.denoised):
        if parent is None:
            continue
        spec = parent.job.outputs[parent.group]
        if {RAW,"ctf","mscope_params"} <= {slot.name for slot in (*spec.slots,*spec.results)}:
            return parent


def save_exposures(job, src, items):
    """Carry the exact inference subset, including zero-pick fields, into native jobs."""
    parent = inspector_parent(src)
    if parent is None:
        return
    # Where the denoiser is a separate job, publish its selected image slot
    # explicitly. This preserves the Inspect view without inheriting stale CTF.
    d = src.denoised
    separate = d is not None and d.endpoint!=parent.endpoint
    planes = d if separate else parent
    order = np.asarray([planes.rows[item["uid"]] for item in items],dtype=np.intp)
    fields = ["uid"]+[f for f in planes.data.fields() if f.startswith(RAW+"/")
                      or (separate and f.startswith(DENOISED+"/"))]
    data = planes.data.take(order).filter_fields(fields,copy=True)
    if separate:
        raw_order = np.asarray([parent.rows[item["uid"]] for item in items],dtype=np.intp)
        for key in fields:
            if key.startswith(RAW+"/"):
                data[key][:] = np.asarray(parent.data[key])[raw_order]
    if [str(int(uid)) for uid in data["uid"]] != [r["uid"] for r in items]:
        raise ValueError("Exposure order mismatch")
    job.save_output("micrographs",data)
    job.log(f"Saved {len(items):,} matched micrographs with metadata from {parent.endpoint}.")


def verify_exposures(project, job_id, items, src):
    controller = project.find_job(job_id)
    parent = inspector_parent(src)
    keys = [RAW,"ctf","mscope_params"]+([DENOISED] if src.denoised else [])
    ds = controller.load_output("micrographs",slots=keys)
    rows = {str(int(v)):i for i,v in enumerate(ds["uid"])}
    if len(rows)!=len(items) or len(ds["uid"])!=len(items) or set(rows)!={r["uid"] for r in items}:
        raise RuntimeError(f"{job_id} exposure UID read-back failed")
    for row in items:
        same_exposure(row,ds,rows[row["uid"]])
        if src.denoised:
            _check_denoised(row,ds,rows[row["uid"]])
    actual_fields = columns(ds)
    if not set(keys)<={k.split("/")[0] for k in actual_fields}:
        raise RuntimeError(f"{job_id} lost exposure metadata")
    index = np.asarray([parent.rows[str(int(key))] for key in ds["uid"]],dtype=np.intp)
    for key in columns(parent.data):
        if key.startswith(("ctf/","mscope_params/")):
            expected = np.asarray(parent.data[key])[index]
            if key not in actual_fields or not np.array_equal(ds[key],expected,equal_nan=expected.dtype.kind=="f"):
                raise RuntimeError(f"{job_id} exposure read-back failed for {key}")


def _score_vector(values, column):
    gap = column == "score_gaps"
    # Mixing booleans and numbers silently promotes booleans to 0 or 1 in NumPy.
    if isinstance(values, (tuple,list)) and any(isinstance(v, bool) for v in values):
        raise ValueError(f"Invalid {column}")
    a = np.asarray(values)
    if (a.ndim != 1 or a.dtype.kind not in "fiu"
            or not np.all((a >= (-1 if gap else 0)) & (a <= 1))):
        raise ValueError(f"Invalid {column}")
    return a.astype(np.float64 if gap else np.float32, copy=False)


def species_gap_power(gaps):
    """Encode signed score margins for Inspect's strict whole-number limits.

    Preserve the sign at 100. Positive hundredth cutoffs are inclusive in
    the picker, so exact 0.05 must pass power > 105, unlike the float64
    value immediately below it. Keep this distinction until final storage.
    """
    gaps = _score_vector(gaps, "score_gaps")
    power = (100. + 100. * gaps).astype(np.float32)
    rounded = np.flatnonzero(power == np.rint(power))
    if rounded.size:
        tick = power[rounded]
        boundary = (tick.astype(np.float64) - 100.) / 100.
        g = gaps[rounded]
        up = (g > boundary) | ((g == boundary) & (tick > 100) & (tick < 200))
        down = g < boundary
        power[rounded[up]] = np.nextafter(tick[up], np.float32(np.inf))
        power[rounded[down]] = np.nextafter(tick[down], np.float32(-np.inf))
    return power


def density_power(locations, diameter, confidence=None):
    """Map Gaussian-weighted candidate density on each exposure to a crowding axis.

    Use original physical units, including rectangular image geometry. Compute
    neighbours once on the complete exported set, independently of the UI cutoff.
    """
    from scipy.spatial import cKDTree
    if diameter is None:
        raise ValueError("Centre-only scores require the particle diameter in Å")
    diameter = positive(diameter, "particle diameter")
    ids = np.asarray(locations["location/micrograph_uid"])
    confidence = np.ones(len(ids)) if confidence is None else np.asarray(confidence,dtype=float)
    if confidence.shape!=ids.shape or not np.all((0<=confidence)&(confidence<=1)):
        raise ValueError("Expected one finite NCC score in [0,1] per location")
    xy = np.column_stack([locations["location/center_"+k+"_frac"] for k in ("x","y")]).astype(float)
    xy *= np.asarray(locations["location/micrograph_shape"])[:,::-1]
    xy *= np.asarray(locations["location/micrograph_psize_A"])[:,None]
    out = np.zeros(len(ids),np.float32)
    order = np.argsort(ids,kind="stable")
    sorted_ids = ids[order]
    for ix in np.split(order,1+np.flatnonzero(sorted_ids[1:]!=sorted_ids[:-1])):
        if len(ix)<2:
            continue
        pts = xy[ix]/diameter
        # Each other candidate contributes half at one diameter, 1/16 at two.
        # Truncating at four discards at most 1/65536 per more distant pair.
        a,b = cKDTree(pts).query_pairs(4.,output_type="ndarray").T
        delta = pts[a]-pts[b]
        weight = np.exp2(-np.einsum("ij,ij->i",delta,delta))
        # Only the neighbour's confidence contributes. Do not suppress the
        # crowding signal at a low-confidence candidate near a strong one.
        mass = (np.bincount(a,weight*confidence[ix[b]],minlength=len(ix))+
                np.bincount(b,weight*confidence[ix[a]],minlength=len(ix)))
        out[ix] = 100.*mass/(1.+mass)
    return out


def apply_filament_defocus(project, parent, values):
    """Evaluate Patch CTF cubic B-splines at native segment centres, preserving astigmatism."""
    from scipy.ndimage import map_coordinates
    d = parent.data
    # JSONL has a single contiguous group of segments per exposure.
    uids = values["location/micrograph_uid"]
    if not len(uids):
        return
    edges = np.r_[0, np.flatnonzero(uids[1:]!=uids[:-1])+1, len(uids)]
    for begin,end in zip(edges,edges[1:]):
        i = parent.rows[str(int(uids[begin]))]
        if os.fsdecode(d["ctf/type"][i])!="spline":
            continue
        with local_file(project,os.fsdecode(d["ctf/path"][i]),None) as path:
            coeff = np.load(path,allow_pickle=False)
        if (coeff.ndim!=3 or coeff.shape[0]!=1 or min(coeff.shape[1:])<2
                or not np.isfinite(coeff).all()):
            raise ValueError(f"Unexpected Patch CTF grid for exposure {uids[begin]}")
        z = coeff[0].astype(float)
        sl = slice(begin,end)
        yx = np.stack([values[f"location/center_{a}_frac"][sl] for a in "yx"]).astype(float)
        shape = np.asarray(d[RAW+"/shape"][i],float)[:,None]
        grid = (yx*shape/(shape-1)).clip(0,1)
        avg = map_coordinates(np.pad(z,1,"reflect",reflect_type="odd"),
                              grid*(np.array(z.shape)[:,None]-1)+1,prefilter=False)
        half = (float(d["ctf/df1_A"][i])-float(d["ctf/df2_A"][i]))*.5
        values["ctf/df1_A"][sl] = avg+half
        values["ctf/df2_A"][sl] = avg-half


GAP_POWER_TITLE = "Local Power = species gap · 100 = tie · higher favours target"


def score_description(scored,overlap,weighted=False,filament=False,filament_power="arc_length_A",
                      filament_ncc="confidence",score_gap_power=False):
    if type(score_gap_power) is not bool:
        raise ValueError("Invalid species score gap mapping")
    if score_gap_power:
        if not scored or overlap or filament or weighted:
            raise ValueError("Species score gaps require NCC scores and cannot be combined with other power mappings")
        return ("NCC = target YOLO score (0–1). Higher is more confident. "
                "Local Power ≈ 100 + 100 × (target score − strongest competing species score). "
                "Below 100 favours another species, 100 is a tie and above 100 favours the target. "
                "Each point represents 0.01. Set the minimum to 100 for outright wins or 105 for a lead of at least 0.05.")
    if filament:
        from filament_native import AXIS_LABELS
        if filament_power is None:
            return "NCC = filament confidence. Local Power = local variance divided by image variance."
        metrics = (filament_ncc,filament_power)
        text = (f"NCC = {AXIS_LABELS[filament_ncc]}. Local Power = {AXIS_LABELS[filament_power]}. "
                "Each segment shares both values with its entire filament.")
        if "arc_length_A" in metrics:
            text += " Raise the length minimum to exclude short filaments (500 Å = 50 nm)."
        if "curvature" in metrics:
            text += " Curvature measures total absolute turning per 100 nm."
        if "wiggle" in metrics:
            text += " Wiggliness measures absolute turning beyond the net bend per 100 nm."
        return text
    if not scored:
        return "No NCC or local-power scores were used for selection."
    return ("NCC = live picker centre score (0–1). " +
            ("Local power = 1 + 99 × predicted overlap (1–100). Lower its upper bound to exclude crowded particles. "
             "Both axes are model scores. Overlap is experimental." if overlap else
             "Local power = candidate density, 100 × N / (1 + N). N sums "+
             ("neighbour NCC × " if weighted else "")+"2^(-(distance / diameter)²) "
             "over other candidates within four diameters before NCC filtering. "
             "50 means one effective neighbour. Lower the upper limit to exclude dense regions. "
             "The density stays fixed when the NCC cutoff changes."))


def _initial_yolo_thresholds(job, picks, *, score_gap_power=False):
    """Widen clipping defaults once. Never modify the scores or finish the job."""
    keys = ("ncc_score_thresh", "lpower_thresh_min", "lpower_thresh_max")
    def read():
        info = job.interact("get_interactive_info", timeout=60)
        if info["num_particles_total"] != picks:
            raise ValueError("Inspect input count differs from the export")
        values = tuple(float(info[k]) for k in (*keys, "ncc_range_min", "lpower_range_min", "lpower_range_max"))
        if not all(map(math.isfinite, values)):
            raise ValueError("Invalid Inspect thresholds")
        return values

    initial = read()
    ncc, low, high, ncc_edge, low_edge, high_edge = initial
    changed = "Inspect thresholds differ from the initial settings. The picker left them unchanged."
    if ncc not in (0., max(0., ncc_edge)) or (low, high) != (low_edge, high_edge):
        return changed

    # CryoSPARC v5 uses strict comparisons and the slider ranges can omit
    # outliers. Check real exported values, including isolated picks at zero.
    data = job.load_input("particles", slots=["pick_stats"])
    scores = np.asarray(data["pick_stats/ncc_score"])
    power = np.asarray(data["pick_stats/power"])
    if scores.shape != (picks,) or power.shape != (picks,):
        raise ValueError("Missing Inspect scores")
    s_min, p_min, p_max = scores.min(), power.min(), power.max()
    ceiling = 200. if score_gap_power else 100.
    if not (0 <= s_min <= scores.max() <= 1 and 0 <= p_min <= p_max <= ceiling):
        raise ValueError("Unexpected YOLO score range")
    target = (ncc if s_min > ncc else (0. if s_min > 0 else -.01),
              low if p_min > low else -1.,
              high if p_max < high else ceiling + 1.)
    # The v5.1 browser clamps handles even when the server accepts padded
    # thresholds. It rounds power to whole numbers and NCC to hundredths.
    # Compare JS numbers, including the effect of float32 score storage.
    handle_ncc = max(float(f"{ncc_edge:.2f}"), math.floor(target[0]*100+.5)/100)
    handle_low = math.floor(max(low_edge, target[1])+.5)
    handle_high = math.floor(min(high_edge, target[2])+.5)
    hidden = int(np.count_nonzero((scores.astype(float) <= handle_ncc) |
                                  (power <= handle_low) | (power >= handle_high)))
    if hidden:
        warning = (f"Inspect’s sliders may hide {hidden:,} of {picks:,} picks even at full range. "
                   "Moving either slider can exclude them from output. "
                   "For all picks, extract from the External job.")
    else:
        warning = None
    if target == initial[:3]:
        return warning
    # Loading pick_stats can take time. Recheck for edits immediately before
    # sending one request. Never retry, even if a response is lost.
    if read() != initial:
        return changed
    job.interact("set_thresholds", dict(zip(keys, target)), timeout=60)
    ncc, low, high = read()[:3]
    if not (s_min > ncc and p_min > low and p_max < high):
        return "Inspect still excludes some exported picks. Check the NCC and Local Power limits before finishing."
    return warning


def start_inspector(project,workspace,job_id,count,picks,*,instance_info=None,created=None,scored=False,
                    overlap=False,weighted=False,filament=False,filament_power="arc_length_A",
                    filament_ncc="confidence",yolo=False,on_warning=None,score_gap_power=False):
    """Open a native interactive review. Never accept, reject or finalize on the reviewer's behalf."""
    project,workspace,job_id = ident(project,"P"),ident(workspace,"W"),ident(job_id,"J")
    controller = connect(SimpleNamespace(project=project,instance_info=instance_info or Path.home()/"instance_info.json"))
    source_job = controller.find_job(job_id)
    if source_job.status!="completed":
        raise ValueError("Wait for the picker job to finish")
    connections = {}
    for name,n in (("particles",picks),("micrographs",count)):
        if name not in source_job.outputs or source_job.outputs[name].num_items!=n:
            raise ValueError(f"Expected {n} {name} from {job_id}")
        connections[name]=(job_id,name)
    if scored and not any(v.name=="pick_stats" for v in source_job.outputs["particles"].results):
        raise ValueError("Missing model scores")
    if filament and not {"ctf","filament","pick_stats"} <= {v.name for v in source_job.outputs["particles"].results}:
        raise ValueError("Missing filament, CTF or score metadata")
    if score_gap_power:
        title = f"Inspect · {job_id} · NCC = target score · {GAP_POWER_TITLE}"
    elif filament and filament_power is not None:
        from filament_native import AXIS_LABELS, axis_config
        axis_config(dict(filament_ncc=filament_ncc,filament_power=filament_power))
        title = f"Inspect · {job_id} · NCC = {AXIS_LABELS[filament_ncc]} · Local Power = {AXIS_LABELS[filament_power]}"
    elif filament:
        title = f"Inspect Particle Picks · Filaments · {job_id}"
    elif overlap:
        title = f"Inspect · {job_id} · NCC = centre · Local power = overlap"
    else:
        title = f"Inspect Particle Picks · Live picker {job_id} · {count:,} micrographs"
    job = controller.create_job(workspace_uid=workspace,type="inspect_picks_v2",
                title=title,
                desc=f"{picks:,} predicted centres from {job_id}. Original aligned coordinates. "
                     +score_description(scored,overlap,weighted,filament,filament_power,filament_ncc,
                                        score_gap_power=score_gap_power),
                connections=connections,params=dict(calibrate_ncc=False,calibrate_pow=False,
                       do_auto_cluster=False,n_mic_to_plot=min(count,16)))
    if created:
        created(job.uid,"building")
    job.queue()
    if created:
        created(job.uid,"queued")
    # Large Inspect jobs can take several minutes to load all the particle rows.
    job.wait_for_status(("waiting","completed","failed","killed"),timeout=900)
    job=controller.find_job(job.uid)
    if created:
        created(job.uid,job.status)
    if job.status in ("queued","launched","started","running"):
        raise TimeoutError(f"Inspect Particle Picks {job.uid} is still {job.status}. Follow the existing job in CryoSPARC.")
    if job.status not in ("waiting","completed"):
        raise RuntimeError(f"Inspect Particle Picks {job.uid} is {job.status}. Check its log.")
    for name,expected in connections.items():
        actual=[(v.job_uid,v.output) for v in job.inputs[name].connections]
        if actual!=[expected]:
            raise RuntimeError(f"Unexpected {name} connection to {job.uid}")
    if job.status == "waiting" and picks and yolo and scored and (weighted or score_gap_power) and not (overlap or filament):
        try:
            warning = _initial_yolo_thresholds(job, picks, score_gap_power=score_gap_power)
        except Exception:
            # Interactive actions vary across CryoSPARC versions. Leave the
            # newly created job available and never expose SDK credentials.
            warning = ("Could not verify that Inspect includes every pick. "
                       "Check the NCC and Local Power limits and selected count before finishing.")
        if warning:
            if on_warning:
                on_warning(warning)
            else:
                print(f"Warning for {job.uid}. {warning}", file=sys.stderr)
    return job.uid


def _training_labels(training, project_id, filament):
    """Freeze only reviewed labels, indexed against their own sample rather than the batch."""
    manifest = training["manifest"]
    validate_manifest(manifest, project_id)
    images = manifest["images"]
    if manifest.get("bridge")=="relion" or filament != ("events" in training):
        raise ValueError("Training labels and CryoSPARC run have different sources or modes")
    segments = {}
    if filament:
        from filament_native import event_columns
        indices = {item["uid"]:i for i,item in enumerate(images)}
        rows, xy, tracks = [], [], set()
        for event in training["events"]:
            i = indices.pop(uid(event["uid"]), None)
            if i is None:
                raise ValueError("Unknown or repeated training exposure")
            for key, arr in event_columns(event, tracks).items():
                if key.startswith("filament/"):
                    segments.setdefault(key,[]).append(arr)
            xy.extend(event["xy"])
            rows.extend([i]*len(event["xy"]))
    else:
        rows, xy = training["rows"], training["xy"]
    limit = manifest.get("review",{}).get("training",len(images))
    if (not rows or type(limit) is not int or not 0<limit<=len(images)
            or any(type(i) is not int or not 0<=i<limit for i in rows)):
        raise ValueError("Expected picks on training images only")
    rows = np.asarray(rows,dtype=np.intp)
    return SimpleNamespace(manifest=manifest,rows=rows,xy=_pick_coordinates(rows,np.asarray(xy),segments),
                           segments=segments)


def _training_source(project, src, labels):
    """Reuse already reloaded metadata for a batch on the same exposure group."""
    manifest = labels.manifest
    if (manifest["job"]+":"+manifest["group"] == src.endpoint and
            manifest.get("sources",{}).get("denoised") == getattr(src.denoised,"endpoint",None)):
        _validate_snapshot(src,manifest,labels_only=True)
        return src
    return reload_source(project,manifest,labels_only=True)


def _filament_values(project, src, items, rows, segments, values, *, scored):
    from filament_native import complete_columns
    parent = inspector_parent(src)
    if parent is None:
        raise ValueError("Filament output requires CTF and microscope metadata")
    index = np.asarray([parent.rows[f["uid"]] for f in items],dtype=np.intp)[rows]
    for key, data in complete_columns(segments,parent.data,index).items():
        if scored or not key.startswith("pick_stats/"):
            values[key] = data
    values["location/exp_group_id"] = values["ctf/exp_group_id"]
    values["location/min_dist_A"] = np.zeros(len(rows),np.float32)
    apply_filament_defocus(project,parent,values)


def _particle_output(job, name, items, rows, diameter, values):
    output = job.alloc_output(name,len(rows))
    fields = columns(output)
    if diameter is not None:
        for key in ("location/diameter_A","location/particle_diameter_A"):
            if key in fields:
                values[key] = np.full(len(rows),diameter,dtype=np.float32)
    if "location/micrograph_idx" in fields:
        values["location/micrograph_idx"] = np.asarray([f["idx"] for f in items])[rows]
    if "location/exp_group_id" not in fields:
        values.pop("location/exp_group_id",None)
    for key, arr in values.items():
        output[key][:] = arr
    particle_ids = np.asarray(output["uid"]).copy()
    if np.unique(particle_ids).size != len(rows):
        raise ValueError("CryoSPARC allocated nonunique particle UIDs")
    return output, particle_ids


class ExternalRun:
    def __init__(self, project, job, src, manifest):
        self.uid, self.job, self.project = job.uid, job, project
        self.src, self.manifest = src, manifest
        self.total = len(manifest["images"])
        self.saved = None
        self.labels = self.training_saved = None
        self.has_exposures = inspector_parent(src) is not None
        self.event = None
        self.last_log = self.last_poll = -math.inf
        self.done = self.picks = self.seconds = 0
        self.start_count = None

    def check_status(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_poll < 3:
            return
        self.last_poll = now
        controllers = [self.job, self.src.job]
        if self.src.denoised and self.src.denoised.job.uid != self.src.job.uid:
            controllers.append(self.src.denoised.job)
        for controller in controllers:
            refresh = getattr(controller, "refresh", None)
            if callable(refresh):
                refresh()
            status = getattr(getattr(controller, "model", None), "status", None) or getattr(controller,"status","")
            if status in ("killed", "failed", "aborted", "stopped", "kill_requested"):
                raise InterruptedError(f"CryoSPARC job {controller.uid} is {status}")
        _check_revisions(self.src,self.manifest)

    def progress(self, done, total, picks, elapsed_seconds):
        """Call from the coordinator. Throttle controller requests independently of checkpoints."""
        if self.saved is not None:
            raise RuntimeError("Particle locations have already been saved")
        if (total != self.total or not self.done <= done <= total or picks < self.picks
                or not math.isfinite(elapsed_seconds) or elapsed_seconds < self.seconds):
            raise ValueError("Expected monotonic picker progress with the manifest field count")
        self.done, self.picks, self.seconds = done, picks, elapsed_seconds
        if self.start_count is None:
            self.start_count = done if elapsed_seconds == 0 else 0
        self.check_status()
        now = time.monotonic()
        if done < total and now-self.last_log < 2:
            return
        self.last_log = now
        rate = (done-self.start_count)/elapsed_seconds if elapsed_seconds else 0.
        eta = f"{(total-done)/rate:.0f} s" if rate else "—"
        filled = int(24*done/total)
        bar = "█"*filled + "░"*(24-filled)
        line = (f"[{bar}] {100*done/total:.1f}%  {done:,}/{total:,} images  {picks:,} picks  "
                f"{elapsed_seconds:.1f} s  {rate:.2f}/s  ETA {eta}")
        options = {"id":self.event} if self.event is not None else {"name":"picker_progress"}
        try:
            event = self.job.log(line, **options)
        except TypeError:
            event = self.job.log(line)
        if event is not None:
            self.event = event

    def finish(self, picks_path, diameter=None):
        """Save a complete run once. Final read-back follows job.run() on context exit."""
        if self.saved is not None:
            raise RuntimeError("Already saved")
        if self.done != self.total:
            raise ValueError("Finish requires progress for every micrograph")
        self.check_status(force=True)
        skipped = {}
        rows, xy, value, stats = read_picks(picks_path,self.manifest["images"],complete=True,
                                           with_scores=True,skipped=skipped)
        if self.picks != len(rows):
            raise ValueError("Final particle count differs from progress")
        if diameter is None:
            diameter = value if value is not None else self.manifest.get("diameter_A")
        if diameter is not None:
            positive(diameter,"particle diameter")
        self.src = reload_source(self.project, self.manifest)
        self._save(rows, xy, diameter, stats, skipped)
        return self.uid

    def _save(self, rows, xy, diameter, stats, skipped=None):
        items = self.manifest["images"]
        if skipped:
            self.job.log(skip_summary(skipped, items))
        values = location_columns(self.src, items, rows, xy)
        job = self.job
        if (self.scored!=bool(stats) or self.overlap!=("overlap" in stats)
                or self.filament!=("filament" in stats) or self.score_gap_power!=("score_gaps" in stats)):
            raise ValueError("Pick statistics differ from the declared output")
        if stats:
            values["pick_stats/ncc_score"] = stats["scores"]
            if self.filament:
                if stats["filament_axes"]!=self.filament_axes:
                    raise ValueError("Filament score mapping differs from the frozen run")
                _filament_values(self.project,self.src,items,rows,stats["filament"],values,scored=True)
                for key in ("pick_stats/ncc_score","pick_stats/power"):
                    if len(rows) and np.ptp(values[key])==0:
                        job.log(f"All traces have the same {key}. Inspect may hide them with strict thresholds.")
            elif self.overlap:
                values["pick_stats/power"] = (1+99*stats["overlap"].astype(np.float64)).astype(np.float32)
            elif self.score_gap_power:
                values["pick_stats/power"] = species_gap_power(stats["score_gaps"])
            else:
                values["pick_stats/power"] = density_power(values,diameter,stats["scores"] if self.weighted else None)
        if diameter is not None:
            job.log(f"Picker diameter {diameter:g} Å")
        output, particle_ids = _particle_output(job,"particles",items,rows,diameter,values)
        labels = self.labels
        if labels is not None:
            src = _training_source(self.project, self.src, labels)
            images = labels.manifest["images"]
            trained = location_columns(src,images,labels.rows,labels.xy)
            if labels.segments:
                _filament_values(self.project,src,images,labels.rows,labels.segments,trained,scored=False)
            extra, ids = _particle_output(job,"training_picks",images,labels.rows,diameter,trained)
        save_exposures(job,self.src,items)
        job.save_output("particles",output)
        self.saved = particle_ids, values
        if len(rows):
            job.log(f"Saved {len(rows):,} particle locations. No extraction requested.")
        else:
            job.log("No detections passed the filters. Saved an empty particles output. "
                    "Start a new run with a lower cutoff or less restrictive filters.")
        if labels is not None:
            job.save_output("training_picks",extra)
            self.training_saved = ids, trained
            job.log(f"Saved {len(ids):,} training picks from {src.endpoint} as training_picks. "
                    "Use the original training micrographs for extraction. No score cutoff applied.")


@contextlib.contextmanager
def external(project, workspace, src, manifest, title,scored=False,overlap=False,weighted=False,
             filament=False,filament_axes=None,score_gap_power=False,training=None):
    if overlap and not scored:
        raise ValueError("Overlap requires a centre score")
    parent = inspector_parent(src)
    if filament and (parent is None or overlap or not scored):
        raise ValueError("Filament output requires track scores, CTF and microscope metadata")
    if filament:
        from filament_native import axis_config
        filament_axes = axis_config(filament_axes or {})
    labels = None
    if training is not None:
        labels = _training_labels(training,manifest["project"],filament)
        original = _training_source(project,src,labels)
        if filament and inspector_parent(original) is None:
            raise ValueError("Training filaments require CTF and microscope metadata")
    description = score_description(scored,overlap,weighted,filament,score_gap_power=score_gap_power,
                                    **(filament_axes or {}))
    if score_gap_power:
        job = project.create_external_job(workspace_uid=workspace, title=f"{title} · {GAP_POWER_TITLE}",
                                          desc=description)
    else:
        job = project.create_external_job(workspace_uid=workspace, title=title)
    print(f"Created {manifest['project']}/{job.uid}", flush=True)
    views = [RAW,"ctf","mscope_params"]
    slots = views.copy() if parent and parent.endpoint==src.endpoint else [RAW]
    if src.denoised:
        d = src.denoised
        spec = d.job.outputs[d.group]
        dtype = next(s.dtype for s in (*spec.slots, *spec.results) if s.name == DENOISED)
        slot = {"name":DENOISED, "dtype":dtype, "required":True}
        if d.endpoint == src.endpoint:
            slots.append(slot)
    job.add_input(type="exposure", name="micrographs", min=1, max=1, slots=slots)
    if job.connect(target_input="micrographs", source_job_uid=src.job.uid,
                   source_output=src.group) is False:
        raise RuntimeError(f"Could not connect {src.endpoint} to {job.uid}")
    if src.denoised and d.endpoint != src.endpoint:
        companion = views+[slot] if parent is d else [slot]
        job.add_input(type="exposure", name="denoised", min=1, max=1, slots=companion)
        if job.connect(target_input="denoised",source_job_uid=d.job.uid,source_output=d.group) is False:
            raise RuntimeError(f"Could not connect {d.endpoint} to {job.uid}")
    particle_slots = ["location"]+(["pick_stats"] if scored else [])
    if filament:
        particle_slots.extend(["filament","ctf"])
    job.add_output(type="particle", name="particles", slots=particle_slots)
    if labels is not None:
        # Keep training provenance when predicting on a different exposure group.
        connected = {src.endpoint,getattr(src.denoised,"endpoint",None)}
        if original.endpoint not in connected:
            job.add_input(type="exposure",name="training_micrographs",min=1,max=1,slots=[RAW])
            if job.connect(target_input="training_micrographs",source_job_uid=original.job.uid,
                           source_output=original.group) is False:
                raise RuntimeError(f"Could not connect training source {original.endpoint} to {job.uid}")
        job.add_output(type="particle",name="training_picks",
                       slots=["location"]+(["filament","ctf"] if filament else []))
    if parent is not None:
        passthrough = "micrographs" if parent.endpoint==src.endpoint else "denoised"
        exported_slots = [RAW]
        if src.denoised and d.endpoint!=parent.endpoint:
            exported_slots.append({"name":DENOISED, "dtype":dtype})
        job.add_output(type="exposure",name="micrographs",passthrough=passthrough,slots=exported_slots)
    run = ExternalRun(project, job, src, manifest)
    run.labels = labels
    run.scored,run.overlap,run.weighted = scored,overlap,weighted
    run.score_gap_power = score_gap_power
    run.filament = filament
    run.filament_axes = filament_axes
    with job.run():
        if scored:
            job.log(description)
        job.log(f"Aligned source {src.endpoint}. {run.total:,} images. Binning {manifest['bin']}×.")
        if manifest.get("sources"):
            job.log("Export inputs " + json.dumps(manifest["sources"],sort_keys=True))
        try:
            yield run
            if run.saved is None:
                raise RuntimeError("Incomplete picker run. finish() was not called.")
        except BaseException:
            if run.saved is None:
                with contextlib.suppress(Exception):
                    job.log(f"Stopped after {run.done:,}/{run.total:,} fields. No locations saved.")
            raise
    if run.saved is None:
        raise RuntimeError("External job ended without particle locations")
    verify_output(project, job.uid, *run.saved)
    if labels is not None:
        verify_output(project, job.uid, *run.training_saved, name="training_picks")
    if parent is not None:
        verify_exposures(project,job.uid,manifest["images"],run.src)
    print(f"Verified {manifest['project']}/{job.uid}:particles", flush=True)


@contextlib.contextmanager
def live_run(project, workspace, manifest, *, instance_info=None, title=None, scored=False,
             overlap=False, weighted=False, filament=False, filament_axes=None, score_gap_power=False, training=None):
    """Explicitly start a monitored External job for a batch. Does not touch Live picks.

    Call run.progress(done, total, picks, elapsed_seconds) as results arrive, then
    run.finish(jsonl_path, diameter). Raising inside this block aborts the job.
    """
    project, workspace = ident(project,"P"), ident(workspace,"W")
    validate_manifest(manifest,project)
    controller = connect(SimpleNamespace(project=project,instance_info=instance_info or Path.home()/"instance_info.json"))
    controller.find_workspace(workspace)
    src = reload_source(controller, manifest)
    title = title or f"Picker inference · {src.job.uid} · {len(manifest['images']):,} images"
    with external(controller,workspace,src,manifest,title,scored,overlap,weighted,filament,filament_axes,
                  score_gap_power=score_gap_power,training=training) as run:
        yield run


def publish_picks(project, workspace, folder, picks, *, publish=False, offline=False,
                  instance_info=None, diameter=None, title=None, weighted=False, created=None, log=None,
                  filament=None, score_gap_power=None, training=None):
    """Validate reviewed fractional centres. Only explicit publish=True creates a job."""
    if type(publish) is not bool or (offline and publish):
        raise ValueError("Select either offline checking or explicit publication")
    project, workspace = ident(project,"P"), ident(workspace,"W")
    path = Path(folder).expanduser()
    manifest = json.loads(read_json(path/"manifest.json" if path.is_dir() else path))
    validate_manifest(manifest, project)
    items = manifest["images"]
    skipped = {}
    rows,xy,value,stats = read_picks(picks,items,with_scores=True,skipped=skipped)
    if filament is not None and filament!=("filament" in stats):
        raise ValueError("Filament columns differ from the declared output")
    filament = "filament" in stats
    has_gaps = "score_gaps" in stats
    if score_gap_power is not None and score_gap_power is not has_gaps:
        raise ValueError("Species score gaps differ from the declared output")
    score_gap_power = has_gaps
    if score_gap_power and weighted:
        raise ValueError("Choose species score gap or weighted density for Local Power")
    if diameter is None:
        diameter = value if value is not None else manifest.get("diameter_A")
    if diameter is not None:
        positive(diameter,"particle diameter")
    elif stats and "overlap" not in stats and not score_gap_power:
        raise ValueError("Centre-only scores require the particle diameter in Å")
    print(f"Validated {len(xy):,} picks on {len(np.unique(rows)):,} micrographs for {project}/{workspace}.")
    if offline:
        print("Offline check complete. Source and workspace were not queried.")
        return None
    controller = connect(SimpleNamespace(project=project,instance_info=instance_info or Path.home()/"instance_info.json"))
    controller.find_workspace(workspace)
    src = reload_source(controller, manifest)
    if not publish:
        print("Dry run complete. Pass --publish to create a new External job.")
        return None
    version = hashlib.sha256(rows.tobytes() + xy.tobytes()).hexdigest()[:12]
    title = title or f"Picker locations · {src.job.uid} · {len(rows):,} picks · {version}"
    with external(controller,workspace,src,manifest,title,bool(stats),"overlap" in stats,weighted,
                  filament,stats.get("filament_axes"),score_gap_power=score_gap_power,training=training) as run:
        if created:
            created(run.uid,run.has_exposures)
        if log:
            run.job.log(log)
        run._save(rows,xy,diameter,stats,skipped)
    return run.uid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    commands = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("project",help="Project UID, e.g. P1")
    common.add_argument("--instance-info",type=Path,help="Credentials file (default ~/instance_info.json)")
    exp = commands.add_parser("export",parents=[common],allow_abbrev=False,help="Read-only micrograph export")
    exp.set_defaults(func=export_subset)
    exp.add_argument("job",help="Job UID or JOB:OUTPUT with aligned micrographs")
    exp.add_argument("folder",type=Path,help="New directory for manifest and image arrays")
    exp.add_argument("--project-dir",type=Path,help="Local mount of the project")
    exp.add_argument("--bin",type=int,help="Integer bin (overrides automatic binning)")
    exp.add_argument("--diameter",type=float,help="Particle diameter in Å, targets ~96 px. Default bin 1 otherwise.")
    exp.add_argument("--offset",type=int,default=0,help="Skip this many source exposures")
    exp.add_argument("--limit",type=int,help="Maximum exposures in source order")
    exp.add_argument("--masks",help="Job or JOB:OUTPUT containing native junk masks")
    exp.add_argument("--mask-classes",help="Comma-separated native classes for unconfigured masks only")
    exp.add_argument("--denoised",help="Job or JOB:OUTPUT with micrograph_blob_denoised and aligned parent")
    exp.add_argument("--references",help="Particle job or JOB:OUTPUT supplying reference centres")
    exp.add_argument("--refine-centres",action="store_true",help="Subtract alignments3D shifts from references")
    pub = commands.add_parser("publish",parents=[common],allow_abbrev=False,help="Validate picks or publish a new version")
    pub.set_defaults(func=publish_picks)
    pub.add_argument("workspace",help="Destination workspace, e.g. W5")
    pub.add_argument("folder",type=Path,help="Manifest file or directory containing manifest.json")
    pub.add_argument("picks",type=Path,help="Review JSON or per-field JSONL")
    pub.add_argument("--title",help="Title of the new External job")
    pub.add_argument("--diameter",type=float,help="Override the reviewed particle diameter in Å")
    mode = pub.add_mutually_exclusive_group()
    mode.add_argument("--offline",action="store_true",help="Validate local files only")
    mode.add_argument("--publish",action="store_true",help="Explicitly create a new External job")
    args = vars(parser.parse_args(argv))
    return args.pop("func")(**args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as e:
        sys.exit(str(e))
