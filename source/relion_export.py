# SPDX-License-Identifier: AGPL-3.0-only
"""Publish a complete picker checkpoint for RELION's Extract job.

The run's coordinates.star references local files directly. The downloaded
ZIP instead contains a list relative to the RELION project directory.
No paths from the input STAR file are ever used as output filenames.
"""
from contextlib import contextmanager, ExitStack
import fcntl
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from relion_star import records, write_star


_LIST = ("rlnMicrographName", "rlnMicrographCoordinates")
_POINT = ("rlnCoordinateX", "rlnCoordinateY", "rlnAutopickFigureOfMerit")
_HELIX = ("rlnHelicalTubeID", "rlnAngleTiltPrior", "rlnAnglePsiPrior",
          "rlnHelicalTrackLengthAngst", "rlnAnglePsiFlipRatio", "rlnAngleRotFlipRatio")
_SEGMENT = _POINT[:2] + ("rlnClassNumber", _POINT[2]) + _HELIX


def _psi_prior(trace, delta):
    """Follow the edge containing each centre, as in RELION src/autopicker.cpp.

    The fitted path is sampled at uniform arc intervals with both ends
    retained (filament_model.resample). At a vertex use the incoming edge.
    The first centre uses the first edge. Do not fold at +/-90 degrees.
    """
    if "curve" in trace:
        from filament_model import arc
        curve = np.asarray(trace["curve"], dtype=np.float64)
        if curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 2 or not np.isfinite(curve).all():
            raise ValueError("Invalid fitted RELION centreline.")
        s = arc(curve)
        if np.any(np.diff(s) <= 0):
            raise ValueError("Expected distinct consecutive centreline vertices.")
        positions = np.linspace(0, s[-1], len(delta) + 1)
        direction = np.diff(curve, axis=0)[np.searchsorted(s[1:], positions, side="left")]
    else:
        # A trace supplied as segment centres only is itself a polyline.
        direction = np.vstack((delta[0], delta))
    return -np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))


def encode_segments(item, traces, factor):
    """Convert ordered centres to RELION helical AutoPick rows with unknown polarity."""
    width_height = np.asarray(item["native_shape"][::-1])
    pixel = item["native_psize_A"]
    fields = {name: [] for name in _HELIX}
    event = dict(uid=item["uid"], xy=[], scores=[], filament=fields)
    for tube, trace in enumerate(traces, 1):
        points = np.asarray(trace["points"], dtype=np.float64)
        score = float(trace["score"])
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not 0 <= score <= 1
                or not np.all((points >= 0) & (points < width_height // factor))):
            raise ValueError("Expected at least two in-bounds RELION centres and a valid trace score.")
        native = (points + .5) * factor - .5
        delta = np.diff(native, axis=0)
        distance = np.hypot(*delta.T) * pixel
        if not np.all(np.isfinite(distance) & (distance > 0)):
            raise ValueError("RELION segments need distinct consecutive centres and positive sampling.")
        psi = _psi_prior(trace, delta)
        n = len(points)
        event["xy"].extend((native / width_height).tolist())
        event["scores"].extend([score] * n)
        fields["rlnHelicalTubeID"].extend([tube] * n)
        fields["rlnAngleTiltPrior"].extend([90] * n)
        fields["rlnAnglePsiPrior"].extend(psi.tolist())
        fields["rlnHelicalTrackLengthAngst"].extend([0., *np.cumsum(distance).tolist()])
        fields["rlnAnglePsiFlipRatio"].extend([.5] * n)
        fields["rlnAngleRotFlipRatio"].extend([.5] * n)
    return event


def tube_count(event):
    """Validate the native checkpoint without accepting another bridge's conventions."""
    fields = event["filament"]
    n = len(event["xy"])
    if (not isinstance(fields, dict) or fields.keys() != set(_HELIX)
            or any(not isinstance(column, list) or len(column) != n for column in fields.values())):
        raise ValueError("Expected RELION helical metadata for every segment.")
    current = size = 0
    last = 0.
    for tube, tilt, psi, position, psi_flip, rot_flip in zip(*(fields[k] for k in _HELIX)):
        if (type(tube) is not int or tilt != 90 or not -180 <= psi <= 180
                or psi_flip != .5 or rot_flip != .5 or not math.isfinite(position)):
            raise ValueError("Invalid RELION tube or angular prior.")
        if tube != current:
            if tube != current+1 or position != 0 or size == 1:
                raise ValueError("Invalid RELION tube identifier or starting distance.")
            current, size = tube, 0
        elif position <= last or not current:
            raise ValueError("RELION track distance must increase within each tube.")
        size += 1
        last = position
    if size == 1:
        raise ValueError("A helical tube needs at least two centres.")
    return current


def _rows(item, event):
    h, w = item["native_shape"]
    xy, scores = event.get("xy"), event.get("scores")
    if (not isinstance(xy, list) or not isinstance(scores, list) or len(scores) != len(xy)
            or any(type(n) is not int or n <= 0 for n in (w, h))):
        raise ValueError("Expected one confidence per pick and valid native image dimensions.")
    for i, (point, score) in enumerate(zip(xy, scores)):
        if (not isinstance(point, list) or len(point) != 2
                or any(type(v) not in (float, int) or not 0 <= v < 1 for v in point)
                or type(score) not in (float, int) or not 0 <= score <= 1):
            raise ValueError("Invalid fractional centre or confidence for RELION export.")
        # Batch XY already includes the bin centre and native border correction.
        centre = (point[0] * w, point[1] * h)
        if "filament" in event:
            # One detector class. Keep the trace confidence as FOM.
            yield (*centre, 1, score, *(event["filament"][k][i] for k in _HELIX))
        else:
            yield (*centre, score)


def _name(i):
    return f"picks/{i:08d}.star"


@contextmanager
def _existing(target):
    """Pin both directories and refuse symlinks or special files, including during a download."""
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_NOFOLLOW
        def directory(path, parent=None):
            fd = os.open(path, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd
        base = directory(target)
        picks = directory("picks", base)

        def read(name):
            # Callers only use fixed names or _name(i), never input from a STAR cell.
            parent = picks if name.startswith("picks/") else base
            fd = os.open(Path(name).name, flags | os.O_NONBLOCK | os.O_NOCTTY, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                entry = os.fstat(fd)
                if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
                    raise ValueError("Unsafe RELION coordinate file.")
                return stream.read()
        yield read


def _write_coordinates(stream, items, checkpoint, stage):
    digest = sha256()
    contents = sha256()
    tracks = 0
    count = 0
    helical = None
    (stage / "picks").mkdir()
    for i, item in enumerate(items, 1):
        line = stream.readline()
        if not line.endswith(b"\n"):
            raise ValueError(f"Missing or truncated pick row {i}.")
        digest.update(line)
        event = json.loads(line)
        if not isinstance(event, dict) or event.get("uid") != item["uid"]:
            raise ValueError(f"Micrograph mismatch at pick row {i}.")
        if helical is None:
            helical = "filament" in event
        if helical != ("filament" in event):
            raise ValueError("Mixed particle and filament predictions in one batch.")
        if helical:
            tracks += tube_count(event)
        columns = _SEGMENT if helical else _POINT
        # Keep the loop header even for zero-pick micrographs.
        write_star(stage / _name(i), [("", columns, _rows(item, event))])
        contents.update(sha256((stage / _name(i)).read_bytes()).digest())
        count += len(event["xy"])
    if (stream.tell() != checkpoint.get("size") or stream.read(1)
            or count != checkpoint.get("picks") or digest.hexdigest() != checkpoint.get("sha256")):
        raise ValueError("The pick file does not match its completed checkpoint.")
    (stage / "picks.sha256").write_text(contents.hexdigest())
    return count, tracks


def export(folder, manifest, destination):
    """Stream one micrograph at a time into a new, atomic subdirectory of the run."""
    folder = Path(folder).resolve(strict=True)
    target = Path(destination)
    if target.parent.resolve() != folder or target.name in ("", ".", ".."):
        raise ValueError("The coordinates must be saved inside the picker run.")
    target = folder / target.name
    items = manifest["images"]
    if (not items or len({r["uid"] for r in items}) != len(items)
            or len({r["file"] for r in items}) != len(items)
            or any(not isinstance(r["file"], str) or not r["file"].strip() for r in items)):
        raise ValueError("Expected distinct micrograph names and identifiers.")
    with (folder / "picks.jsonl").open("r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise FileExistsError("RELION coordinates already exist for this run.")
        checkpoint = json.loads((folder / "picks.commit.json").read_text())
        if checkpoint.get("done") != len(items):
            raise ValueError("Finish picking all selected micrographs before export.")
        with TemporaryDirectory(dir=folder, prefix=".relion-") as tmp:
            stage = Path(tmp) / "export"
            stage.mkdir()
            count, tubes = _write_coordinates(stream, items, checkpoint, stage)
            prefix = "LivePicker_" + checkpoint["sha256"][:16]
            for filename, base in (("coordinates.star", target), ("project.star", Path(prefix))):
                rows = ((item["file"], str(base / _name(i))) for i, item in enumerate(items, 1))
                # RELION 5 reads this table by name. RELION 4 also accepts it.
                write_star(stage / filename, [("coordinate_files", _LIST, rows)])
            if target.exists():
                # A crash between directory publication and the hub's final state
                # update must be recoverable without trusting a stale or edited export.
                with _existing(target) as read:
                    for path in (stage / "picks.sha256", *stage.rglob("*.star")):
                        if path.read_bytes() != read(str(path.relative_to(stage))):
                            raise FileExistsError("The existing RELION export differs from this run.")
            else:
                stage.rename(target)
    return dict(coordinates="coordinates.star", portable=prefix+"/coordinates.star",
                images=len(items), picks=count, filaments=tubes)


def stage_job(folder, manifest, stage, job):
    """Copy the verified STARs. Edits in ManualPick must never affect the checkpoint."""
    (stage / "picks").mkdir()
    items = manifest["images"]
    checkpoint = json.loads((folder / "picks.commit.json").read_text())
    if not items or checkpoint["done"] != len(items):
        raise ValueError("Complete the run before publishing to RELION.")
    digest = sha256()
    with _existing(folder / "relion") as read:
        index = records(StringIO(read("project.star").decode("utf-8")))
        prefix = "LivePicker_" + checkpoint["sha256"][:16]
        for i, item in enumerate(items, 1):
            filename = _name(i)
            if next(index, None) != ("coordinate_files", dict(zip(_LIST, (item["file"], prefix + "/" + filename)))):
                raise ValueError(f"Incorrect coordinate list at row {i}.")
            data = read(filename)
            digest.update(sha256(data).digest())
            (stage / filename).write_bytes(data)
        if next(index, None) or digest.hexdigest() != read("picks.sha256").decode("ascii"):
            raise ValueError("The private coordinate export changed after picking.")
    rows = ((item["file"], job + "/" + _name(i)) for i, item in enumerate(items, 1))
    write_star(stage / "autopick.star", [("coordinate_files", _LIST, rows)])


def archive(destination, stream):
    """Create a portable ZIP for extraction directly into the RELION project."""
    prefix = None
    with _existing(destination) as read, ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as output:
        project = read("project.star")
        for i, (block, row) in enumerate(records(StringIO(project.decode("utf-8"))), 1):
            link = row.get("rlnMicrographCoordinates", "")
            if prefix is None:
                prefix = link.partition("/")[0]
                if not re.fullmatch(r"LivePicker_[a-f0-9]{16}", prefix):
                    raise ValueError("Unexpected RELION archive folder.")
            if block != "coordinate_files" or link != prefix+"/"+_name(i):
                raise ValueError(f"Invalid RELION coordinate file at row {i}.")
            output.writestr(link, read(_name(i)))
        if prefix is None:
            raise ValueError("The RELION coordinate list is empty.")
        output.writestr(prefix+"/coordinates.star", project)
