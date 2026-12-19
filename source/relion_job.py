# SPDX-License-Identifier: AGPL-3.0-only
"""Register completed picks in a trusted RELION 4/5 project with its own pipeliner."""
from functools import lru_cache
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
from tempfile import TemporaryDirectory

from relion_bridge import verify_images
from relion_export import stage_job
from relion_star import star_records, star_table


NODE = {4: "MicrographsCoords.star.relion.autopick",
        5: "MicrographCoordsGroup.star.relion.autopick"}
PIPELINE = "default_pipeline.star"


def _run(binary, directory, *arguments):
    try:
        result = subprocess.run([binary, *arguments], cwd=directory, timeout=90,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
    except subprocess.TimeoutExpired:
        raise RuntimeError("The RELION pipeliner timed out. Check the project before retrying.") from None
    if result.returncode:
        raise RuntimeError("RELION could not complete the request. " + result.stdout.strip()[-400:])
    return result.stdout


@lru_cache(maxsize=4)
def _version(binary):
    # RELION writes version information to stderr on some builds.
    version = re.search(r"RELION\s+version\s*:?\s*([0-9]+)\.", _run(binary, None, "--version"), re.I)
    if not version or int(version[1]) not in NODE:
        raise ValueError("Use RELION 4 or 5 to register an External job.")
    return int(version[1])


def _tools(project):
    binary = shutil.which("relion_pipeliner")
    if not binary or not Path(binary).is_absolute():
        raise ValueError("Add RELION 4 or 5 to PATH and restart the picker to create jobs.")
    for name in (PIPELINE, ".gui_externaljob.star", ".Nodes", "External"):
        if (project / name).is_symlink():
            raise ValueError(f"Cannot publish through a linked {name}.")
    pipeline = project / PIPELINE
    if not pipeline.is_file():
        raise ValueError("Open this project in RELION to initialise default_pipeline.star.")
    if not os.access(project, os.W_OK) or not os.access(pipeline, os.W_OK):
        raise ValueError("The original RELION project is read-only.")
    return binary, _version(binary)


def unavailable(project):
    try:
        _tools(project)
    except (ValueError, OSError, RuntimeError) as exc:
        return str(exc)
    return None


def input_star(project, job):
    # RELION passes options to a shell. Only a canonical, simple STAR path can
    # become an argument. Project and micrograph names never enter a command.
    hint = "Use a relative input STAR path with letters, digits, dots, underscores and hyphens."
    if (not isinstance(job, str) or not job.isprintable() or Path(job).is_absolute()
            or ".." in Path(job).parts or not job.endswith(".star")):
        raise ValueError(hint)
    path = (project / job).resolve()
    if not path.is_relative_to(project):
        raise ValueError("Choose a STAR file in this project.")
    name = path.relative_to(project).as_posix()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]*\.star", name):
        raise ValueError(hint)
    if not path.is_file():
        raise ValueError("Choose the original micrograph job in the RELION project.")
    return name


def _source(project, manifest):
    name = input_star(project, manifest["job"])
    path = project / name
    with path.open("rb") as stream:
        digest = sha256()
        for data in iter(lambda: stream.read(1048576), b""):
            digest.update(data)
    if digest.hexdigest() != manifest["star_sha256"]:
        raise ValueError("The RELION input STAR changed since this run. Check the original job.")
    verify_images(project,manifest["images"])
    return name


def _pipeline(project):
    tables = {}
    for key, row in star_records(project / PIPELINE):
        tables.setdefault(key, []).append(row)
    return tables


def _next_job(tables):
    general = tables.get("pipeline_general", [])
    if len(general) != 1 or not re.fullmatch(r"[1-9][0-9]*", general[0].get("rlnPipeLineJobCounter", "")):
        raise ValueError("Check the RELION pipeline job counter.")
    return "External/job%03d" % int(general[0]["rlnPipeLineJobCounter"])


def _check(tables, job, source, status, node=None):
    def has(block, **fields):
        return any(all(row.get(k) == v for k, v in fields.items()) for row in tables.get(block, ()))
    if not (has("pipeline_processes", rlnPipeLineProcessName=job+"/",
                rlnPipeLineProcessTypeLabel="relion.external", rlnPipeLineProcessStatusLabel=status)
            and has("pipeline_input_edges", rlnPipeLineEdgeFromNode=source, rlnPipeLineEdgeProcess=job+"/")):
        raise ValueError(f"Could not verify {job} as {status} in the original RELION pipeline.")
    if node:
        output = job + "/autopick.star"
        if not (has("pipeline_nodes", rlnPipeLineNodeName=output, rlnPipeLineNodeTypeLabel=node)
                and has("pipeline_output_edges", rlnPipeLineEdgeProcess=job+"/", rlnPipeLineEdgeToNode=output)):
            raise ValueError(f"Check the coordinate output node of {job} in RELION.")


def _check_options(path, command, source):
    options = star_table(path / "job.star", "joboptions_values")
    values = {r["rlnJobOptionVariable"]: r["rlnJobOptionValue"] for r in options}
    required = dict(fn_exe=command, in_mic=source, do_queue="No", nr_threads="1", other_args="")
    if (len(options) != len(values) or any(values.get(k) != v for k, v in required.items())
            or any(v and (k.startswith("param") or (k.startswith("in_") and k != "in_mic"))
                   for k, v in values.items())):
        raise ValueError("The scheduled External job does not match this picker run.")


def _matches(current, staged):
    """A retry can only reuse our own intact output, never edited files or links."""
    info = current.lstat()
    if info.st_uid != os.getuid():
        return False
    if staged.is_dir():
        if not stat.S_ISDIR(info.st_mode):
            return False
        # The complete picks directory moves in one rename. Missing or
        # additional coordinate files indicate an intervening change.
        names = {p.name for p in staged.iterdir()}
        return (names == {p.name for p in current.iterdir()} and
                all(_matches(current/name, staged/name) for name in names))
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return False
    expected = staged.read_bytes()
    fd = os.open(current, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
    with os.fdopen(fd, 'rb') as stream:
        return os.path.samestat(info, os.fstat(fd)) and stream.read(len(expected)+1)==expected


def _install(stage, path, script, retry):
    """Validate every installed entry before moving any still-missing entries."""
    missing = []
    for name in ("picks", "autopick.star", "live_picker.json", script):
        dest = path / name
        if not dest.exists() and not dest.is_symlink():
            missing.append(name)
        elif not retry or not _matches(dest, stage / name):
            raise FileExistsError(f"Refusing to replace {path.name}/{name}.")
    for name in missing:
        dest = path / name
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Refusing to replace {path.name}/{name}.")
        (stage / name).rename(dest)


def _worker(job, node):
    # Only the new job number and a constant node label enter this script.
    # Don't regenerate or replace coordinates when a user edits them in RELION.
    return f"""#!/bin/sh
set -eu
test "$1" = --o && test "$2" = {job}/ || exit 1
cd {job}
trap 'touch RELION_JOB_EXIT_FAILURE' EXIT
test -s autopick.star && test -d picks || exit 1
cat > RELION_OUTPUT_NODES.star <<'END'
data_output_nodes

loop_
_rlnPipeLineNodeName #1
_rlnPipeLineNodeTypeLabel #2
{job}/autopick.star {node}
END
echo 'Live Picker coordinates are ready. See live_picker.json for run settings.'
touch RELION_JOB_EXIT_SUCCESS
trap - EXIT
"""


def _result(info):
    job = info["job"]
    output = job + "/autopick.star"
    # A coordinate list alone doesn't tell ManualPick how to scale its circles.
    command = ["relion_manualpick", "--i", output, "--odir", job+"/", "--pickname", "autopick",
               "--angpix", "%.10g" % info["pixel_size_A"], "--particle_diameter", "%.10g" % info["diameter_A"],
               "--selection", job+"/micrographs_selected.star", "--allow_save"]
    return dict(job=job, coordinates=output, source=info["source"], manualpick=command)


def publish(folder, project, manifest):
    """Stage all files before allocating a job. Let RELION lock and update its own pipeline."""
    folder = Path(folder).resolve(strict=True)
    project = Path(project).resolve(strict=True)
    source = _source(project, manifest)
    binary, version = _tools(project)
    node = NODE[version]
    receipt = folder / "relion-job.json"
    with (folder / "picks.jsonl").open("r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = json.loads((folder / "picks.commit.json").read_text())
        tables = _pipeline(project)
        prior = None
        scheduled = False
        if receipt.exists():
            # No duplicate registrations after a timeout, restart or lost response.
            prior = json.loads(receipt.read_text())
            job = prior["job"]
            token = prior["publication"]
            if (not re.fullmatch(r"External/job[0-9]+", job)
                    or not re.fullmatch(r"livepicker_[0-9a-f]{16}", token)
                    or prior["checkpoint"] != checkpoint["sha256"] or prior["source"] != source):
                raise ValueError("Check the previous RELION publication for this run.")
            path = project / job
            if path.is_symlink():
                raise ValueError("Unexpected RELION job directory.")
            if (path / "RELION_JOB_EXIT_SUCCESS").is_file() and (path / "autopick.star").is_file():
                _check(tables, job, source, "Succeeded", node)
                if json.loads((path / "live_picker.json").read_text()) == prior:
                    return _result(prior)
            # A lost response to --addJob may have left a scheduled, unstarted
            # job. Reuse it only after matching our unique command below.
            if path.exists() or _next_job(tables)!=job or any(
                    row.get("rlnPipeLineProcessName")==job+"/" for row in tables.get("pipeline_processes",())):
                _check(tables, job, source, "Scheduled")
                scheduled = True
        else:
            token = "livepicker_" + secrets.token_hex(8)
            job = _next_job(tables)
            path = project / job
            if path.exists() or path.is_symlink() or any(
                    row.get("rlnPipeLineProcessName") == job+"/" for row in tables.get("pipeline_processes", ())):
                raise ValueError(f"{job} already exists. Check the RELION pipeline counter.")

        with TemporaryDirectory(prefix=".live-picker-", dir=project) as tmp:
            stage = Path(tmp)
            stage_job(folder, manifest, stage, job)
            script = token + ".sh"
            command = "/bin/sh " + job + "/" + script
            (stage / script).write_text(_worker(job, node))
            cfg = folder / "config.json"
            config = json.loads(cfg.read_text()) if cfg.is_file() else {}
            info = dict(job=job, source=source, source_sha256=manifest["star_sha256"],
                        run=folder.name, checkpoint=checkpoint["sha256"], images=checkpoint["done"],
                        picks=checkpoint["picks"], model_sha256=config.get("weights"),
                        diameter_A=manifest.get("diameter_A"), cutoff=config.get("threshold"),
                        pixel_size_A=manifest["images"][0]["native_psize_A"], publication=token)
            info["mode"] = "filament" if config.get("encoder") == "filament" else "particle"
            if info["mode"] == "filament":
                info.update(segment_spacing_A=config["filament"]["spacing"], coordinates_type="helical_segments",
                            extract_helical_tubes=False, polarity="unknown")
            detail = json.dumps(info, indent=2, allow_nan=False) + "\n"
            (stage / "live_picker.json").write_text(detail)
            if _source(project, manifest) != source or (prior and info != prior):
                raise ValueError("The source or run settings changed before RELION publication.")
            if not scheduled:
                if _next_job(_pipeline(project)) != job or path.exists() or path.is_symlink():
                    raise ValueError("Another job started while preparing the export. Retry creating the RELION job.")
                # Record the intent before asking the pipeliner to change the project.
                if not prior:
                    with TemporaryDirectory(dir=folder) as private:
                        intent = Path(private) / "intent"
                        intent.write_text(detail)
                        intent.rename(receipt)
                options = f"fn_exe == {command};in_mic == {source};do_queue == No;nr_threads == 1;"
                _run(binary, project, "--addJob", "External", "--addJobOptions", options)
            # Never start another user's job if the pipeline changed during scheduling.
            _check(_pipeline(project), job, source, "Scheduled")
            if (path.resolve(strict=True) != path or path.stat().st_uid != os.getuid()
                    or (path / "job.star").is_symlink() or (path / "job.star").stat().st_uid != os.getuid()):
                raise ValueError("Unexpected RELION job directory.")
            _check_options(path, command, source)
            try:
                _install(stage, path, script, scheduled)
                if _source(project, manifest) != source:
                    raise ValueError("The input STAR path changed before RELION publication.")
                _check(_pipeline(project), job, source, "Scheduled")
                _check_options(path, command, source)
                _run(binary, project, "--RunJobs", job+"/", "--schedule", token, "--sec_wait_after", "0")
                _check(_pipeline(project), job, source, "Succeeded", node)
                if not (path / "RELION_JOB_EXIT_SUCCESS").is_file() or not (path / "autopick.star").is_file():
                    raise RuntimeError("Missing coordinate list or completion marker.")
            except Exception as exc:
                raise RuntimeError(f"Check {job} in RELION. {exc}") from exc
            return _result(info)
