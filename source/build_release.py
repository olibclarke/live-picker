# SPDX-License-Identifier: AGPL-3.0-only
"""Build Live Picker using the Python standard library. Run from any directory."""
import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = """
app batch_runner fast_crops cryosparc_masks cs_bridge encoders engine hard_negative isolation
neural_engine metal_worker metal_export
relion_star relion_bridge relion_export relion_job relion_accounts
model model_library model_http picker_login real_metrics real_picker sample_app sample_gallery sample_hub
sample_model target_similarity teach_app teach_display teach_local teach_session
teach_templates teach_unet teach_field teach_pu teach_production template_production
filament_cnn filament_yolo filament_join filament_fit teach_yolo yolo_production
species_joint teach_joint teach_species
teach_discrimination teach_junk_score teach_target_features teach_ranking rank_calibration
teach_import teach_pick_review teach_similarity pretrain_source teach_pretrain pretrain_setup filament_geometry filament_metadata filament_metrics
filament_model filament_session filament_production filament_native
server_auth server_ui server_mode server_workers server_proxy gpu_scheduler production_devices lab_http lab_login
""".split()
PAGES = ["sample_hub.html", "review.html", "teach_review.html", "filament_review.html", "server_login.html"]
LOGIN_ART = ["login_ryr1.webp", "login_stomatin.webp", "login_vault.webp"]
TESTS = """
neural_engine metal_worker metal_export metal_ui
cs_projects relion_bridge relion_export relion_hub relion_job relion_accounts shared_relion
batch_runner async_batch fast_crops picker_speed cs_bridge cryosparc_masks portable_login teach_display teach_accept teach_local teach_yolo teach_similarity pretrain_source teach_pretrain pretrain_setup
teach_browser yolo_session filament_yolo filament_join filament_geometry filament_metadata filament_metrics
connected_picker species_joint teach_joint teach_species joint_production
teach_discrimination teach_junk_score teach_ranking rank_calibration
filament_model filament_production filament_native filament_reuse model_library model_transfer model_http release
server_auth server_ui server_mode gpu_scheduler production_devices lab_http lab_login
""".split()
# Explicit inputs only. Never walk the checkout, sample directory or user configuration.
RUNTIME = [name+".py" for name in MODULES] + PAGES + LOGIN_ART + ["tweetnacl.js"]
SUPPORT = ["build_release.py", "source_access.py", "portable_picker.py"]
METADATA = ["LICENSE", "CITATION.cff", "README.md", "AGENTS.md", "GUIDE.md", "SERVER.md", "THIRD_PARTY.md", "CONTRIBUTING.md", "SECURITY.md",
            "docs/screenshots/ryr1.webp", "docs/screenshots/hemoglobin.webp", "docs/screenshots/filaments.webp",
            "requirements.txt", "requirements-encoders.txt", ".gitignore", ".github/workflows/test.yml"]
FILES = METADATA + ["source/"+name for name in RUNTIME+SUPPORT] + ["tests/test_"+t+".py" for t in TESTS]
PREFIX = "live-picker/"
BUNDLE = "live-picker-connected"


def packaged_readme(data):
    """Keep static examples offline without embedding recordings in every launcher."""
    return re.sub(rb"<!-- recording -->.*?<!-- /recording -->\n\n", b"", data, flags=re.S)


def source_files(root=ROOT):
    files = {}
    for name in FILES:
        path = root/name
        if not path.is_file() or path.resolve() != root.resolve()/name:
            raise ValueError(f"Expected a regular source file at {name}")
        files[name] = path.read_bytes()
    files["README.md"] = packaged_readme(files["README.md"])
    return files


def archive(files):
    stream = BytesIO()
    with ZipFile(stream, "w") as out:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980,1,1,0,0,0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(("/live_picker.py",".command")) else 0o100644)<<16
            out.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def source_archive(files):
    if set(files) != set(FILES) or len(files) != len(FILES):
        raise ValueError("Source files do not match the release manifest")
    return archive({PREFIX+name: data for name,data in files.items()})


def launcher(files):
    code = files["source/portable_picker.py"]
    data = source_archive(files)
    assignment = f"PAYLOAD = ({sha256(data).hexdigest()!r}, {b64encode(data)!r})".encode()
    if code.count(b"PAYLOAD = None") != 1:
        raise ValueError("Expected one PAYLOAD placeholder in portable_picker.py")
    return code.replace(b"PAYLOAD = None", assignment)


def checksums(files):
    return "".join(f"{sha256(data).hexdigest()}  {name}\n" for name,data in sorted(files.items())).encode()


def distribution(files):
    items = dict(files, **{"live_picker.py": launcher(files)})
    items["SHA256SUMS"] = checksums(items)
    return archive({BUNDLE+"/"+name:data for name,data in items.items()})


def build(output):
    files = source_files()
    artifacts = {"live_picker.py": launcher(files), BUNDLE+".zip": distribution(files),
                 "live-picker-source.zip": source_archive(files)}
    artifacts["SHA256SUMS"] = checksums(artifacts)
    output.mkdir(exist_ok=True, parents=True)
    for name, data in artifacts.items():
        path = output/name
        with NamedTemporaryFile(dir=output, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"dist")
    build(parser.parse_args().output)
