# Contributing to Live Picker

Live Picker is released under [AGPL-3.0-only](LICENSE). By submitting a contribution you agree to make it available under these terms. Only submit code you have the right to contribute.

## Develop and test

Use Python 3.11 or 3.12 on Linux or macOS in a dedicated virtual environment. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt 'PyNaCl>=1.6,<2'
PYTHONPATH=source OMP_NUM_THREADS=2 python -m unittest discover -s tests
python source/portable_picker.py --offline --check-imports
python source/build_release.py
```

The tests use generated data and simulated CryoSPARC controllers. No CryoSPARC account or GPU is needed. Tests that require optional libraries or checkpoints may skip. The standard library alone is sufficient for the build step.

On Apple silicon with both checkpoints installed, run `python source/portable_picker.py --offline --check` to verify automatic Metal selection. Repeat with `--device cpu` to check the override.

On macOS 14 or later, install `python -m pip install 'coremltools==9.0' 'numpy<2.4'` in the test environment. Run `LIVE_PICKER_TEST_ANE=1 PYTHONPATH=source:tests python -m unittest test_neural_engine` to exercise Core ML preparation, cache reuse and pause/resume on a temporary RELION project.

To check browser behavior during delayed and failed saves, install the optional Python package `playwright` and run `LIVE_PICKER_TEST_BROWSER=chrome PYTHONPATH=source:tests python -m unittest test_teach_browser` with Chrome installed.

Edit the files under `source/`. The portable launcher uses the same code and HTML as the checkout. When adding a required file, include it in the manifest in `source/build_release.py`. The builder embeds the exact source, tests, notices and build instructions in the single-file launcher. The browser offers this source to users. Keep the offer available in deployments and include all changes needed to build and run your version.

## Managed installations

In the environment above, install `ultralytics==8.3.228` and, for CryoSPARC 5.1, `cryosparc-tools~=5.1.0`. Choose compatible PyTorch and torchvision builds for your GPU. Lab HTTP also requires `PyNaCl>=1.6,<2`. Run `python source/portable_picker.py --prepare-yolo` to verify both models and `python source/portable_picker.py --check` to test both models on a small image. Use `--device cuda` to verify a GPU, or `--check-imports` for dependencies alone. Add `--offline` to the check if you only use RELION.

For a workstation without GitHub access, copy the verified `yolo11n.pt` and `yolo11n-seg-backbone.npz` from a prepared installation’s `~/.local/share/live-picker/weights/` to the same location. Repeat `--prepare-yolo` to verify them. Keep weights out of source control.

## Release checklist

1. Run the tests from a clean checkout. Verify the client and server versions for any compatibility claims. Keep project identifiers, credentials, user names, research data, caches and model files out of the repository.
2. Build with `python3 source/build_release.py`. The output in `dist/` contains the launcher, connected ZIP, source ZIP and checksums. To verify, run `cd dist` and `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.
3. From a temporary directory, try the launcher, download the source, and check that the source rebuilds the application. Verify the license, notices and checkpoint digests against the selected upstream versions.
4. For GitHub builds, run **Actions → Test and build → Run workflow** or push a version tag starting with `v`. After both Python versions pass, download the artifact for that commit. Confirm the rights to release contributions and attach the four files inside to the matching release. The workflow has read-only repository permissions and leaves publication to a maintainer.

For reports, include your OS, Python and dependency versions, the smallest synthetic reproducer and what you expected. See [security guidance](SECURITY.md) for confidential reports.
