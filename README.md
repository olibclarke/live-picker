# Live Picker

Pick single particles and trace curved filaments in cryo-EM micrographs. Mark a few examples in the browser, correct the suggestions and check the results on held-out images. Run the trained model on the full dataset from the same interface.

Live Picker fine-tunes YOLO11n on the workstation. It supports single-species picking, [joint detection of 2–8 species](GUIDE.md#multispecies-yolo) and [filament tracing](GUIDE.md#filaments).

[![RyR1 particles outlined in cyan on a denoised micrograph, with the selected particle in gold and similar views in the gallery](docs/screenshots/ryr1.webp)](docs/screenshots/ryr1.webp)

**RyR1 on a held-out micrograph.** The model trained on 38 labelled centres. Select a particle and choose **Find similar** to rank suggestions by rotational cross-correlation.

## Start the picker

**Joining a lab server?** Sign in with CryoSPARC. If your lab also offers RELION, switch under **New sample → Data source**. Users without CryoSPARC can use a [RELION-only account](SERVER.md#relion-access) when enabled. Each account has separate samples, models and runs. See [server setup](SERVER.md) for installation.

**Personal installation** requires Linux or macOS, Python 3.11 or 3.12 with `venv`, and internet access for the first setup. From the repository root, choose one command.

| Data source | Command |
| --- | --- |
| [CryoSPARC 5.1](GUIDE.md#cryosparc-compatibility) | `python3 source/portable_picker.py --setup` |
| [RELION 4 or 5](GUIDE.md#relion) | `python3 source/portable_picker.py --setup --relion /path/to/project` |

For a single-file installation, [download live_picker.py](https://github.com/olibclarke/live-picker/releases/latest/download/live_picker.py) and substitute `live_picker.py` for `source/portable_picker.py`. Add `--device cuda` for an NVIDIA GPU. The default is CPU. Setup installs dependencies in a private environment and verifies the pretrained weights.

Keep the terminal open and visit [the local picker](http://127.0.0.1:8769/). Repeat the same command to reopen it. Keep personal mode private. For remote use, see [SSH access](GUIDE.md#remote-host-over-ssh).

## First run

1. Choose **New sample**, select a project and source job, then enter the diameter or filament width in Å.
2. Preview the micrographs. Reserve some for testing. Label centres or trace a filament, then check suggestions on the test images.
3. Run the full job. To split it across cards, open [GPU selection](GUIDE.md#multiple-gpus). Review picks in **Inspect Particle Picks** in CryoSPARC or **ManualPick** in RELION before extraction.

[User guide](GUIDE.md) · [Local files](GUIDE.md#local-micrographs) · [Security](SECURITY.md) · [Build and test](CONTRIBUTING.md)

## Mixed samples and filaments

| Hemoglobin dimers and tetramer candidates | Curved filaments |
| --- | --- |
| [![Hemoglobin dimer and tetramer candidates with separate score cutoffs and a minimum score gap](docs/screenshots/hemoglobin.webp)](docs/screenshots/hemoglobin.webp) | [![Curved cyan traces on a held-out micrograph with proposed joins marked by gold dashes](docs/screenshots/filaments.webp)](docs/screenshots/filaments.webp) |
| Set a cutoff for each species. Increase **Min. gap** to hide picks where the two best scores are close. | Turn on **Join fragments** to connect compatible traces. Inspect the gold dashed joins before exporting. |

## Citation and license

When reporting results, cite [Live Picker](CITATION.cff) with the version or commit you used. See [prior work and software citations](THIRD_PARTY.md#prior-work-and-software-citations) for YOLO11, earlier cryo-EM pickers and the processing packages.

Live Picker is distributed under [AGPL-3.0-only](LICENSE). **Download source** in the picker provides the code for the running version. [Third-party terms](THIRD_PARTY.md) apply to dependencies and pretrained weights.
