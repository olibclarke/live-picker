# Live Picker

Pick single particles and trace curved filaments in cryo-EM micrographs. Mark a few examples in the browser, correct the suggestions and check the results on held-out images. Run the trained model on the full dataset from the same interface.

Live Picker fine-tunes YOLO11n on the workstation. It supports single-species picking, [joint detection of 2–8 species](GUIDE.md#multispecies-yolo) and [filament tracing](GUIDE.md#filaments).

**Start with one RyR1 particle.** Pause updates and mark a particle. Switch to **Inspect** and drag the green circle onto the particle centre. Resume updates, choose **Find similar**, then Shift-click matching suggestions and accept them together.

<!-- recording -->
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/ryr1.webp">
  <img src="docs/demos/ryr1-picking.webp" alt="A green pick moves onto the centre of a RyR1 particle. Accepting three similar particles updates the cyan suggestions. Lowering the cutoff reveals more picks on a held-out image.">
</picture>

After **Accept 3**, the training image goes from **10 to 19 suggestions** at a fixed cutoff of **0.83**. On the held-out image, lowering **Cutoff** from **0.83 to 0.46** reveals **16 more suggestions** without retraining. Recorded on real denoised micrographs with training waits shortened.
<!-- /recording -->

[View a held-out RyR1 micrograph after 38 labelled centres](docs/screenshots/ryr1.webp).

## Start the picker

**Joining a lab server?** Sign in with CryoSPARC. If your lab also offers RELION, switch under **New sample → Data source**. Users without CryoSPARC can use a [RELION-only account](SERVER.md#relion-access) when enabled. Each account has separate samples, models and runs. See [server setup](SERVER.md) for installation.

**Personal installation** requires Linux or an Apple silicon Mac with native arm64 Python. Use Python 3.11 or 3.12 with `venv`, and internet access for the first setup. From the repository root, choose one command.

| Data source | Command |
| --- | --- |
| [CryoSPARC 5.1](GUIDE.md#cryosparc-compatibility) | `python3 source/portable_picker.py --setup` |
| [RELION 4 or 5](GUIDE.md#relion) | `python3 source/portable_picker.py --setup --relion /path/to/project` |

For a single-file installation, [download live_picker.py](https://github.com/olibclarke/live-picker/releases/latest/download/live_picker.py) and substitute `live_picker.py` for `source/portable_picker.py`. Setup installs dependencies in a private environment and verifies the pretrained weights.

On [Apple silicon](GUIDE.md#apple-silicon), local files and personal RELION projects use the Mac GPU (Metal) automatically when available. Other launches default to CPU. Add `--device cuda` for an NVIDIA GPU or `--device cpu` to force CPU.

**Neural Engine (experimental)** is available for single-species particle runs in personal RELION projects on Apple silicon with macOS 14 or later. Under **Run YOLO**, **Use Neural Engine when ready** is checked by default. Core ML prepares the model in the background. Starting before it’s ready uses Metal for the whole run. Scores and centres can differ slightly, so uncheck the option to use the same backend as the preview.

Keep the terminal open and visit [the local picker](http://127.0.0.1:8769/). Repeat the same command to reopen it. Keep personal mode private. For remote use, see [SSH access](GUIDE.md#remote-host-over-ssh).

## First run

1. Choose **New sample**, select a project and source job, then enter the diameter or filament width in Å.
2. Preview the micrographs. Reserve some for testing. Label centres or trace a filament, then check suggestions on the test images.
3. Run the full job. To split it across cards, open [GPU selection](GUIDE.md#multiple-gpus). Review predictions in **Inspect Particle Picks** in CryoSPARC or **ManualPick** in RELION before extraction. CryoSPARC also saves [training picks separately](GUIDE.md#reuse-training-picks-in-cryosparc).

[User guide](GUIDE.md) · [Local files](GUIDE.md#local-micrographs) · [Security](SECURITY.md) · [Build and test](CONTRIBUTING.md)

## Mixed samples and filaments

**Separate hemoglobin dimers and tetramers.** Switch between **Dimer** (cyan) and **Tetramer candidate** (pink) to compare scores for the same particle. Enable **Exclusive species** and raise **Min. gap** to hide ambiguous picks. Use **Solo** to view each species separately.

<!-- recording -->
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/hemoglobin.webp">
  <img src="docs/demos/hemoglobin.webp" alt="Switching between dimer and tetramer predictions on a held-out hemoglobin micrograph, then raising the minimum score gap to remove ambiguous picks.">
</picture>

The highlighted particle scores **0.599** for dimer and **0.476** for tetramer. Its gap of **0.123** keeps it visible at **0.11** and hides it at **0.13**. Both species’ score cutoffs stay at **0.40**.
<!-- /recording -->

**Trace a curved filament.** Click both ends, drag the diamond onto the curve and press Enter to save. Turn on **Segments** to check where extraction centres will fall.

<!-- recording -->
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/filaments.webp">
  <img src="docs/demos/trace-filament.webp" alt="A curved filament traced on a raw micrograph with segment centres spaced along the backbone">
</picture>
<!-- /recording -->

| Hemoglobin dimers and tetramer candidates | Curved filaments |
| --- | --- |
| [![Hemoglobin dimer and tetramer candidates with separate score cutoffs and a minimum score gap](docs/screenshots/hemoglobin.webp)](docs/screenshots/hemoglobin.webp) | [![Curved cyan traces on a held-out micrograph with proposed joins marked by gold dashes](docs/screenshots/filaments.webp)](docs/screenshots/filaments.webp) |
| Set a cutoff for each species. Increase **Min. gap** to hide picks where the two best scores are close. | Turn on **Join fragments** to connect compatible traces. Inspect the gold dashed joins before exporting. |

## Citation and license

When reporting results, cite [Live Picker](CITATION.cff) with the version or commit you used. See [prior work and software citations](THIRD_PARTY.md#prior-work-and-software-citations) for YOLO11, earlier cryo-EM pickers and the processing packages.

Live Picker is distributed under [AGPL-3.0-only](LICENSE). **Download source** in the picker provides the code for the running version. [Third-party terms](THIRD_PARTY.md) apply to dependencies and pretrained weights.
