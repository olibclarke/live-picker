# Live Picker guide

[Quick start](README.md) · [Shared server](SERVER.md) · [Train](#train-and-check-the-model) · [Multispecies](#multispecies-yolo) · [Filaments](#filaments) · [Export](#run-the-full-job-or-another-source) · [RELION](#relion)

## Start here

On a [shared server](SERVER.md), sign in with your CryoSPARC email and password. When both sources are enabled, choose **New sample → Data source** to switch between CryoSPARC and RELION without signing out. Each sample retains its source.

Without a CryoSPARC account, choose **RELION only → Create account** if your lab allows registration. Use a unique username and password. This account has its own samples, models and runs and can only open shared RELION projects. Sign out to change accounts.

For personal use, run one of the [setup commands](README.md#start-the-picker) from a terminal. The examples below use the single-file release. In a source checkout substitute `source/portable_picker.py` for `live_picker.py`.

- **CryoSPARC** — Run `python3 live_picker.py --setup`. Supply the server URL or a job link and sign in at the terminal. The client reuses valid tokens. Use `--login` to change accounts or bypass a legacy `~/instance_info.json` file. Protect any such file with `chmod 600`.
- **RELION** — Run `python3 live_picker.py --setup --relion /path/to/project` from your RELION shell. No CryoSPARC login is needed. To offer both sources add `--relion-root /path/to/projects` to the CryoSPARC command.
- **Local files** — See [local micrographs](#local-micrographs) for training from a folder.

Setup needs internet access and several GB for dependencies and verified YOLO weights. Use the same command to reopen the picker. Add `--device cuda` for NVIDIA, `--port 8770` to change ports or `--no-open` to skip browser launch. Keep the terminal running and pause batches before stopping it.

### CryoSPARC compatibility

| Server | Support |
| --- | --- |
| 5.1.x | Recommended. Tested with 5.1.3. Required for shared mode and automatic junk masks |
| 5.0.x | Personal mode only. Add `--cs-version 5.0`. Login tested with a simulated server. Job submission, Inspect and filament export remain unverified |
| Other 5.x | Untested. Requires a client matching the server major and minor version |
| 4.x and earlier | Unsupported |

Use `--test-connection` to verify access without creating a job. Filaments and Inspect Particle Picks require microscope and CTF metadata.

## Load a training sample

1. Choose **New sample** and select **Single particles** or **Filaments**. Enter the diameter or filament width in Å. Filament spacing defaults to half the width.
2. For CryoSPARC, paste a job link or select a project and enter a job ID. Any completed exposure output with `micrograph_blob` can supply aligned images. Try Patch CTF, Micrograph Denoiser or Curate Exposures. Use **Check source** to see counts and sampling. If there are multiple outputs, choose **Micrograph output** or enter e.g. `J12:exposures_accepted`. For [RELION](#relion), select a micrograph STAR.
3. Start with eight images and reserve some for testing. Choose **Preview images**. Pin good examples, uncheck unwanted images or choose **Shuffle unpinned** to draw replacements from the source. Failed previews are unchecked. Retry or replace them if needed. Only field 1 trains a filament model.
4. Choose **Load sample**. **Allow more than 32 images** raises the interactive limit to 256. If the working pixel size is too coarse, reduce the sample size. These choices leave the full production input unchanged.

The picker uses denoised images when available. Under **Advanced** you can change this or provide a separate job. For single particles, available CryoSPARC junk mask interiors supply weak training negatives. Override or disable them here. To exclude masked picks at extraction use CryoSPARC **Extract From Micrographs**.

### Start with picks from another job

**Review first.** Enter **Advanced → Reference picks** or use **Import picks…** in an existing sample. Choose **Stored positions** for already recentered particles. Apply alignment shifts only if still needed. In **Preview picks**, click the enlarged crop to recenter, press **A** to include or **S** to skip. Only loaded training fields contribute. Undo reverses the import as one edit.

**Pretrain on many images.** For a single species, choose a curated particle output and enable **Pretrain YOLO from reference picks**. Set aside the interactive sample for later corrections and testing. **Check pretraining set** reports matches and exclusions. **Pretrain & open** checks the reserved images first, then trains on the other matching micrographs and saves a model. It reports unusable training images and their excluded picks. The interactive limit applies only to the reserved sample. Check the initial predictions, then add or accept a centre to fine-tune.

## Train and check the model

Open **Train & preview**, select the model input and mark clear centres. Reject false positives with a click or brush stroke. Check a test image after each round. Contrast and low-pass controls affect only the display. Use **Source index**, a micrograph UID or a filename to return to an image. Source indices start at zero and match Inspect only for the same input order.

| Action | Control |
| --- | --- |
| Measure a particle on any training or test image | Choose **Measure** and drag edge to edge. **Apply diameter** updates the sample or active species. Esc discards the preview. Test images remain unlabeled |
| Collect edits before fitting | **Pause updates** then **Resume updates**, or hold Shift while adding or rejecting on the micrograph |
| Find similar views | Select a pick and press **M**. Rotational cross-correlation sorts suggestions on the current image. A training example can stay pinned across images |
| Move the highlighted tile | Arrow keys. At a row edge, Shift + Left or Right changes page |
| Change pages | Page Up / Page Down or **‹ ›**. Use **« »** for first / last |
| Select individual suggestions | Shift-click or Space. Selections persist across pages of this micrograph |
| Apply a group edit | **A** accepts, **X** rejects, Esc clears the selection. Undo reverses the group |

Particle labels appear immediately. You can keep marking or change images while **Saving** is visible. Wait for saving to finish before closing the tab. If a save is interrupted, check the latest labels before continuing.

The gallery dims old suggestions during a fit. Longer fits can show **Provisional picks** for the current image. You can review them while training continues. Saving a model, exporting and starting a full run require the final fit.

**YOLO only** is the fastest order. The optional **Combined score** can demote junk and views similar to rejected picks. Check that rare target views survive. The preview cutoff still uses YOLO confidence.

### Multispecies YOLO

1. Choose **Species**. Name 2–8 species, enter their diameters and choose **Enable joint YOLO**. Existing labels go to the first species. The joint model starts from standard YOLO weights.
2. Select a species before adding centres, importing picks or rejecting suggestions. Label at least one centre per target. Rejections apply only to the selected species. Use **Move to species** to correct a label.
3. Use the coloured overlays or **Solo** and adjust each species’ preview cutoff. **Exclusive species** keeps the highest score at a location. **Min. gap** excludes uncertain winners. At zero, ties drop out. Scores of 0.72 and 0.69 both drop out at a minimum gap of 0.05.
4. Choose **Run YOLO** once per species to get separate CryoSPARC outputs from the same model. Labels and settings persist. Saved-model transfer and combined ranking are available for single-species particle models.

The gap is the selected score minus the strongest rival. Competitors include hidden species and scores below their cutoffs. The picker considers the same detector location and nearby peaks within 0.4 times the smaller diameter. If the winner fails its cutoff, the runner-up stays excluded in exclusive mode.

### Adjust exclusivity in CryoSPARC

With two or more labelled species, choose **Run YOLO → CryoSPARC Local Power → Species score gap**. NCC keeps the species confidence. Export includes all candidates meeting the YOLO cutoff, even ties and losing candidates, so you can adjust exclusivity in **Inspect Particle Picks**.

Leave the upper Local Power limit at maximum. Set the lower limit independently of NCC.

| Minimum power | Picks kept |
| --- | --- |
| Full range | All candidates within Inspect’s limits |
| 100 | Outright winners |
| 105 | Lead of at least 0.05 |
| 110 | Lead of at least 0.10 |

Power is approximately `100 + 100 × gap`. Below 100 a rival scored higher. A tie is 100. Positive boundary values are adjusted slightly for Inspect’s strict limits. The batch download stores unscaled `score_gaps`. The default density export uses the run dialog’s exclusivity settings and requires a new run to generate gaps.

### Filaments

Open **Trace & train** on field 1. Choose **Trace**, click both ends, drag the diamond to follow the bend and select **Finish**. Accept at least one path and choose **Fit YOLO**. Review other fields. Correct or reject traces on field 1 and refit.

**Join fragments** fits a curve to fragment interiors and checks image signal, predicted response and orientation through each gap. Gold dashes show inferred bridges. Press **H** to inspect the underlying image. Check crossings carefully. Under **Adjust joins**, increase stiffness or reduce the maximum gap for more conservative joins.

Rejected paths block joins on matching images, including test images. Choose **Ignore review rejections when joining** to evaluate predictions without those exclusions in the preview and batch run. **Download reviewed** still includes your manual corrections.

The score cutoff applies before joining. A chain takes its lowest fragment score. **Minimum length** in Å applies after joining and includes one nominal step. Runs freeze both settings. Lower the minimum before export if you plan to filter short traces in Inspect.

Reopening a review never retrains YOLO. If the saved fit cannot be verified, the picker keeps your labels. Restore the original sample from backup or select your starting model again and choose **Fit YOLO**.

## Reuse a model on another sample

After fitting a single-species particle or filament model, choose **Models… → Save model**. Open a compatible sample and choose **Use as starting weights**. Check the input type and diameter. A particle model can predict without new positive labels. A filament run requires accepting a trace and fitting on field 1. Save the new fit under a different name to keep both.

### Share a saved model

Choose **Models… → Export model**. On the other workstation use **Import model…** and select the `.safetensors` file. The transfer includes the name, model type, input, diameter or width and weights. It omits images, labels and credentials. Rename sensitive model names first. Import only trusted files. The 16 MiB limit applies per file.

## Run the full job or another source

1. Choose **Run YOLO** or **Run filaments**. Keep the source or choose another job in the same project with matching input type, binning and pixel size. Filaments also require matching dimensions.
2. Use **Check run source**. Try a small **Image limit** first. Leave it blank to process the full job from the first image. Each run saves its model, settings and training labels at launch.
3. The particle export cutoff starts at **0.10**, independent of the preview. To export adjusted NCC scores, preview **Combined score** and enable **Use combined scores (slower)** in the run dialog.
4. Confirm the CryoSPARC workspace for a monitored External job or save privately and publish later. Monitor under **Production runs**. **Pause** preserves progress. **Resume** uses the original model and creates a new External job for a monitored run.
5. Choose **Inspect picks** or **Inspect segments** to review predictions from the `particles` output. To extract all predictions, connect `particles` directly to **Extract From Micrographs**.

Production skips constant images, images whose entire intensity range is within float32 rounding error, and images containing NaN or infinity. The run card and CryoSPARC job log show counts and zero-based source indices. Each skipped image keeps its UID, empty coordinates and a `skip_reason` in the JSONL file. Missing, truncated or complex files, ambiguous denoised mappings and inconsistent geometry stop the run.

For RELION, keep the source files in place and unchanged until export finishes. Resume and export check file identity, size and timestamps to prevent mixing picks from different versions of a micrograph. Start a fresh production run if those checks fail or if the RELION checkpoint predates v0.4.10.

### Reuse training picks in CryoSPARC

Connect the External job’s **training_picks** output to another job, or enter `J123:training_picks` as a particle source in Live Picker. For extraction, pair it with the **original training micrographs**, even if production used a different job or image limit.

This output contains the positive centres used in the fit, including accepted imports and corrections. Joint runs include only the selected species. Filament runs include ordered segment centres from accepted training traces. Prediction cutoffs and length filters don’t apply. Rejections, unreviewed suggestions and labels from earlier models stay out. If you apply saved weights without new labels, the job omits this output.

### Multiple GPUs

Full runs use one GPU by default. Open **GPU selection** in the run dialog and check the devices to use. Each GPU gets the same frozen YOLO model. They share the micrographs and write one result in source order. Interactive updates still use one device. Parallel inference helps most when image reading and CPU processing can keep up.

CryoSPARC samples use the local worker's enabled GPUs. RELION uses the GPUs visible to the picker. Check for competing jobs first. The picker does not reserve devices in the CryoSPARC scheduler. See [GPU setup](SERVER.md#gpu-selection).

**Resume** checks saved hardware identities even if GPU numbers changed. Choose replacement cards if the originals are unavailable or the run predates this check. A CPU picker can continue a GPU run after confirmation. Existing picks stay in place. Changing hardware may slightly change remaining scores.

Small particles require larger YOLO input grids. The picker estimates memory use and can reduce batch size and parallel image reading automatically. If memory is still tight, free resources, label fewer micrographs at once or choose a larger GPU. Keep the particle diameter accurate.

### Interpret the outputs

Inspect can round slider limits or reset both axes when you move one. The picker checks the initial particle limits and warns if it cannot verify them. Check the selected count before finishing.

| Axis | Meaning | Filter |
| --- | --- | --- |
| Particle NCC | YOLO confidence or optional adjusted score, 0–1 | Raise minimum to keep stronger picks |
| Particle Local Power | By default, score-weighted neighbour density within four diameters. 50 means one effective neighbour. Fixed after export | Lower maximum to remove crowded regions, or use [score gap](#adjust-exclusivity-in-cryosparc) |
| Filament NCC and Local Power | Default to whole-trace confidence and length in Å | Raise minimum confidence or length to remove weak or short traces |

For density, each neighbour contributes `NCC × 2^(-(distance / diameter)^2)`. The sum N maps to `100 N / (1 + N)`. Combined ranking can lower NCC below the original YOLO cutoff.

For filaments, either axis can also store **curvature** (total absolute turning) or **wiggle** (turning beyond the net bend), in degrees per 100 nm. Lower the maximum for straighter or more consistently curved paths. A genuine S-curve can have high wiggle. Each segment gets native filament metadata, a shared trace ID and the same two scores as the rest of its trace.

## RELION

For native jobs use a writable RELION 4 or 5 project containing `default_pipeline.star` with `relion_pipeliner` on PATH. Select a micrograph STAR such as `CtfFind/job017/micrographs_ctf.star`. Keep aligned MRC files and symlink targets inside the project. Use distinct image paths for extraction and unstack indexed MRCS images first.

1. After training, choose **Run & create RELION job**. The picker registers an External job in the original project. Refresh the pipeline to see `External/jobNNN/autopick.star`.
2. Use the run card’s **ManualPick command** from the project directory to review picks. For **Extract**, pair that coordinate list with the original micrograph STAR for optics and CTF. Raise the minimum FOM for stronger picks.
3. For filaments, enable helical extraction and set the outer diameter. Leave start/end coordinates and tube cutting **off**. The list already contains individual segments with tube IDs, track lengths, angular priors and unknown polarity. Edit the trace in Live Picker to change its shape.

For private runs or shared servers, download the STAR files and unpack at the project root. Use `LivePicker_…/coordinates.star` and keep its `picks` folder. Shared servers offer download only.

Keep image aliases pointing to the same files through publication. If registration is interrupted, retry from the completed run. The picker can finish a matching scheduled job and will stop if the staged coordinates were edited.

## Remote host over SSH

On a shared host use a private Unix socket for personal mode. Run on the workstation and copy the printed socket path.

```sh
umask 077
run=$(mktemp -d) && printf '%s\n' "$run/picker.sock"
python3 live_picker.py --setup --socket "$run/picker.sock" --port 8769
```

On your computer substitute the actual socket path and host, then open [the forwarded picker](http://127.0.0.1:8769/).

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8769:/path/from/remote/picker.sock user@compute.example.org
```

## Local micrographs

For single particles, put one aligned image in each MRC, MRCS, TIFF or NPY file. From the source checkout, substitute the real pixel size in Å/px and diameter in Å.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt 'ultralytics==8.3.228'
python source/teach_app.py --prepare-yolo
python source/teach_app.py --folder /path/to/images --pixel-size 1.1 --diameter 250 --open
```

Use `--training N` for the first N files in filename order. The default is one. This mode saves labels locally and has no connected batch actions.

### Apple silicon

On Apple silicon, the local folder command above and personal RELION launches use the Mac GPU through PyTorch Metal (MPS) for YOLO training and previews. The first fit can take extra time to compile GPU operations.

```sh
python3 source/portable_picker.py --setup --relion /path/to/project
```

On macOS 14 or later, personal RELION setup also installs Core ML tools. For single-species particles, **Run YOLO → Use Neural Engine when ready** is experimental and checked by default. Live Picker prepares the full fit in the background after edits settle. Start immediately to use Metal while preparation finishes, or wait for **Ready for this model**. The run records its choice and keeps it on resume. Combined scoring, learned rejection corrections, multispecies and filaments stay on Metal.

Core ML uses half precision and can shift scores and centres near a cutoff. Uncheck the option to use the same inference path as the preview. The picker caches up to 16 compiled detectors under `.neural-engine` in your samples directory, so a saved model can reopen faster. To skip Core ML entirely, set `LIVE_PICKER_NEURAL_ENGINE=0` before launching or running setup.

If PyTorch lacks the required Metal support at startup, Live Picker warns you and uses CPU. Add `--device cpu` to force CPU or `--device mps` to require Metal. In an environment with the weights installed, run `python3 source/portable_picker.py --offline --check` to verify both models on the selected device. Metal uses unified memory, so reduce the sample size if memory runs low.

Connected CryoSPARC jobs still use CPU or registered CUDA devices. Opening a remote picker in a Mac browser leaves the computation on the server.

## Preview and production speed

After you add labels to a fitted model, a **Provisional** overlay can appear while YOLO refits. These suggestions may change. Only the full fit can be saved or used for production. It starts from the original weights or your selected starting model.

- **Single particles** use an 8-step preview for additions up to 32 marks and strokes in the standard single-species YOLO view. The full refit starts after 650 ms without another edit following the preview. Other edits go straight to a full fit.
- **Filaments** use a 24-step preview after you append traces. The visible micrograph gets the first overlay from the full fit too. Saving and export unlock when all fields finish.
- **Production** overlaps image preparation, inference and decoding where supported. Picks and checkpoints stay in source order. Reusing saved weights avoids small differences that can arise between independent GPU refits.

To change the defaults, set these variables before starting the picker and restart any shared server.

| Setting | Effect |
| --- | --- |
| `LIVE_PICKER_TWO_STAGE=0` | Skip provisional overlays. |
| `LIVE_PICKER_ASYNC_BATCH=0` | Run the production stages serially. |
| `LIVE_PICKER_FUSED_CROPS=1` | Try experimental Triton training crops on compatible CUDA systems. The first fit includes compilation time. |
| `LIVE_PICKER_MIXED_INFERENCE=1` | Try experimental FP16 inference on CUDA. Scores and borderline picks can change. The job snapshot retains this setting. |

## Storage and updates

Keep `~/.local/share/live-picker/` private and backed up. It stores environments, weights and samples, including images and labels. Personal logins use separate account folders. To override storage use `--root` with a private sample directory per instance and account. Only one picker should own a directory at a time.

To update, replace the script and repeat the same launch command. Use `--check` in a configured environment to verify both checkpoints and run a small inference. Add `--device cuda` to test the visible default GPU. `--check-imports` only verifies imports. For managed installations and release verification see [Contributing](CONTRIBUTING.md).
