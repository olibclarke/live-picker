# References and third-party notices

## Prior work and software citations

Live Picker uses the Ultralytics implementation of YOLO11. The following papers describe earlier approaches to cryo-EM picking and the processing packages that Live Picker connects to.

| Work | Relevance |
| --- | --- |
| [Jocher & Qiu, Ultralytics YOLO11 (2024)](https://docs.ultralytics.com/models/yolo11/#citations-and-acknowledgments) | Pretrained detector and segmentation features used for fine-tuning |
| [Wagner et al., SPHIRE-crYOLO (2019)](https://doi.org/10.1038/s42003-019-0437-z) and [filament mode (2020)](https://doi.org/10.1107/S2059798320007342) | Earlier YOLO-based particle picking and filament tracing |
| [Bepler et al., Topaz (2019)](https://doi.org/10.1038/s41592-019-0575-8) | Prior work on learning from sparse positive labels in cryo-EM |
| [Punjani et al., cryoSPARC (2017)](https://doi.org/10.1038/nmeth.4169) | CryoSPARC processing and job integration |
| [Scheres, RELION (2012)](https://doi.org/10.1016/j.jsb.2012.09.006) | RELION processing and STAR metadata |

Use the citations appropriate to your workflow and processing software version. Live Picker has its own training and tracing code. Neither crYOLO nor Topaz is required.

## Sign-in artwork

The sign-in page uses original surface renderings of three public cryo-EM maps. The views are smoothed and scaled independently for display.

- Rabbit RyR1, [EMD-74445](https://www.ebi.ac.uk/emdb/EMD-74445) · [Kim et al. (2026)](https://doi.org/10.1038/s41467-026-76519-y)
- Human stomatin, [EMD-73881](https://www.ebi.ac.uk/emdb/EMD-73881) · [Vallese et al. (2026)](https://doi.org/10.1126/sciadv.aec1721)
- Rabbit vault, [EMD-73814](https://www.ebi.ac.uk/emdb/EMD-73814) · [Li, Vallese & Clarke (2026)](https://doi.org/10.1126/sciadv.adz6794)

## Distribution

Live Picker is licensed under the [GNU Affero General Public License, version 3 only](LICENSE). Third-party components retain their respective licenses and copyright notices. The distribution ships the integration code. Setup obtains the dependencies and pretrained models separately.

Optional Neural Engine inference on Apple silicon uses [Apple Core ML Tools 9.0](https://github.com/apple/coremltools/tree/9.0) under the [BSD license](https://github.com/apple/coremltools/blob/9.0/LICENSE.txt).

## YOLO

The single-particle engine uses the [Ultralytics 8.3.228 Python package](https://pypi.org/project/ultralytics/8.3.228/) and YOLO11n detector. For filaments, Live Picker loads the first five layers of YOLO11n-seg and converts them to numeric arrays for the centreline and orientation model. Credit for YOLO11 and its pretrained weights belongs to Ultralytics and its contributors.

- [Upstream source at v8.3.228](https://github.com/ultralytics/ultralytics/tree/v8.3.228) and [license](https://github.com/ultralytics/ultralytics/blob/v8.3.228/LICENSE)
- [Official assets at v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
- [Ultralytics licensing guidance](https://www.ultralytics.com/license)

The default installation uses the AGPL-3.0 terms. Ultralytics also offers separate Enterprise terms and treats its pretrained and fine-tuned models as covered by its licensing policy. Check the terms for any model you distribute or serve, including converted weights. This release contains no trained checkpoints or experimental data.

| Download | SHA-256 verified before loading |
| --- | --- |
| `yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `yolo11n-seg.pt` | `55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152` |

## Processing software

[cryosparc-tools](https://github.com/cryoem-uoft/cryosparc-tools) is the Python client from Structura Biotechnology Inc. Its v5.1.0 release uses BSD 3-Clause terms. CryoSPARC itself is a separately licensed product. Your institution supplies the server and accounts. This independent project does not imply vendor affiliation or endorsement.

[RELION](https://relion.readthedocs.io/en/release-5.0/) is installed separately. Live Picker reads and writes STAR files and calls the local `relion_pipeliner` executable for native External jobs. See the [RELION source and license](https://github.com/3dem/relion).

## Other dependencies

Server mode uses [HTTPX](https://github.com/encode/httpx) under the BSD 3-Clause license via cryosparc-tools.

Lab HTTP mode includes the unmodified [TweetNaCl.js 1.0.3](https://github.com/dchest/tweetnacl-js/tree/v1.0.3) public-domain implementation by Dmitry Chestnykh and Devi Mandiri. The npm file `nacl-fast.js` is distributed as [tweetnacl.js](source/tweetnacl.js). Its SHA-256 is `6bcd37a3b20dce913f82d4b23e4e2b661058b4b953df8a3f8c45d56ac4f72447`. Setup installs [PyNaCl](https://github.com/pyca/pynacl) under Apache-2.0 for the server side. Its wheels may include libsodium under the ISC license.

[PyTorch](https://github.com/pytorch/pytorch) and [torchvision](https://github.com/pytorch/vision), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [mrcfile](https://github.com/ccpem/mrcfile) use BSD-style terms. [Pillow](https://python-pillow.org/) uses the MIT-CMU license. Individual binary builds and their bundled libraries can carry additional notices. The optional legacy review dependencies timm and safetensors use Apache-2.0. Optional encoder checkpoints have their own licenses and are not supplied.

Consult the licenses installed with the specific package versions before repackaging dependencies, containers or model files.
