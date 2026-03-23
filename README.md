# Efficient Multi-Object 6D Pose Estimation and Tracking

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

`FoundationFastGluePose` is the repository implementation companion to the thesis "Efficient Multi-Object Pose Estimation and Tracking for Real-Time Industrial Robots". It combines DISK + LightGlue for object identification, FastSAM for mask generation, and NVIDIA FoundationPose for 6D pose estimation and tracking. The project is centered on unseen-object handling and constrained deployment, with a formulation that stays within a 12 GB TITAN XP budget and is also demonstrated on an RTX 4090.

[Live Demo Site](https://Ganesh8888.github.io/FoundationFastGluePose/)

![Pipeline Overview](assets/pipeline_overview.png)

## Overview

This work addresses multi-object 6D pose estimation and tracking for unseen objects in industrial scenes under constrained computational resources. The pipeline extends FoundationPose, which requires an externally provided positional binary mask, by adding feature-based object identification and lightweight mask generation. The core design choice is sequential pose registration followed by lower-cost multi-object tracking, which keeps the pipeline executable under a fixed 12 GB VRAM limit.

## Key Points

- Multi-object 6D pose estimation and tracking for unseen objects.
- FoundationPose extended from single-object processing to coordinated multi-object processing.
- DISK + LightGlue and FastSAM used to generate the binary masks required by FoundationPose.
- Sequential registration used to control memory use during initialization.
- The pipeline is scalable to denser scenes, as illustrated by the five-object tracking demo on RTX 4090 hardware.
- Evaluation focused on representative outputs, runtime, memory behavior, and failure cases rather than a full benchmark release.

## Installation

This project builds on top of NVIDIA FoundationPose, so setup closely follows the upstream environment requirements.

```bash
git clone https://github.com/Ganesh8888/FoundationFastGluePose.git
cd FoundationFastGluePose

conda create -n FFGP python=3.9
conda activate FFGP

conda install conda-forge::eigen=3.4.0
export CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH:/eigen/path/under/conda"

python -m pip install -r requirements.txt
python -m pip install --quiet --no-cache-dir git+https://github.com/NVlabs/nvdiffrast.git
python -m pip install --quiet --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt200/download.html

CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.9/site-packages/pybind11/share/cmake/pybind11 bash build_all_conda.sh

git clone https://github.com/cvg/LightGlue.git
cd LightGlue
python -m pip install -e .
```

- Download the FoundationPose network weights from [this folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) and place them under `weights/`.
- Download or provide the FastSAM weights referenced by `--fastsam_weights`.

## Quickstart

Offline pipeline:

```bash
python multi_object_pipeline.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug 1 \
  --debug_dir ./debug
```

Realtime pipeline:

```bash
python realstream.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug_dir ./debug \
  --draw_overlays 1 \
  --draw_fps_text 0
```

Both main scripts define an `OBJECT_CONFIGS` dictionary near the top. Update it to point to your object meshes, reference images, and scene directories.

## Method

The system is organized into four steps:

1. Match object reference imagery against the scene using DISK + LightGlue, then use the resulting bounding boxes to guide FastSAM.
2. Initialize each object pose with FoundationPose registration, one object at a time to stay within the memory budget.
3. Track all initialized objects across later frames through lower-cost temporal refinement.
4. Keep the full pipeline practical through sequential registration, reduced internal resolution, and explicit memory cleanup.

In the thesis configuration, LightGlue + DISK + FastSAM operate at `640` resolution while FoundationPose uses `480`.

## Results

![blue_klt + big_klt results](assets/blue_klt_big_klt.gif)

Unless explicitly labeled otherwise, the qualitative outputs and reported measurements shown in this repository were produced in the TITAN XP 12 GB setup. The two exceptions are the RTX 4090 high-resolution demo and the RTX 4090 five-object tracking demo.

- Hosted demo page with embedded MP4s: [FoundationFastGluePose Demo](https://Ganesh8888.github.io/FoundationFastGluePose/)
- TITAN XP demo video: [MP4](assets/titan_xp_4x.mp4)
- RTX 4090 high-resolution demo video: [MP4](assets/realstream_4090_high_res.mp4)
- RTX 4090 five-object tracking demo video: [MP4](assets/realstream_4090_5_objects.mp4)

The five-object tracking result shows that the pipeline scales beyond minimal scene setups and can maintain coordinated multi-object pose tracking in denser configurations.

Representative runtime and memory measurements reported in the thesis:

| Stage | Peak memory | Runtime |
| --- | --- | --- |
| Pose registration on frame 0 | ~5.3 GB | ~7.77 to 8.34 s per object |
| Tracking per frame | ~0.6 GB | ~0.62 s/frame |
| Total device-level peak | ~11.1 to 11.3 GB | constrained by 12 GB budget |

## Limitations

- The pipeline depends on feature-matching quality and generated-mask quality, and the current formulation effectively assumes one reliably tracked instance per class, so ambiguous correspondences and true multi-instance scenes can both propagate errors into later stages.
- Runtime and deployment complexity are still shaped by CUDA, PyTorch3D, and FoundationPose environment requirements.

## Future Work

- Scale the study to additional pose-estimation methods for broader comparison.
- Extend the pipeline to handle multiple objects from the same class more robustly.
- Reduce the dependency on fixed CAD models.

This work is currently being extended toward a conference submission, and I am open to collaborators or co-authors interested in multi-object pose estimation, tracking, and practical robotic deployment.

## Citation

If you use this project, please cite both this repository and the upstream research it builds on.

```bibtex
@software{foundationfastgluepose,
  author = {Karpaga Ganesh Venkata Krishnan and Lokeshwaran Manohar and Alice Kirchheim},
  title = {FoundationFastGluePose},
  year = {2024},
  url = {https://github.com/Ganesh8888/FoundationFastGluePose}
}
```

```bibtex
@inproceedings{foundationpose2024,
  title={FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects},
  author={Wen, Bowen and others},
  booktitle={CVPR},
  year={2024}
}

@inproceedings{fastsam2023,
  title={Fast Segment Anything},
  author={Zhao, Xu and others},
  booktitle={arXiv preprint arXiv:2306.12156},
  year={2023}
}

@inproceedings{lightglue2023,
  title={LightGlue: Local Feature Matching at Light Speed},
  author={Lindenberger, Philipp and others},
  booktitle={ICCV},
  year={2023}
}

@inproceedings{disk2020,
  title={DISK: Learning local features with policy gradient},
  author={Tyszkiewicz, Michal and others},
  booktitle={NeurIPS},
  year={2020}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
