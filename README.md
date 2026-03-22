# FoundationFastGluePose

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

FoundationFastGluePose is the implementation companion to the thesis "Efficient Multi-Object Pose Estimation and Tracking for Real-Time Industrial Robots". It combines FastSAM for instance segmentation, DISK + LightGlue for object identification, and NVIDIA FoundationPose for 6D pose estimation and tracking. The project focuses on industrial deployment constraints: modular design, reproducible evaluation, and a memory-aware execution strategy that was formulated for a 12 GB TITAN XP setting and also demonstrated on an RTX 4090.

[Live Demo Site](https://Ganesh8888.github.io/FoundationFastGluePose/) | [Repository](https://github.com/Ganesh8888/FoundationFastGluePose)

![Pipeline Overview](assets/pipeline_overview.png)

## Abstract

This work addresses the problem of multi-object 6D pose estimation and tracking for unseen objects in industrial scenes under constrained computational resources. The proposed pipeline builds on FoundationPose, which offers strong performance for unseen objects but requires an externally provided positional binary mask. To address that deployment limitation, the system integrates feature extraction and matching together with lightweight segmentation to generate reliable masks automatically. The resulting pipeline performs object identification, binary mask generation, per-object pose registration, and temporal tracking while explicitly managing memory use through sequential initialization.

## Key Contributions

- A lightweight multi-object pose estimation and tracking pipeline designed for constrained industrial deployment.
- An adaptation of FoundationPose from single-object processing to multi-object processing through explicit management of multiple object states.
- A mask-generation stage built from DISK + LightGlue and FastSAM so FoundationPose can be used without externally supplied binary masks.
- A sequential pose-registration strategy that keeps the full pipeline within a 12 GB GPU budget.
- A structured evaluation covering BOP pose accuracy, segmentation-mask impact, runtime, memory usage, and failure-case analysis.

## Project At A Glance

- Problem: multi-object 6D pose estimation and tracking of unseen objects in cluttered industrial scenes.
- Main scripts: `multi_object_pipeline.py` for offline processing and `realstream.py` for live streaming.
- Demo assets: videos, thumbnails, GIFs, and a hosted GitHub Pages site under `docs/`.
- Hardware story: formulated around a constrained 12 GB TITAN XP budget and demonstrated on RTX 4090 as well.

## Method Overview

The thesis formulation organizes the system into four stages:

1. Match object reference imagery against the scene using DISK + LightGlue to localize candidate objects.
2. Use the resulting bounding boxes as prompts for FastSAM to generate positional binary masks.
3. Initialize each object pose with FoundationPose registration, one object at a time to stay within the memory budget.
4. Track all initialized objects across later frames through lower-cost temporal refinement.

This sequential-registration then multi-object-tracking design is the central systems idea of the thesis. It is what makes the pipeline executable under the fixed 12 GB VRAM constraint while preserving multi-object support.

## Evaluation Summary

The thesis evaluates the pipeline with standard BOP metrics, a mask-quality ablation, and practical systems measurements.

### BOP Average Recall

Across four representative scenes drawn from MR6D and DoPose, the thesis reports an average recall of `0.483`, with per-metric averages of:

- `AR(VSD) = 0.502`
- `AR(MSSD) = 0.508`
- `AR(MSPD) = 0.439`

Scene-level BOP19 values reported in the thesis:

| Scene | Description | AR |
| --- | --- | --- |
| S1 - MR6D | Similar-feature containers | 0.757 |
| S2 - MR6D | Mixed geometry objects | 0.459 |
| S3 - DoPose | Structured tabletop | 0.387 |
| S4 - DoPose | Cluttered bin-picking | 0.330 |

### Generated Mask Versus Ground-Truth Mask

The thesis also compares generated masks against ground-truth masks for two objects:

| Object | Diameter (mm) | MSSD gap | MSPD gap |
| --- | --- | --- | --- |
| Blue KLT | 735.2 | +0.20 mm | +0.28 px |
| Big KLT | 537.8 | +0.39 mm | +0.52 px |
| Mean gap | --- | +0.30 mm | +0.40 px |

These numbers support the thesis claim that geometric discrepancies introduced by FastSAM + LightGlue masks do not significantly affect downstream pose estimation accuracy.

### Memory And Runtime

The thesis reports the following practical systems measurements:

| Stage | Peak memory | Runtime | Remarks |
| --- | --- | --- | --- |
| Pose registration on frame 0 | ~5.3 GB | ~7.77 to 8.34 s | One-time per object |
| Tracking per frame | ~0.6 GB | ~0.62 s/frame | Recurrent stage |
| Total device-level peak | ~11.1 to 11.3 GB | --- | Motivates sequential registration |

The thesis also reports one-time segmentation times of `1.17 s` on MR6D and `1.32 s` on DoPose. Together, these measurements explain why the project emphasizes sequential pose registration followed by lower-cost tracking.

## Results And Demo

### Visual Results

![blue_klt + big_klt results](assets/blue_klt_big_klt.gif)

- Hosted demo page with embedded MP4s: [FoundationFastGluePose Demo](https://Ganesh8888.github.io/FoundationFastGluePose/)
- TITAN XP demo video: [MP4](assets/titan_xp_4x.mp4)
- RTX 4090 high-resolution demo video: [MP4](assets/realstream_4090_high_res.mp4)

### Qualitative Benchmark Summary

| Hardware | Scenario | Observation |
| --- | --- | --- |
| TITAN XP 12 GB | Multi-object tracking demo | Confirms the pipeline can run within an approximately 11.1 to 11.3 GB peak memory budget; video is shown sped up 4x to compensate for slower tracking. |
| RTX 4090 | High-resolution realtime demo | Shows the same pipeline running more comfortably at higher throughput and resolution. |

This repository now reflects the evaluation framing used in the thesis: BOP-style accuracy, generated-mask integrity, memory analysis, runtime analysis, and explicit failure cases.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `multi_object_pipeline.py` | Offline pipeline for segmentation, initialization, and tracking on demo frames or datasets. |
| `realstream.py` | Realtime pipeline using a RealSense stream. |
| `estimater.py` | FoundationPose wrapper and visualization helpers. |
| `datareader.py` | Dataset and RealSense stream readers. |
| `demo_data/` | Example meshes, RGB-D frames, reference images, and masks. |
| `assets/` | README media such as the pipeline figure, GIFs, and downloadable MP4s. |
| `docs/` | GitHub Pages site with videos, overview, and reproducibility notes. |
| `learning/`, `bundlesdf/`, `mycpp/` | Supporting training, CUDA/C++ extensions, and related project components. |

## Installation

This project is built on top of NVIDIA FoundationPose, so the environment setup closely follows the upstream installation steps.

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

### Pretrained Models

- Download the FoundationPose network weights from [this folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) and place them under `weights/`.
- Download or provide the FastSAM weights referenced by `--fastsam_weights`.

## Quickstart

### Offline Pipeline

```bash
python multi_object_pipeline.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug 1 \
  --debug_dir ./debug
```

### Realtime Pipeline

```bash
python realstream.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug_dir ./debug \
  --draw_overlays 1 \
  --draw_fps_text 0
```

## Configuration Notes

- Both main scripts define an `OBJECT_CONFIGS` dictionary near the top. Update it to point to your object meshes, reference images, and scene directories.
- `multi_object_pipeline.py` expects RGB-D data under the configured `scene_dir` and uses a sample frame for initialization.
- `realstream.py` uses `RealSenseStreamReader` for live capture and can be adapted for prerecorded streams.
- Visualizations are written under `--debug_dir/track_vis` when debugging is enabled.

Example object entry:

```python
OBJECT_CONFIGS = {
    "blue_klt": {
        "mesh_path": f"{code_dir}/demo_data/kisten/mesh/blue_klt.ply",
        "ref_img": f"{code_dir}/demo_data/kisten/data_glue/blue_klt.png",
        "scene_dir": f"{code_dir}/demo_data/kisten",
        "est_refine": 5,
        "imgsz": 640,
        "color": (0, 255, 0),
        "obj_id": 4,
    }
}
```

## Memory-Constrained Deployment

The repository was designed with limited VRAM in mind. The thesis specifically adopts the following practical choices:

- Keep the default execution order: feature matching and segmentation, then sequential pose initialization, then tracking.
- Use `640` resolution for LightGlue + DISK + FastSAM and `480` for FoundationPose to preserve a workable trade-off between memory, runtime, and accuracy.
- Reduce refinement iterations with `--est_refine_iter` and `--track_refine_iter` if needed.
- Clear CUDA memory between major stages and delete intermediate objects when they are no longer needed.
- Use the saved debug outputs to inspect failures before increasing model complexity.

## Limitations

- The pipeline depends on the quality of feature matching and generated masks, so weak correspondences or degraded segmentation can hurt initialization.
- Runtime and stability still depend heavily on GPU memory and CUDA-compatible dependencies.
- Failure cases highlighted in the thesis include temporal discontinuities, cluttered environments with competing features, and scenes with multiple objects from the same class.
- Configuration is still code-driven through `OBJECT_CONFIGS`, which is flexible but less user-friendly than a dedicated config file or CLI schema.
- The current formulation assumes at most one reliably tracked instance per class, which limits robustness in true multi-instance scenes.

## Recommended Thesis Companion Material

To present this work most effectively, pair the repository with:

- A thesis PDF or technical report.
- A short slide deck or poster.
- A small benchmark table with hardware, resolution, object count, and runtime.
- A short limitations and future-work summary.

The repository and the demo site are strongest when they point to those materials as the authoritative academic reference.

## Future Work

The thesis identifies several natural next steps:

- Scale the study to additional pose-estimation methods for broader comparison.
- Extend the pipeline to handle multiple objects from the same class more robustly.
- Reduce the dependency on fixed CAD models.

## Citation

If you use this project, please cite both this repository and the upstream research it builds on.

```bibtex
@software{foundationfastgluepose,
  author = {Ganesh},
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

## Acknowledgments

- [NVIDIA FoundationPose](https://github.com/NVlabs/FoundationPose)
- [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)
- [LightGlue](https://github.com/cvg/LightGlue)
- The open-source computer vision community
