# FoundationFastGluePose

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

FoundationFastGluePose is a thesis-driven pipeline for multi-object 6D pose estimation that combines FastSAM for instance segmentation, DISK + LightGlue for robust object localization, and NVIDIA FoundationPose for registration and tracking. The project focuses on practical deployment: modular design, reproducible demos, and a memory-aware execution strategy that was tested on a TITAN XP with 12 GB VRAM as well as on an RTX 4090.

[Live Demo Site](https://Ganesh8888.github.io/FoundationFastGluePose/) | [Repository](https://github.com/Ganesh8888/FoundationFastGluePose)

![Pipeline Overview](assets/pipeline_overview.png)

## Abstract

This project studies how recent foundation and matching models can be combined into a usable multi-object 6D pose estimation system. The pipeline performs object segmentation, uses local feature matching to associate reference images with detected objects, initializes FoundationPose per object, and then tracks all objects across subsequent frames. A core emphasis of the work is making this stack usable under constrained memory conditions by separating the expensive initialization stage from a lighter tracking stage.

## Key Contributions

- A practical multi-object 6D pose estimation pipeline built from FastSAM, DISK + LightGlue, and FoundationPose.
- A memory-aware execution model that performs heavy per-object registration sequentially before switching to lower-cost multi-object tracking.
- Support for both offline dataset-style evaluation and live RealSense streaming.
- A modular implementation that makes it straightforward to inspect, adapt, and extend the segmentation, matching, and pose-estimation stages.

## Project At A Glance

- Problem: multi-object 6D pose estimation for cluttered scenes with practical GPU memory limits.
- Main scripts: `multi_object_pipeline.py` for offline processing and `realstream.py` for live streaming.
- Demo assets: videos, thumbnails, GIFs, and a hosted GitHub Pages site under `docs/`.
- Hardware story: designed and tested with a memory-constrained TITAN XP setup and demonstrated on RTX 4090 as well.

## Method Overview

The pipeline is organized into four stages:

1. Segment candidate objects with FastSAM.
2. Match reference images to detected regions using DISK + LightGlue.
3. Initialize each object pose with FoundationPose registration, one object at a time to control memory use.
4. Track all initialized objects across later frames with lower memory overhead.

This sequential-initialization then multi-object-tracking design is the central systems idea in the repository. It allows the project to stay practical on more modest hardware while still supporting richer multi-object scenes.

## Results And Demo

### Visual Results

![blue_klt + big_klt results](assets/blue_klt_big_klt.gif)

- Hosted demo page with embedded MP4s: [FoundationFastGluePose Demo](https://Ganesh8888.github.io/FoundationFastGluePose/)
- TITAN XP demo video: [MP4](assets/titan_xp_4x.mp4)
- RTX 4090 high-resolution demo video: [MP4](assets/realstream_4090_high_res.mp4)

### Qualitative Benchmark Summary

| Hardware | Scenario | Observation |
| --- | --- | --- |
| TITAN XP 12 GB | Multi-object tracking demo | Confirms the pipeline can run under tighter VRAM constraints; video is shown sped up 4x to compensate for slower tracking. |
| RTX 4090 | High-resolution realtime demo | Shows the same pipeline running more comfortably at higher throughput and resolution. |

This repository currently emphasizes qualitative and systems-level evaluation. If you have a thesis PDF, report, or measured benchmark table, linking it here will make the presentation even stronger.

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

The repository was designed with limited VRAM in mind. A few practical rules matter:

- Keep the default execution order: segmentation, then sequential pose initialization, then tracking.
- Lower `--imgsz` if you hit memory limits.
- Reduce refinement iterations with `--est_refine_iter` and `--track_refine_iter` if needed.
- Reduce keypoint extraction load if matching becomes a bottleneck.
- Use the saved debug outputs to inspect failures instead of increasing model complexity immediately.

## Limitations

- The pipeline depends on the quality of FastSAM masks and reference-image matching, so poor segmentation or weak texture cues can hurt initialization.
- Runtime and stability still depend heavily on GPU memory and CUDA-compatible dependencies.
- The repository currently emphasizes qualitative demonstrations more than a standardized benchmark suite.
- Configuration is still code-driven through `OBJECT_CONFIGS`, which is flexible but less user-friendly than a dedicated config file or CLI schema.

## Recommended Thesis Companion Material

To present this work most effectively, pair the repository with:

- A thesis PDF or technical report.
- A short slide deck or poster.
- A small benchmark table with hardware, resolution, object count, and runtime.
- A short limitations and future-work summary.

The repository and the demo site are strongest when they point to those materials as the authoritative academic reference.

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
