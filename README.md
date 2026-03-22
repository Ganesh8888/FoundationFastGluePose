# FoundationPose Multi-Object Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A lightweight, modular pipeline for **multi-object 6D pose estimation** using state-of-the-art computer vision methods. This implementation combines object segmentation, feature matching, and pose estimation into a unified framework suitable for both research and real-world applications.
The entire is formulated and tested in a memory restricted environment(TITAN XP - 12GB VRAM)

## Execution model

This pipeline is designed to minimize peak GPU memory by separating a memory-heavy, sequential pose-estimation stage from a lightweight, parallel tracking stage:

- Sequential pose estimation: the scripts run segmentation + a single-object (per-object) registration pass on an initial reference frame. Doing the costly per-object registration sequentially (one object at a time) reduces simultaneous memory pressure from multiple rasterizers / refiners and lets large models be loaded and freed deterministically.
- Parallel tracking (low-memory): once initial poses are obtained, the `Multi-Object Tracker` reuses the initialized estimators and runs fast iterative tracking across frames. Tracking is far less memory intensive than the initial registration.

These guidelines follow the diagram shown below: dotted lines indicate memory flow (what the estimators store/need), while the red arrows indicate the execution order (segmentation -> sequential estimation -> multi-object tracking). Following the sequential-then-parallel pattern helps this pipeline run stably on GPUs with ~12 GB VRAM.

![Pipeline Overview](assets/pipeline_overview.png)

## Project Overview

This project implements a robust multi-object 6D pose estimation pipeline that leverages:

- **[FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)**: Fast Segment Anything Model for efficient instance segmentation
- **[DISK](https://github.com/cvlab-epfl/disk) + [LightGlue](https://github.com/cvg/LightGlue)**: Robust local feature extraction and matching for object localization
- **[FoundationPose](https://github.com/NVlabs/FoundationPose)**: NVIDIA's foundation model for 6D object pose estimation and tracking

### Key Features

- **Multi-object support**: Simultaneously track multiple objects in a scene
- **Modular architecture**: Easy to swap components (segmentation, matching, pose estimation)
- **Memory-efficient**: Incorporates measures to run on memory constraint enviroments(Tested on Titan XP 12GB VRAM)
- **Realsense D435i Integration**: Can be implemented for real-world scenarios(has support for realsense D435i)
- **Robust matching**: RANSAC-based outlier filtering for reliable object detection

## Data Preparation

### Download Pretrained Models

1) Download the FoundationPose network weights from [here](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) and put them under the folder `weights/`

## Installation

This project is built upon **NVIDIA FoundationPose**. So installation is almost identical to FoundationPose.

- Clone this repo using

```bash
git clone https://github.com/Ganesh8888/FoundationFastGluePose.git && cd FoundationFastGluePose
```

- Setup conda environment

```bash
# create conda environment
conda create -n FFGP python=3.9

# activate conda environment
conda activate FFGP

# Install Eigen3 3.4.0 under conda environment
conda install conda-forge::eigen=3.4.0
export CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH:/eigen/path/under/conda"

# install updated dependencies
python -m pip install -r requirements.txt

# Install NVDiffRast
python -m pip install --quiet --no-cache-dir git+https://github.com/NVlabs/nvdiffrast.git

# PyTorch3D
python -m pip install --quiet --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt200/download.html

# Build extensions
CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.9/site-packages/pybind11/share/cmake/pybind11 bash build_all_conda.sh

# Install LightGlue
git clone https://github.com/cvg/LightGlue.git && cd LightGlue
python -m pip install -e .
```

## Usage

This repository provides two main entry points for running the pipeline:

- `multi_object_pipeline.py`: offline / dataset mode. Runs segmentation on an initial frame,
  performs per-object registration (FoundationPose) on frame 0, then runs multi-object tracking
  across the sequence and writes visualizations to the debug folder.
- `realstream.py`: real-time streaming mode. Uses `RealSenseStreamReader` to read camera frames,
  runs a single segmentation pass at startup and then performs continuous tracking with live overlays.

Quick examples

Offline (process dataset/demo frames):

```bash
python multi_object_pipeline.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug 1 \
  --debug_dir ./debug
```

Realtime (RealSense camera):

```bash
python realstream.py \
  --fastsam_weights ./weights/FastSAM-x.pt \
  --imgsz 640 \
  --debug_dir ./debug \
  --draw_overlays 1 \
  --draw_fps_text 0
```

Important notes

- Both scripts initialize heavyweight models at startup (DISK / LightGlue matcher and FastSAM). Expect a slow first-run while models load to GPU.
- Both scripts require valid `FastSAM` weights (use `--fastsam_weights` to point to your file). If the weights are missing the script will exit with an error.
- Edit the `OBJECT_CONFIGS` dictionary inside each script (`multi_object_pipeline.py` and `realstream.py`) to set each object's `mesh_path`, `ref_img`, and `scene_dir` to match your dataset or demo files.
- `multi_object_pipeline.py` expects a sample frame (the script uses `000011.png` in the configured `scene_dir` by default). Masks are saved to `{scene_dir}/masks` and visualizations are written to the `--debug_dir/track_vis` folder.
- `realstream.py` uses `RealSenseStreamReader` for live capture. If you run without a RealSense device the reader may fail — use the demo data paths or a pre-recorded dataset variant instead.
- Control refinement iterations with `--est_refine_iter` and `--track_refine_iter` to tradeoff runtime vs. pose accuracy.
- On headless servers (no DISPLAY/WAYLAND) visualiations are saved to disk instead of shown.

- Offline (`multi_object_pipeline.py`) produces saved visualizations under `--debug_dir/track_vis` (per-frame PNGs) and a final timing summary in the logs.
- Realtime (`realstream.py`) shows live overlays and prints an average FPS summary after the stream ends; it also saves per-frame debug visualizations to `--debug_dir/track_vis` when `--debug` is enabled.

Troubleshooting

- If you see CUDA out-of-memory, reduce `--imgsz`, reduce `max_num_keypoints` (in code), or run on a machine with more GPU memory.
- If segmentation fails for an object the script writes an empty mask as a fallback and continues; check the saved masks under `{scene_dir}/masks`.

If you want, I can also add example `OBJECT_CONFIGS` snippets into the README or prepare a small example dataset entry next.

### OBJECT_CONFIGS format and norms

Both `multi_object_pipeline.py` and `realstream.py` use a top-level `OBJECT_CONFIGS` Python dict to declare objects. Follow these norms when adding or editing entries:

- **Location**: Edit the `OBJECT_CONFIGS` dictionary at the top of `multi_object_pipeline.py` or `realstream.py` to register objects for the pipeline.
- **Paths**: Use repository-relative paths where possible (e.g. `demo_data/...`) or absolute paths. Ensure files exist before running.
- **Units**: Meshes are expected in millimeters (mm). The scripts convert mesh vertices to meters automatically (the code applies a 0.001 scale / divides by 1000). If your meshes are already in meters, resave or adapt the code accordingly.
- **Required fields**:
  - `mesh_path` (str): Path to the object mesh (PLY/OBJ). Example: `demo_data/kisten/mesh/blue_klt.ply`.
  - `ref_img` (str): Path to a reference image of the object (used for LightGlue matching).
  - `scene_dir` (str): Directory containing the scene dataset (scripts expect `rgb/` and depth files for offline mode; `realstream.py` uses the demo path by default).

- **Optional / recommended fields**:
  - `est_refine` (int): Number of refinement iterations for initial estimation (default present in scripts).
  - `imgsz` (int): Image size used for segmentation (e.g. 640).
  - `color` (tuple): `(R, G, B)` color used for visualization overlays (0-255 each).
  - `obj_id` (int): Optional dataset-specific object id (used in `realstream.py` examples).

- **Behavior notes**:
  - `multi_object_pipeline.py` uses a sample frame (by default `rgb/000011.png`) from `scene_dir` for the initial segmentation and registration. Masks are saved to `{scene_dir}/masks`.
  - `realstream.py` runs one segmentation pass on the first captured frame (or demo frame) and then performs continuous tracking using the initialized `FoundationPose` estimators.

Example `OBJECT_CONFIGS` snippet :

```python
OBJECT_CONFIGS = {
    'blue_klt': {
        'mesh_path': f'{code_dir}/demo_data/kisten/mesh/blue_klt.ply',
        'ref_img': f'{code_dir}/data_glue/blue_klt.png',
        'scene_dir': f'{code_dir}/demo_data/kisten',
        'est_refine': 5,
        'imgsz': 640,
        'color': (0, 255, 0),
        'obj_id': 4
    }
}
```

## Tips for running in low memory environment

Practical tips for running on a Titan XP (12 GB VRAM):

- Use the default execution order (segmentation -> sequential registration -> multi-object tracking) to avoid OOM during startup.
- Lower `--imgsz` (e.g. 480 or 512) to reduce both FastSAM and rasterizer memory usage.
- Reduce `max_num_keypoints` in the extractor (DISK/SuperPoint initialization in the scripts) when you hit memory limits.
- Reduce refinement iterations: pass lower values for `--est_refine_iter` and `--track_refine_iter` to trade accuracy for memory and speed.
- Free caches between heavy steps: the scripts already call `torch.cuda.empty_cache()` after segmentation/estimation — keep this behavior and avoid holding extra large tensors across stages.
- Use CPU fallbacks for aux tasks (e.g. preprocess on CPU) if VRAM remains tight.
- Enable `torch.backends.cudnn.benchmark = True` (already used in `realstream.py`) for faster convolutions; avoid forcing deterministic behavior during inference.

## Example Results

### Multi-Object Tracking Visualization

Run the offline pipeline with `multi_object_pipeline.py` to perform segmentation, per-object registration on the initial frame, and multi-frame tracking. The script saves masks to each scene's `masks/` folder and visualizations to the `--debug_dir/track_vis` directory. Example output (registrations + tracking overlays) for the `blue_klt` and `big_klt` demo objects:

![blue_klt + big_klt results](assets/blue_klt_big_klt.gif)

## Live Demo

- Visit the hosted demo site: [FoundationFastGluePose Demo](https://Ganesh8888.github.io/FoundationFastGluePose/) — contains playable demo videos, quickstart instructions, and example commands.

Quick start commands are also available below in the README; use the demo site for visual examples and downloadable MP4s.

## Performance Videos

- [![titan_xp_4x](assets/titan_xp_4x_thumbnail.png)](assets/titan_xp_4x.mp4) — video of the pipeline running on a TITAN XP; the clip is sped up 4× because tracking runs slower on the Titan XP. (placeholder thumbnail)
- [![realstream_4090_high_res](assets/realstream_4090_high_res_thumbnail.png)](assets/realstream_4090_high_res.mp4) — video of the pipeline running on an RTX 4090 at high resolution; shows promising inference speed improvements. (placeholder thumbnail)

See the Usage section above for quick offline and realtime run commands.

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{foundationpose_multi_object_pipeline,
  author = {Ganesh},
  title = {FoundationPose Multi-Object Pipeline},
  year = {2024},
  url = {https://github.com/Ganesh8888/FoundationFastGluePose.git}
}
```

Please also cite the original works this pipeline builds upon:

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
  author={Tyszkiewicz, Michał and others},
  booktitle={NeurIPS},
  year={2020}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [NVIDIA FoundationPose](https://github.com/NVlabs/FoundationPose) for the pose estimation backbone
- [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM) for efficient segmentation
- [LightGlue](https://github.com/cvg/LightGlue) for feature matching
- The open-source computer vision community

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
