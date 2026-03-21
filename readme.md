# FoundationPose Multi-Object Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A lightweight, modular pipeline for **multi-object 6D pose estimation** using state-of-the-art computer vision methods. This implementation combines object segmentation, feature matching, and pose estimation into a unified framework suitable for both research and real-world applications.

![Pipeline Overview](docs/assets/pipeline_overview.png)

## Project Overview

This project implements a robust multi-object 6D pose estimation pipeline that leverages:

- **[FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)**: Fast Segment Anything Model for efficient instance segmentation
- **[DISK](https://github.com/cvlab-epfl/disk) + [LightGlue](https://github.com/cvg/LightGlue)**: Robust local feature extraction and matching for object localization
- **[FoundationPose](https://github.com/NVlabs/FoundationPose)**: NVIDIA's foundation model for 6D object pose estimation and tracking

### Key Features

- **Multi-object support**: Simultaneously track multiple objects in a scene
- **Modular architecture**: Easy to swap components (segmentation, matching, pose estimation)
- **Real-time capable**: Optimized for live camera streams (tested on RTX 4090)
- **Configurable pipeline**: YAML-based configuration for easy experimentation
- **Robust matching**: RANSAC-based outlier filtering for reliable object detection

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Input (RGB-D Frame)                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Feature Matching (DISK + LightGlue)                      │
│  • Extract keypoints from reference images                                  │
│  • Match to scene keypoints                                                 │
│  • RANSAC filtering for robust bbox estimation                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Segmentation (FastSAM)                                 │
│  • Segment scene using bounding box prompts                                 │
│  • Generate instance masks for each object                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   Pose Estimation (FoundationPose)                          │
│  • Initial pose registration using masks + depth                            │
│  • Iterative refinement for precise 6DoF pose                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Multi-Object Tracking                                  │
│  • Temporal tracking across frames                                          │
│  • Efficient batch processing for multiple objects                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Output (6D Poses + Visualization)                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- RealSense SDK (for real-time camera support)

### Option 1: Conda Environment (Recommended)

```bash
# Clone the repository
git clone https://github.com/Ganesh8888/foundationpose-multi-object-pipeline.git
cd foundationpose-multi-object-pipeline

# Create conda environment
conda env create -f environment.yml
conda activate fp-pipeline

# Install additional dependencies
pip install -r requirements.txt
```

### Option 2: Pip Installation

```bash
# Clone the repository
git clone https://github.com/Ganesh8888/foundationpose-multi-object-pipeline.git
cd foundationpose-multi-object-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download Pretrained Models

```bash
# Download FastSAM, DISK, LightGlue, and FoundationPose weights
bash models/download_models.sh
```

## Usage

### Configuration

Edit `configs/pipeline_config.yaml` to configure:

- Object definitions (mesh paths, reference images)
- Model settings (confidence thresholds, refinement iterations)
- Camera parameters
- Output settings

### Offline Inference

Process a sequence of images with pre-recorded RGB-D data:

```bash
python scripts/run_inference.py \
    --config configs/pipeline_config.yaml \
    --input_dir path/to/rgb_d_sequence \
    --output_dir results/
```

### Real-time Camera Pose Estimation

Stream from an Intel RealSense camera for live 6D pose estimation:

```bash
python scripts/run_realtime.py \
    --config configs/pipeline_config.yaml \
    --visualize
```

### Example Commands

```bash
# Run on demo data with visualization
python scripts/run_inference.py \
    --config configs/pipeline_config.yaml \
    --input_dir examples/sample_images \
    --output_dir results/demo \
    --visualize

# Real-time with specific objects
python scripts/run_realtime.py \
    --config configs/pipeline_config.yaml \
    --objects blue_klt,big_klt \
    --save_poses
```

## Example Results

### Multi-Object Tracking Visualization

| Input Frame | Detected Objects | 6D Pose Overlay |
|-------------|------------------|-----------------|
| ![Input](examples/sample_results/input_frame.png) | ![Masks](examples/sample_results/detected_masks.png) | ![Pose](examples/sample_results/pose_overlay.png) |

### Output Format

Pose estimates are saved in a structured JSON format:

```json
{
  "frame_id": 0,
  "timestamp": 1234567890.123,
  "objects": {
    "blue_klt": {
      "pose": [[r11, r12, r13, tx],
               [r21, r22, r23, ty],
               [r31, r32, r33, tz],
               [0, 0, 0, 1]],
      "confidence": 0.95
    }
  }
}
```

## Repository Structure

```
foundationpose-multi-object-pipeline/
│
├── README.md                 # Project documentation
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── environment.yml           # Conda environment specification
│
├── configs/
│   └── pipeline_config.yaml  # Pipeline configuration
│
├── src/
│   ├── __init__.py
│   ├── segmentation.py       # FastSAM segmentation module
│   ├── feature_matching.py   # DISK + LightGlue matching
│   ├── pose_estimation.py    # FoundationPose wrapper
│   ├── tracking.py           # Multi-object tracking
│   └── pipeline.py           # Main pipeline integration
│
├── scripts/
│   ├── run_inference.py      # Offline inference script
│   └── run_realtime.py       # Real-time estimation
│
├── examples/
│   ├── sample_images/        # Demo input images
│   └── sample_results/       # Expected output examples
│
├── models/
│   └── download_models.sh    # Model download script
│
├── results/                  # Output directory
│
└── docs/
    └── pipeline_overview.md  # Technical documentation
```

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{foundationpose_multi_object_pipeline,
  author = {Ganesh},
  title = {FoundationPose Multi-Object Pipeline},
  year = {2024},
  url = {https://github.com/Ganesh8888/foundationpose-multi-object-pipeline}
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
