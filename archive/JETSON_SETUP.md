# FoundationFastGluePose — Jetson Migration Guide

## Current Desktop Environment (x86_64, Titan Xp)

| Package | Version |
|---------|---------|
| Python | 3.9 |
| PyTorch | 2.0.0 (CUDA 11.7, cuDNN 8500) |
| torchvision | 0.15.1 |
| pytorch3d | 0.7.3 |
| kornia | 0.7.2 |
| nvdiffrast | 0.3.3 |
| warp-lang | 1.0.2 |
| trimesh | 4.2.2 |
| ultralytics (FastSAM) | 8.3.228 |
| lightglue | 0.0 (local install) |
| opencv-contrib-python | 4.9.0.80 |
| pyrealsense2 | 2.56.5.9235 |
| scipy | 1.13.1 |
| omegaconf | 2.3.0 |
| pillow | 11.3.0 |
| onnx | 1.18.0 |

Exported files:
- `environment_full.yml` — Full conda export (x86_64 only, for reference)
- `requirements_full.txt` — Full pip freeze (for reference)

---

## Jetson Target Recommendations

### Which Jetson?

| Board | GPU Cores | FP16 TFLOPS | RAM | TensorRT | Expected FPS (2 obj) |
|-------|-----------|-------------|-----|----------|---------------------|
| Jetson Nano | 128 (Maxwell) | 0.5 | 4 GiB shared | ❌ too slow | <0.1 — **won't work** |
| Jetson Xavier NX | 384 (Volta) | 21 | 8 GiB shared | ✅ | ~2-3 fps |
| Jetson Orin Nano 8GB | 1024 (Ampere) | 40 | 8 GiB shared | ✅ | ~3-5 fps |
| **Jetson Orin NX 16GB** | 1024 (Ampere) | 100 | 16 GiB shared | ✅ | **~5-8 fps** |
| Jetson AGX Orin 64GB | 2048 (Ampere) | 275 | 64 GiB shared | ✅ | ~10-15 fps |

**Minimum recommended: Jetson Orin NX 16GB** — the 16 GiB shared RAM is needed because
FoundationPose + nvdiffrast + FastSAM together use ~6-8 GiB.

---

## Step-by-Step Setup

### 1. Flash JetPack

Use **JetPack 5.1.2+** (for Orin) or **JetPack 5.1+** (for Xavier NX).
JetPack includes: CUDA 11.4, cuDNN 8.6, TensorRT 8.5, OpenCV 4.5.

```bash
# Verify after flashing
jetson_release        # shows JetPack version
nvcc --version        # CUDA version
dpkg -l | grep tensorrt
```

### 2. Install Miniforge (conda for ARM64)

JetPack does **not** ship conda. Install **Miniforge** (the only conda distro with ARM64 support):

```bash
# Download Miniforge for aarch64
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
# Follow prompts, then restart shell or:
source ~/.bashrc
```

Create and activate the environment:

```bash
# JetPack 5.x ships Python 3.8, JetPack 6.x ships 3.10
# Match the system Python so NVIDIA's pre-built wheels work
conda create -n FoundationFastGluePose python=3.8 -y   # JetPack 5.x
# conda create -n FoundationFastGluePose python=3.10 -y  # JetPack 6.x

conda activate FoundationFastGluePose

# Verify
python --version
which python   # should point to miniforge env
```

> **Why conda?** Isolates our packages from system Python. Also lets us install
> numpy/scipy from conda-forge (faster ARM64 builds with OpenBLAS).

```bash
# Install base scientific packages via conda (faster than pip on ARM64)
conda install -y numpy scipy h5py pyyaml
```

### 3. Install PyTorch (ARM64 wheels from NVIDIA)

**Do NOT use `pip install torch`** — that installs x86 wheels.
Use NVIDIA's pre-built Jetson wheels **inside the conda env**:

```bash
conda activate FoundationFastGluePose

# For JetPack 5.x (CUDA 11.4) — PyTorch 2.0.0
wget https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl
pip install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

# For JetPack 6.x (CUDA 12.2) — PyTorch 2.1+
# Check: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048

# Verify CUDA works
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> **Note:** JetPack 5.x ships Python 3.8, not 3.9. The NVIDIA wheel filename
> includes `cp38` — this must match your conda env Python version.

### 4. Install torchvision (build from source on Jetson)

```bash
git clone --branch v0.15.1 https://github.com/pytorch/vision.git
cd vision
python setup.py install
```

### 5. Problem Packages (require special handling on ARM64)

#### nvdiffrast (CRITICAL — the biggest challenge)
nvdiffrast uses custom CUDA kernels compiled with nvcc. On Jetson:
```bash
cd /path/to/FoundationPose/nvdiffrast
pip install .
# If it fails, you may need to set:
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="7.2"   # Xavier NX (sm_72)
# or
export TORCH_CUDA_ARCH_LIST="8.7"   # Orin (sm_87)
```

#### pytorch3d (build from source)
No ARM64 wheels exist. Build from source:
```bash
git clone --branch v0.7.3 https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
FORCE_CUDA=1 pip install .
# This can take 30-60 minutes on Jetson
```

#### warp-lang
NVIDIA Warp has experimental Jetson support since v0.10+:
```bash
pip install warp-lang==1.0.2
# If no ARM64 wheel: build from source
git clone https://github.com/NVIDIA/warp.git
cd warp && python build_lib.py && pip install .
```

#### pyrealsense2
```bash
# Option A: apt (if available in JetPack repos)
sudo apt install librealsense2-dev python3-pyrealsense2

# Option B: build from source
git clone https://github.com/IntelRealSense/librealsense.git
cd librealsense
mkdir build && cd build
cmake .. -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE=$(which python3)
make -j$(nproc) && sudo make install
```

### 6. Straightforward pip packages (these just work)

```bash
pip install kornia==0.7.2 trimesh==4.2.2 scipy==1.13.1 omegaconf==2.3.0 \
            pillow ultralytics==8.3.228 opencv-contrib-python==4.9.0.80
```

### 7. LightGlue (local install)

```bash
cd /path/to/FoundationPose/LightGlue
pip install -e .
```

---

## Key Differences to Watch Out For

### Memory (CRITICAL)
Jetson uses **shared memory** (CPU and GPU share the same RAM). This means:
- No separate "VRAM" — everything competes for the same pool
- The OS + desktop typically use 1-2 GiB
- FoundationPose model + nvdiffrast context + FastSAM ≈ 6-8 GiB
- **8 GiB boards will be tight**, 16 GiB recommended

Tips to reduce memory on Jetson:
```python
# Use FastSAM-s (small) instead of FastSAM-x
# In test_realstream.py, change:
fastsam_model = FastSAM("weights/FastSAM-s.pt")  # 23MB vs 138MB

# Reduce camera resolution
reader = RealSenseStreamReader(width=320, height=240, fps=30)

# Use only 1 refinement iteration
args.track_refine_iter = 1
```

### Architecture flags
Set the correct CUDA architecture before building any packages:
```bash
# Xavier NX (Volta, sm_72)
export TORCH_CUDA_ARCH_LIST="7.2"

# Orin (Ampere, sm_87)
export TORCH_CUDA_ARCH_LIST="8.7"
```

### TensorRT (available natively on Jetson!)
Unlike the Titan Xp, Jetson has TensorRT pre-installed and works great.
See the **TensorRT Acceleration** section below for the full workflow.

### Power modes
Jetson boards have power modes that affect performance:
```bash
# Check current mode
sudo nvpmodel -q

# Set max performance (e.g., Orin NX)
sudo nvpmodel -m 0          # MAXN (max power)
sudo jetson_clocks           # lock clocks to max frequency
```

### RealSense camera
RealSense D435i works on Jetson but:
- USB3 required (USB2 → much lower depth quality)
- May need kernel patches for some JetPack versions
- Use `rs-enumerate-devices` to verify

---

## TensorRT Acceleration (recommended on Jetson)

NVIDIA provides pre-exported ONNX models for FoundationPose on NGC (TAO Toolkit).
These are the **same weights** as the PyTorch checkpoint, already exported in
**NCHW layout** (native PyTorch) with meaningful output names (`trans`, `rot`, `score_logit`).

**Why TAO models?** There are two NGC sources. We use the TAO version because:

| | Isaac ROS (`nvidia/isaac`) | **TAO (`nvidia/tao`)** ✅ |
|---|---|---|
| Layout | NHWC (needs transpose) | **NCHW (native PyTorch)** |
| Input names | `input1`, `input2` | `inputA`, `inputB` |
| Output names | `output1`, `output2` | **`trans`, `rot`, `score_logit`** |
| Score shape | `(1, B)` awkward | **`(B, 1)` clean** |
| FP16 benchmarks | ❌ warned | ✅ **full benchmark table** |
| License | Apache 2.0 | NVIDIA Open Model License |
| Tested hardware | Orin only | **All: Orin Nano/NX/AGX, T4, A30, A100, H100, L4, L40** |

### 1. Download ONNX models from NGC

```bash
mkdir -p weights/tensorrt

# Refine model (66 MB) — required for tracking
wget -O weights/tensorrt/refiner_net.onnx \
  'https://api.ngc.nvidia.com/v2/models/nvidia/tao/foundationpose/versions/deployable_v1.0/files/refiner_net.onnx'

# Score model (61 MB) — optional (only needed for initial pose estimation, not tracking)
wget -O weights/tensorrt/score_net.onnx \
  'https://api.ngc.nvidia.com/v2/models/nvidia/tao/foundationpose/versions/deployable_v1.0/files/score_net.onnx'
```

### 2. Build TRT engines

**Option A: Python script (uses TRT Python API)**
```bash
# FP32 (safe, works on all GPUs)
python convert_to_tensorrt.py --max_batch 4

# FP16 (faster on Orin/Xavier with Tensor Cores — officially benchmarked by NVIDIA)
python convert_to_tensorrt.py --fp16 --max_batch 4
```

**Option B: trtexec CLI (available on Jetson, sometimes more reliable)**
```bash
# Refine model
/usr/src/tensorrt/bin/trtexec \
  --onnx=weights/tensorrt/refiner_net.onnx \
  --saveEngine=weights/tensorrt/refine_trt_engine.plan \
  --minShapes=inputA:1x6x160x160,inputB:1x6x160x160 \
  --optShapes=inputA:2x6x160x160,inputB:2x6x160x160 \
  --maxShapes=inputA:4x6x160x160,inputB:4x6x160x160

# Score model
/usr/src/tensorrt/bin/trtexec \
  --onnx=weights/tensorrt/score_net.onnx \
  --saveEngine=weights/tensorrt/score_trt_engine.plan \
  --minShapes=inputA:1x6x160x160,inputB:1x6x160x160 \
  --optShapes=inputA:2x6x160x160,inputB:2x6x160x160 \
  --maxShapes=inputA:42x6x160x160,inputB:42x6x160x160

# Add --fp16 for half precision (officially tested on Orin/Xavier)
```

### 3. Verify engine files

After conversion, you should have:
```
weights/tensorrt/
├── refiner_net.onnx           (66 MB, NCHW, from TAO NGC)
├── score_net.onnx             (61 MB, NCHW, from TAO NGC)
├── refine_trt_engine.plan     (built TRT engine, platform-specific)
└── score_trt_engine.plan      (built TRT engine, platform-specific)
```

### 4. How it integrates

The pipeline automatically detects TRT engines on startup:
- `predict_pose_refine.py` looks for `weights/tensorrt/refine_trt_engine.plan`
  (falls back to `refiner.engine` for backward compat, then to PyTorch)
- `trt_runtime.py` passes NCHW tensors directly — zero-cost, no transpose
- If no engine is found or TensorRT import fails, everything falls back
  to standard PyTorch inference

### 5. Official NVIDIA FP16 benchmarks (TAO)

| Device | Refine Latency BS=1 | Refine IPS BS=1 | Score Latency BS=252 | Score IPS BS=252 |
|--------|--------------------:|----------------:|---------------------:|-----------------:|
| Orin Nano 8GB | 4.12 ms | 243 | — | 309 |
| **Orin NX 16GB** | **2.85 ms** | **350** | **564 ms** | **447** |
| Orin AGX 64GB | 1.10 ms | 909 | 210 ms | 1200 |
| Tesla T4 | 5.62 ms | 183 | 1122 ms | 225 |
| A100 | 1.57 ms | 638 | 195 ms | 1290 |
| H100 | 1.16 ms | 879 | 110 ms | 2302 |

> These are **model inference only** — the bottleneck in our pipeline is
> nvdiffrast rendering + crop, not the NN forward pass.

> **⚠️ Engines are platform-specific.** You must rebuild on each target device.
> An engine built on Orin won't work on Xavier (different SM architecture).

---

## Quick Validation Test

After setup, run this to verify everything imports:
```python
python -c "
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
import kornia; print(f'kornia: {kornia.__version__}')
import trimesh; print('trimesh OK')
import nvdiffrast; print('nvdiffrast OK')
import warp; print(f'warp: {warp.__version__}')
import ultralytics; print(f'ultralytics: {ultralytics.__version__}')
import cv2; print(f'opencv: {cv2.__version__}')
import pyrealsense2; print(f'realsense: {pyrealsense2.__version__}')
print('All imports OK!')
"
```

---

## Expected Build Order

1. Flash JetPack
2. Install Miniforge & create conda env `FoundationFastGluePose`
3. Install PyTorch (NVIDIA ARM64 wheel, inside conda env)
4. Build torchvision from source
5. Build pytorch3d from source (~30-60 min)
6. Build nvdiffrast (`pip install ./nvdiffrast`)
7. Install warp-lang
8. `pip install` the easy packages (kornia, trimesh, ultralytics, etc.)
9. Build pyrealsense2
10. Install LightGlue (`pip install -e ./LightGlue`)
11. Run validation test
12. Download TAO ONNX models from NGC (see **TensorRT Acceleration** above)
13. Build TRT engines: `python convert_to_tensorrt.py --fp16 --max_batch 4`
14. Run tracking test and verify TRT engine loads
