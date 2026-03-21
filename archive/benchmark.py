import time
import torch
import numpy as np
import cv2
from lightglue import LightGlue, SuperPoint, DISK
from ultralytics import FastSAM

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMGSZ = 640  # Your standard resolution
NUM_ITERS = 50  # How many times to repeat for average

def measure_gpu_time(func, *args, **kwargs):
    """
    Accurate GPU timing wrapper.
    """
    # 1. Warmup (run once to wake up GPU, don't time this)
    with torch.no_grad():
        func(*args, **kwargs)
    torch.cuda.synchronize()

    # 2. Timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    torch.cuda.reset_peak_memory_stats()
    
    timings = []
    print(f"Benchmarking (running {NUM_ITERS} times)...")
    
    for _ in range(NUM_ITERS):
        start_event.record()
        with torch.no_grad():
            func(*args, **kwargs)
        end_event.record()
        torch.cuda.synchronize()  # Wait for GPU to finish
        timings.append(start_event.elapsed_time(end_event))  # Milliseconds
        
    avg_ms = np.mean(timings)
    max_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    return avg_ms, max_mem_mb

# --- 1. Feature Extraction (DISK/SuperPoint) ---
def benchmark_extractor():
    print("\n--- Benchmarking Feature Extraction (DISK) ---")
    # Setup Model
    extractor = DISK(max_num_keypoints=2048).eval().to(DEVICE)
    
    # Fake Input: Random noise image tensor (B, C, H, W)
    dummy_img = torch.randn(1, 3, 480, 640).to(DEVICE)
    
    avg_ms, mem_mb = measure_gpu_time(extractor, {"image": dummy_img})
    
    print(f"DISK Time: {avg_ms:.2f} ms")
    print(f"DISK VRAM: {mem_mb:.2f} MB")

# --- 2. Feature Matching (LightGlue) ---
def benchmark_matching():
    print("\n--- Benchmarking Matching (LightGlue) ---")
    matcher = LightGlue(features="disk").eval().to(DEVICE)
    
    # Fake Input: Two sets of random keypoints
    # LightGlue expects a dict with 'keypoints' and 'descriptors'
    # DISK descriptors are usually 128-dim
    feats0 = {
        "keypoints": torch.randn(1, 2048, 2).to(DEVICE),
        "descriptors": torch.randn(1, 2048, 128).to(DEVICE),
        "image_size": torch.tensor([480, 640]).to(DEVICE)
    }
    feats1 = {
        "keypoints": torch.randn(1, 2048, 2).to(DEVICE),
        "descriptors": torch.randn(1, 2048, 128).to(DEVICE),
        "image_size": torch.tensor([480, 640]).to(DEVICE)
    }
    
    avg_ms, mem_mb = measure_gpu_time(matcher, {"image0": feats0, "image1": feats1})
    
    print(f"LightGlue Time: {avg_ms:.2f} ms")
    print(f"LightGlue VRAM: {mem_mb:.2f} MB")

# --- 3. Segmentation (FastSAM) ---
def benchmark_fastsam():
    print("\n--- Benchmarking Segmentation (FastSAM) ---")
    # Load Model (Ensure you have the path right)
    model = FastSAM("./weights/FastSAM-x.pt") # UPDATE THIS PATH IF NEEDED
    
    # FastSAM usually takes a file path or a numpy array
    # Let's create a fake numpy image (H, W, C)
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # We define a wrapper because FastSAM methods are complex
    def fastsam_forward(img):
        # Emulate the call you use in your pipeline
        model(img, device=DEVICE, retina_masks=True, imgsz=IMGSZ, conf=0.4, iou=0.9)

    avg_ms, mem_mb = measure_gpu_time(fastsam_forward, fake_img)
    
    print(f"FastSAM Time: {avg_ms:.2f} ms")
    print(f"FastSAM VRAM: {mem_mb:.2f} MB")

if __name__ == "__main__":
    print(f"Starting Benchmark on {DEVICE}...")
    
    try:
        benchmark_extractor()
    except Exception as e:
        print(f"Extractor failed: {e}")

    try:
        benchmark_matching()
    except Exception as e:
        print(f"Matching failed: {e}")
        
    try:
        benchmark_fastsam()
    except Exception as e:
        print(f"FastSAM failed: {e}")