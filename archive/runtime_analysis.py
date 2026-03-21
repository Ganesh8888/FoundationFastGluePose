#!/usr/bin/env python3
"""
test_multi_object_pipeline_profiled.py

Single-file version of your multi-object pipeline with:
- Per-module runtime + memory logging to CSV (wall + CUDA time, GPU alloc/reserved/peak, CPU RSS)
- Tracking repeats per dataset/scene (R runs) while keeping models loaded once (safe for 12GB VRAM)
- Optional visualization saving (kept as part of pipeline, but controllable to avoid overhead)
- Dataset processed freshly per run invocation (you run script once per dataset/scene)

USAGE EXAMPLES
--------------
# MR6D (fresh process)
python test_multi_object_pipeline_profiled.py \
  --dataset_name mr6d --scene_dir /path/to/mr6d_scene \
  --scene_id 1 --im_id 0 --runs 10 --warmup_frames 1 \
  --save_vis 1 --vis_every 1 \
  --profile_csv benchmarks/profile.csv \
  --bop_csv bop_format_output/mr6d_tracking.csv

# DOPOSE (fresh process)
python test_multi_object_pipeline_profiled.py \
  --dataset_name dopose --scene_dir /path/to/dopose_scene \
  --scene_id 1 --im_id 0 --runs 10 --warmup_frames 1 \
  --save_vis 1 --vis_every 1 \
  --profile_csv benchmarks/profile.csv \
  --bop_csv bop_format_output/dopose_tracking.csv

NOTES FOR 12GB VRAM SAFETY
--------------------------
- Keep models initialized once; do not re-init per run_id
- Visualization defaults OFF; enable only when needed
- If close to OOM: reduce --imgsz to 512 and/or --max_kpts to 1024
"""

import os
import sys
import time
import argparse
import logging
import traceback
from pathlib import Path
import csv

import cv2
import torch
import numpy as np
from PIL import Image

# LightGlue
from lightglue import LightGlue, SuperPoint, match_pair, DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image

# FastSAM
from ultralytics import FastSAM

# FoundationPose
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, draw_posed_3d_box, draw_xyz_axis
from datareader import YcbineoatReader

# trimesh / nvdiffrast
import trimesh
import nvdiffrast.torch as dr

from contextlib import contextmanager

import os

import subprocess


# -------------------------
# Logging
# -------------------------
log = logging.getLogger("multi_object_pipeline")
log.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
log.handlers.clear()
log.addHandler(handler)


# -------------------------
# CPU RSS helper (psutil optional)
# -------------------------
def get_cpu_rss_mb() -> float:
    try:
        import psutil  # type: ignore
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / (1024**2)
    except Exception:
        # Fallback: not always available/accurate cross-platform
        try:
            import resource
            # ru_maxrss is KB on Linux, bytes on macOS (we assume Linux here)
            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            return -1.0


# -------------------------
# Profiler to CSV
# -------------------------
class CSVProfiler:
    def __init__(self, out_csv: str, enabled: bool = True):
        self.out_csv = out_csv
        self.enabled = enabled
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.out_csv):
            with open(self.out_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "dataset", "scene_id", "run_id", "im_id", "obj_name", "module",
                    "wall_ms", "cuda_ms",
                    "gpu_alloc_mb", "gpu_reserved_mb", "gpu_peak_mb",
                    "cpu_rss_mb"
                ])

    @contextmanager
    def measure(self, module: str, dataset: str = "", scene_id: int = -1,
                run_id: int = -1, im_id: int = -1, obj_name: str = ""):
        if not self.enabled:
            yield
            return

        cuda_ok = torch.cuda.is_available()

        # Wall-time start
        t0 = time.perf_counter()

        # GPU timers + memory
        if cuda_ok:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()

        try:
            yield
        finally:
            wall_ms = (time.perf_counter() - t0) * 1000.0

            cuda_ms = -1.0
            gpu_alloc = gpu_reserved = gpu_peak = -1.0
            if cuda_ok:
                end_evt.record()
                torch.cuda.synchronize()
                cuda_ms = start_evt.elapsed_time(end_evt)
                gpu_alloc = torch.cuda.memory_allocated() / (1024**2)
                gpu_reserved = torch.cuda.memory_reserved() / (1024**2)
                gpu_peak = torch.cuda.max_memory_allocated() / (1024**2)

            # Process-level GPU memory (matches nvidia-smi)
            #gpu_process_mb = smi_total_used_mb()


            cpu_rss = get_cpu_rss_mb()

            with open(self.out_csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    dataset, int(scene_id), int(run_id), int(im_id), obj_name, module,
                    f"{wall_ms:.3f}", f"{cuda_ms:.3f}",
                    f"{gpu_alloc:.3f}", f"{gpu_reserved:.3f}", f"{gpu_peak:.3f}",
                    f"{cpu_rss:.3f}"
                ])


# -------------------------
# Helper utilities
# -------------------------
def is_display_available():
    """Return True if X display is available for cv2.imshow."""
    return os.environ.get("DISPLAY", "") != ""


def safe_imwrite(out_path: str, img_bgr: np.ndarray):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img_bgr)


def resize_mask_to_depth(ob_mask, depth):
    """Ensure ob_mask matches depth resolution."""
    if ob_mask.shape != depth.shape:
        ob_mask = cv2.resize(
            ob_mask.astype(np.uint8),
            (depth.shape[1], depth.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
    return ob_mask.astype(bool)


# -------------------------
# Segmentation helper (shared models)
# -------------------------
def fastglue_segment_object(img_path, ref_img_path, save_dir, object_name, device,
                            extractor, matcher, fastsam_model, imgsz=640):
    """
    Robust segmentation using shared extractor/matcher/model.
    Returns absolute path to saved mask (guaranteed to exist).
    """
    try:
        image0 = load_image(ref_img_path)   # reference
        image1 = load_image(img_path)       # scene

        image1_np_float = image1.permute(1, 2, 0).cpu().numpy()
        image1_np = (image1_np_float * 255).astype(np.uint8)
        H_img, W_img = image1_np.shape[:2]

        # Matching
        feats0, feats1, matches01 = match_pair(
            extractor, matcher,
            image0.to(device), image1.to(device),
            device=device
        )
        kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

        # RANSAC for robustness
        if len(m_kpts1) > 4:
            src_pts = m_kpts0.cpu().numpy()
            dst_pts = m_kpts1.cpu().numpy()
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.0)
            if mask is not None:
                inlier_mask = mask.ravel() == 1
                robust_kpts1 = dst_pts[inlier_mask]
            else:
                robust_kpts1 = dst_pts
        else:
            robust_kpts1 = m_kpts1.cpu().numpy() if isinstance(m_kpts1, torch.Tensor) else np.array([])

        pad = 5
        if len(robust_kpts1) > 0:
            x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
            x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
            box_prompt = [max(int(x1 - pad), 0), max(int(y1 - pad), 0),
                          min(int(x2 + pad), W_img - 1), min(int(y2 + pad), H_img - 1)]
        else:
            log.warning(f"No robust matches for '{object_name}', using full image bbox.")
            box_prompt = [0, 0, W_img - 1, H_img - 1]

        os.makedirs(save_dir, exist_ok=True)
        mask_filename = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}.png")

        # FastSAM inference
        try:
            results = fastsam_model(
                Image.open(img_path).convert("RGB"),
                device=device, imgsz=imgsz, retina_masks=True,
                conf=0.75, iou=0.9, bboxes=[box_prompt]
            )
        except Exception:
            log.exception(f"FastSAM inference failed for {object_name}; writing empty mask.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.imwrite(mask_filename, empty)
            torch.cuda.empty_cache()
            return mask_filename

        # Save best mask (largest area) or empty
        try:
            if len(results) > 0 and getattr(results[0], "masks", None) is not None:
                masks_np = results[0].masks.data.cpu().numpy()
                if masks_np.shape[0] > 1:
                    areas = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1)
                    idx = int(np.argmax(areas))
                else:
                    idx = 0
                final_mask = (masks_np[idx] * 255).astype(np.uint8)
                cv2.imwrite(mask_filename, final_mask)
            else:
                empty = np.zeros((H_img, W_img), dtype=np.uint8)
                cv2.imwrite(mask_filename, empty)
        except Exception:
            log.exception("Error while saving mask; writing empty mask as fallback.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.imwrite(mask_filename, empty)

        # Cleanup
        if 'results' in locals():
            del results
        torch.cuda.empty_cache()
        return mask_filename

    except Exception:
        log.exception(f"Segmentation pipeline crashed for {object_name}; returning empty mask path.")
        H_img, W_img = 480, 640
        os.makedirs(save_dir, exist_ok=True)
        fallback = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}_empty.png")
        cv2.imwrite(fallback, np.zeros((H_img, W_img), dtype=np.uint8))
        torch.cuda.empty_cache()
        return fallback


def save_bop_results_csv(results, out_csv):
    """
    Save pose results in BOP CSV format.
    results: list of dicts with:
        - scene_id, im_id, obj_id
        - pose (4x4 np.ndarray, meters)
        - score (float)
        - run_time (float, seconds) optional
    """
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])

        for r in results:
            pose = r["pose"]
            R = pose[:3, :3].reshape(-1)
            t = pose[:3, 3] * 1000.0  # m -> mm
            run_time = r.get("run_time", -1.0)

            writer.writerow([
                int(r["scene_id"]),
                int(r["im_id"]),
                int(r["obj_id"]),
                float(r.get("score", 1.0)),
                " ".join(f"{v:.8f}" for v in R),
                " ".join(f"{v:.6f}" for v in t),
                f"{run_time:.4f}"
            ])

    print(f"[BOP] Saved {len(results)} poses to {out_csv}")


# -------------------------
# Main
# -------------------------
def main():
    code_dir = os.path.dirname(os.path.realpath(__file__))

    parser = argparse.ArgumentParser(description="Multi-object FoundationPose registration + tracking with profiling")
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=5)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f"{code_dir}/debug")
    parser.add_argument("--fastsam_weights", type=str, default="./weights/FastSAM-x.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--scene_id", type=int, default=1)
    parser.add_argument("--im_id", type=int, default=0)

    # Profiling & repeats
    parser.add_argument("--dataset_name", type=str, default="unknown_dataset")
    parser.add_argument("--scene_dir", type=str, default=None, help="Path to dataset scene folder (video_dir).")
    parser.add_argument("--runs", type=int, default=1, help="Repeat tracking runs (reset poses to frame0 each run).")
    parser.add_argument("--warmup_frames", type=int, default=1, help="Warmup frames per run (not logged).")
    parser.add_argument("--profile_csv", type=str, default="benchmarks/profile.csv")
    parser.add_argument("--work_dir", type=str, default=f"{code_dir}/runs", help="Writable directory for masks/vis/outputs (avoids writing inside dataset).")

    # VRAM safety knobs
    parser.add_argument("--max_kpts", type=int, default=2048, help="Max keypoints for DISK (reduce if OOM).")

    # Visualization control
    parser.add_argument("--save_vis", type=int, default=0, help="Save tracking visualization images (1) or disable (0).")
    parser.add_argument("--vis_every", type=int, default=1, help="Save every k-th frame if save_vis=1.")
    parser.add_argument("--bop_csv", type=str, default="bop_format_output/dopose_tracking_profiled.csv")

    args = parser.parse_args()

    DATASET = args.dataset_name
    debug = bool(args.debug)
    debug_dir = args.debug_dir

    prof = CSVProfiler(args.profile_csv, enabled=True)

    os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

    # GPU setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

  
    # Ensure FastSAM weights exist
    FASTSAM_WEIGHTS = args.fastsam_weights
    if not os.path.exists(FASTSAM_WEIGHTS):
        log.error(f"FastSAM weights not found at '{FASTSAM_WEIGHTS}'. Please update path.")
        sys.exit(1)

    # ----------------------------------------------------
    # Define objects (EDIT these per dataset OR keep as-is if scene_dir supplies data)
    # ----------------------------------------------------
    OBJECT_CONFIGS = {
        'choco_drink': {
            'mesh_path': f'{code_dir}/demo_data/ycbv/mesh/choco_drink.ply',
            'ref_img': f'{code_dir}/data_glue/choco_drink.jpg',
            'scene_dir': f'{code_dir}/demo_data/ycbv',
            'est_refine': 5,
            'imgsz': 640,
            'color': (0, 255, 0),
            'obj_id' : 1
        },
        'kellogs': {
            'mesh_path': f'{code_dir}/demo_data/ycbv/mesh/kellogs.ply',
            'ref_img': f'{code_dir}/data_glue/kellogs.jpg',
            'scene_dir': f'{code_dir}/demo_data/ycbv',
            'est_refine': 5,
            'imgsz': 640,
            'color': (255, 0, 0),
            'obj_id' : 8
        }
    }

    # If you pass --scene_dir, it overrides all per-object scene_dir assumptions.
    sample_scene_dir = args.scene_dir if args.scene_dir is not None else next(iter(OBJECT_CONFIGS.values()))['scene_dir']

    # Frame0 paths
    img_path_frame0 = os.path.join(sample_scene_dir, "rgb", "000000.jpg")
    run_root = os.path.join(args.work_dir, args.dataset_name, f"scene_{args.scene_id:06d}")
    mask_save_dir = os.path.join(run_root, "masks")
    os.makedirs(mask_save_dir, exist_ok=True)


    # ----------------------------------------------------
    # Initialize shared heavyweight models ONCE (safe for 12GB VRAM)
    # ----------------------------------------------------
    log.info("Initializing shared models (DISK, LightGlue, FastSAM)...")
    with prof.measure("init.lightglue_disk_fastsam", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id):
        try:
            shared_extractor = DISK(max_num_keypoints=args.max_kpts).eval().to(device)
            shared_matcher = LightGlue(features="disk", depth_confidence=0.9, width_confidence=0.95).eval().to(device)
        except Exception:
            log.exception("Failed to initialize LightGlue/DISK.")
            sys.exit(1)

        try:
            fastsam_model = FastSAM(FASTSAM_WEIGHTS)
        except Exception:
            log.exception("Failed to initialize FastSAM model.")
            sys.exit(1)

    # ----------------------------------------------------
    # Segmentation for each object (frame 0)
    # ----------------------------------------------------
    mask_paths = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"[SEGMENTATION] {obj_name}")
        with prof.measure("segmentation", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id, obj_name=obj_name):
            mask_path = fastglue_segment_object(
                img_path=img_path_frame0,
                ref_img_path=cfg['ref_img'],
                save_dir=mask_save_dir,
                object_name=obj_name,
                device=device,
                extractor=shared_extractor,
                matcher=shared_matcher,
                fastsam_model=fastsam_model,
                imgsz=args.imgsz
            )
        mask_paths[obj_name] = mask_path
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------
    # Initialize FoundationPose shared resources
    # ----------------------------------------------------
    log.info("Initializing FoundationPose resources (scorer, refiner, rasterizer ctx)...")
    with prof.measure("init.foundationpose_shared", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id):
        try:
            scorer = ScorePredictor()
            refiner = PoseRefinePredictor()
            glctx = dr.RasterizeCudaContext()
        except Exception:
            log.exception("Failed to initialize FoundationPose shared resources.")
            sys.exit(1)

    # Load scene (frame 0)
    with prof.measure("io.load_frame0", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id):
        try:
            reader = YcbineoatReader(video_dir=sample_scene_dir, shorter_side=480, zfar=np.inf)
            color0 = reader.get_color(0)
            depth0 = reader.get_depth(0)
        except Exception:
            log.exception("Failed to initialize reader or load frame 0.")
            sys.exit(1)

    # Load meshes and create per-object estimators (sharing scorer/refiner/glctx)
    estimators = {}
    meshes = {}
    to_origins = {}
    bboxes = {}
    multi_model_normals = {}

    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"Loading mesh + estimator for {obj_name}")
        with prof.measure("init.object_estimator", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id, obj_name=obj_name):
            try:
                mesh = trimesh.load(cfg['mesh_path'])
                mesh.vertices = mesh.vertices / 1000.0  # mm -> m

                meshes[obj_name] = mesh
                multi_model_normals[obj_name] = mesh.vertex_normals

                to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
                to_origins[obj_name] = to_origin
                bboxes[obj_name] = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

                est = FoundationPose(
                    model_pts=mesh.vertices,
                    model_normals=mesh.vertex_normals,
                    mesh=mesh,
                    scorer=scorer,
                    refiner=refiner,
                    glctx=glctx,
                    debug=debug,
                    debug_dir=debug_dir
                )
                estimators[obj_name] = est
            except Exception:
                log.exception(f"Failed mesh/estimator init for {obj_name}. Skipping object.")
                estimators[obj_name] = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------
    # Registration for each object (frame 0)
    # ----------------------------------------------------
    current_poses = {}
    results = []

    for obj_name, est in estimators.items():
        if est is None:
            current_poses[obj_name] = None
            continue

        log.info(f"[REGISTRATION] {obj_name}")
        with prof.measure("registration.frame0", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id, obj_name=obj_name):
            try:
                mask_path = mask_paths.get(obj_name, None)
                if mask_path is None or not os.path.exists(mask_path):
                    H_img, W_img = color0.shape[:2]
                    ob_mask = np.zeros((H_img, W_img), dtype=bool)
                else:
                    raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    ob_mask = (raw_mask > 128).astype(bool)
                    ob_mask = resize_mask_to_depth(ob_mask, depth0)

                pose = est.register(
                    K=reader.K,
                    rgb=color0,
                    depth=depth0,
                    ob_mask=ob_mask,
                    iteration=OBJECT_CONFIGS[obj_name].get('est_refine', args.est_refine_iter)
                )
                current_poses[obj_name] = pose

                # Add frame0 BOP result
                results.append({
                    "scene_id": args.scene_id,
                    "im_id": args.im_id,
                    "obj_id": OBJECT_CONFIGS[obj_name]["obj_id"],
                    "pose": pose,
                    "score": 1.0
                })
            except Exception:
                log.exception(f"Registration failed for {obj_name}.")
                current_poses[obj_name] = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save initial poses for repeats
    initial_poses = {k: (v.copy() if v is not None else None) for k, v in current_poses.items()}
    start_im_id = args.im_id

    # Choose tracker (your original pattern)
    tracker = estimators[next(iter(estimators))]

    for name, est in list(estimators.items()):
        if est is not tracker:
            del estimators[name]
    torch.cuda.empty_cache()

    # ----------------------------------------------------
    # Tracking with repeats (R runs)
    # ----------------------------------------------------
    for run_id in range(args.runs):
        log.info(f"[TRACKING] run_id={run_id}/{args.runs-1}")

        # Reset poses for this run (stateful tracking, keep it consistent)
        current_poses = {k: (v.copy() if v is not None else None) for k, v in initial_poses.items()}

        for i in range(len(reader.color_files)):
            if i == 0:
                continue

            color = reader.get_color(i)
            depth = reader.get_depth(i)

            # Warmup frames per run (not logged)
            if i <= args.warmup_frames:
                try:
                    tracker_poses = tracker.track_multi(
                        rgb=color, depth=depth, K=reader.K,
                        multi_mesh=meshes,
                        multi_pose=current_poses,
                        model_normals=multi_model_normals,
                        iteration=args.track_refine_iter
                    )
                    current_poses = tracker_poses
                except Exception:
                    log.exception(f"Warmup tracking failed at frame {i}, run {run_id}")
                continue

            # Measured tracking
            with prof.measure("tracking.track_multi", dataset=DATASET, scene_id=args.scene_id, run_id=run_id, im_id=start_im_id + i):
                tracker_poses = tracker.track_multi(
                    rgb=color, depth=depth, K=reader.K,
                    multi_mesh=meshes,
                    multi_pose=current_poses,
                    model_normals=multi_model_normals,
                    iteration=args.track_refine_iter
                )

            current_poses = tracker_poses

            # Append BOP results
            for obj_name, pose in tracker_poses.items():
                if pose is None:
                    continue
                results.append({
                    "scene_id": args.scene_id,
                    "im_id": start_im_id + i,
                    "obj_id": OBJECT_CONFIGS[obj_name]["obj_id"],
                    "pose": pose,
                    "score": 1.0
                })

            # Optional visualization (only for run_id==0 to avoid duplicate images)
            if args.save_vis == 1 and run_id == 0 and (i % max(args.vis_every, 1) == 0):
                try:
                    vis_img = color.copy()
                    for obj_name, pose in tracker_poses.items():
                        if pose is None:
                            continue
                        center_pose = pose @ np.linalg.inv(to_origins[obj_name])
                        vis_img = draw_posed_3d_box(
                            reader.K, img=vis_img, ob_in_cam=center_pose,
                            bbox=bboxes[obj_name], line_color=OBJECT_CONFIGS[obj_name]['color']
                        )
                        vis_img = draw_xyz_axis(
                            vis_img, ob_in_cam=center_pose, scale=0.1, K=reader.K,
                            thickness=3, transparency=0, is_input_rgb=True
                        )
                    out_vis_path = os.path.join(run_root, "track_vis", f"{DATASET}_run{run_id}_frame_{i:06d}.png")
                    safe_imwrite(out_vis_path, vis_img[..., ::-1])
                except Exception as e:
                    log.exception(f"Visualization failed at frame {i}: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ----------------------------------------------------
    # Save BOP CSV
    # ----------------------------------------------------
    with prof.measure("export.bop_csv", dataset=DATASET, scene_id=args.scene_id, run_id=0, im_id=args.im_id):
        save_bop_results_csv(results, out_csv=args.bop_csv)

    # ----------------------------------------------------
    # Cleanup
    # ----------------------------------------------------
    log.info("Cleaning up resources...")
    try:
        del estimators
        del scorer
        del refiner
        del glctx
        del fastsam_model
        del shared_extractor
        del shared_matcher
    except Exception:
        pass

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    

    log.info("Done.")


if __name__ == "__main__":
    main()
