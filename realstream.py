#!/usr/bin/env python3
"""
multi_object_pipeline.py

Robust multi-object registration pipeline using LightGlue + FastSAM for
segmentation and FoundationPose for 6D pose registration.

Key features:
- Shared initializations for LightGlue/SuperPoint/FastSAM to avoid repeated loads
- Safe try/except around heavy operations
- Guaranteed mask outputs (empty mask fallback)
- GPU cache cleanup and controlled deletion of heavy references
- Avoid cv2.imshow on headless servers (writes visualization to disk)
- Basic timing and logging
"""

import os
import sys
import time
import argparse
import logging
import traceback
import threading
import queue
from pathlib import Path

import csv
import cv2
import torch
import numpy as np
from PIL import Image

# LightGlue / SuperPoint
from lightglue import LightGlue, SuperPoint, match_pair, DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image

# FastSAM (Ultralytics wrapper)
from ultralytics import FastSAM

# FoundationPose / dataset helpers (assumed to be in your repo)
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, draw_posed_3d_box, draw_xyz_axis
from datareader import RealSenseStreamReader

# trimesh / nvdiffrast
import trimesh
import nvdiffrast.torch as dr

# -------------------------
# Logging
# -------------------------
log = logging.getLogger("multi_object_pipeline")
log.setLevel(logging.INFO)
# -------------------------
# Helper utilities
# -------------------------
def is_display_available():
    """Return True if an interactive Linux display session is likely available."""
    return bool(os.environ.get("DISPLAY", "") or os.environ.get("WAYLAND_DISPLAY", ""))


class AsyncVideoWriter:
    """Write frames in a background thread so tracking/display loop stays responsive."""

    def __init__(self, writer: cv2.VideoWriter, max_queue: int = 180):
        self.writer = writer
        self.queue = queue.Queue(maxsize=max_queue)
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, copies: int = 1):
        copies = max(int(copies), 1)
        for _ in range(copies):
            if not self._running:
                return
            frame_copy = frame.copy()
            try:
                self.queue.put_nowait(frame_copy)
            except queue.Full:
                try:
                    _ = self.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(frame_copy)
                except queue.Full:
                    pass

    def _run(self):
        while self._running or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self.writer.write(frame)

    def close(self):
        self._running = False
        try:
            self._thread.join(timeout=2.0)
        except Exception:
            pass
        self.writer.release()

def safe_imwrite_or_show(out_path: str, img_bgr: np.ndarray, window_name: str = "vis"):
    """If DISPLAY exists, show; otherwise write file."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img_bgr)
    try:
        cv2.imshow(window_name, img_bgr)
        cv2.waitKey(1)
        cv2.destroyAllWindows()
    except Exception:
        log.warning("cv2.imshow failed even though DISPLAY is set.")

def resize_mask_to_depth(ob_mask, depth):
    """Ensure ob_mask matches depth resolution."""
    if ob_mask.shape != depth.shape:
        ob_mask = cv2.resize(
            ob_mask.astype(np.uint8),
            (depth.shape[1], depth.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
    return ob_mask.astype(bool)

def show_keypoints(image, feats, title="SuperPoint Keypoints", debug_box_path=None):
    img = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    kpts = feats["keypoints"].cpu().numpy()

    for x, y in kpts[:2096]:          # draw only first 2096
        cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)
    if debug_box_path is not None:
        box_img = img.copy()
        cv2.imwrite(debug_box_path.replace(".png", "_keypoints.png"), box_img)
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# -------------------------
# Segmentation helper (uses shared models)
# -------------------------
def fastglue_segment_object(img_rgb, img_stem, ref_img_path, save_dir, object_name, device,
                            extractor, matcher, fastsam_model, imgsz=640):
    """
    Robust segmentation using shared extractor/matcher/model.

    This variant accepts the scene image directly in-memory as a numpy RGB image
    (HxWx3, uint8), while keeping the original mask saving logic:
        {save_dir}/{img_stem}_{object_name}.png

    Returns absolute path to saved mask (guaranteed to exist).
    """
    try:
        if img_rgb is None:
            raise ValueError("img_rgb is None")
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(f"img_rgb must be HxWx3 RGB, got shape {img_rgb.shape}")
        if img_rgb.dtype != np.uint8:
            img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

        H_img, W_img = img_rgb.shape[:2]

        # Load reference image via LightGlue helper to ensure consistent preproc
        image0 = load_image(ref_img_path)   # reference (torch 3xHxW in [0,1])

        # Scene image: numpy -> torch tensor (3xHxW, float in [0,1])
        image1 = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        # Matching (inference only)
        with torch.inference_mode():
            feats0, feats1, matches01 = match_pair(
                extractor, matcher,
                image0.to(device), image1.to(device),
                device=device
            )

        kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

        debug_box_path = os.path.join(save_dir, f"{img_stem}_{object_name}_box.png")

        # RANSAC for robustness
        if len(m_kpts1) > 4:
            src_pts = m_kpts0.detach().cpu().numpy()
            dst_pts = m_kpts1.detach().cpu().numpy()
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.0)
            if mask is not None:
                inlier_mask = mask.ravel() == 1
                robust_kpts1 = dst_pts[inlier_mask]
            else:
                robust_kpts1 = dst_pts
        else:
            robust_kpts1 = m_kpts1.detach().cpu().numpy() if isinstance(m_kpts1, torch.Tensor) else np.array([])

        pad = 5
        if len(robust_kpts1) > 0:
            x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
            x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
            box_prompt = [max(int(x1 - pad), 0), max(int(y1 - pad), 0),
                          min(int(x2 + pad), W_img - 1), min(int(y2 + pad), H_img - 1)]
            x1, y1, x2, y2 = map(int, box_prompt)
            img_draw = img_rgb.copy()
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(debug_box_path, cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR))
        else:
            log.warning(f"No robust matches for '{object_name}', using full image bbox.")
            box_prompt = [0, 0, W_img - 1, H_img - 1]

        # FastSAM inference (catch exceptions)
        os.makedirs(save_dir, exist_ok=True)
        mask_filename = os.path.join(save_dir, f"{img_stem}_{object_name}.png")
        try:
            results = fastsam_model(
                Image.fromarray(img_rgb),
                device=device, imgsz=imgsz, retina_masks=True,
                conf=0.75, iou=0.9, bboxes=[box_prompt]
            )
        except Exception:
            log.exception(f"FastSAM inference failed for {object_name}; writing empty mask.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.imwrite(mask_filename, empty)
            torch.cuda.empty_cache()
            return mask_filename

        # Save the best mask (largest area) or fallback empty
        try:
            if len(results) > 0 and getattr(results[0], "masks", None) is not None:
                masks_np = results[0].masks.data.detach().cpu().numpy()
                if masks_np.shape[0] > 1:
                    areas = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1)
                    idx = int(np.argmax(areas))
                else:
                    idx = 0
                final_mask = (masks_np[idx] * 255).astype(np.uint8)
                cv2.imwrite(mask_filename, final_mask)
                log.info(f"Saved mask for '{object_name}' -> {mask_filename}")
            else:
                log.warning(f"FastSAM returned no masks for {object_name}; writing empty mask.")
                empty = np.zeros((H_img, W_img), dtype=np.uint8)
                cv2.imwrite(mask_filename, empty)
        except Exception:
            log.exception("Error while saving mask; writing empty mask as fallback.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.imwrite(mask_filename, empty)

        # Cleanup local refs
        if 'results' in locals():
            del results
        torch.cuda.empty_cache()
        return mask_filename

    except Exception:
        log.exception(f"Segmentation pipeline crashed for {object_name}; returning empty mask path.")
        H_img, W_img = img_rgb.shape[:2] if img_rgb is not None and hasattr(img_rgb, "shape") else (480, 640)
        os.makedirs(save_dir, exist_ok=True)
        fallback = os.path.join(save_dir, f"{img_stem}_{object_name}_empty.png")
        cv2.imwrite(fallback, np.zeros((H_img, W_img), dtype=np.uint8))
        torch.cuda.empty_cache()
        return fallback

# -------------------------
# Main
# -------------------------
def main():
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser(description="Multi-object FoundationPose registration (robust)")
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f'{code_dir}/debug')
    parser.add_argument("--fastsam_weights", type=str, default="./weights/FastSAM-x.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--scene_id", type=int, default=1, help="Scene ID for the dataset")
    parser.add_argument("--im_id", type=int, default=27, help="Image ID for the dataset")
    parser.add_argument("--draw_overlays", type=int, default=1, help="Draw 3D box/axes overlays (1=yes, 0=no)")
    parser.add_argument("--draw_fps_text", type=int, default=0, help="Draw FPS text overlay (1=yes, 0=no)")
    args = parser.parse_args()

    debug = bool(args.debug)
    debug_dir = args.debug_dir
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
    # Define objects (user should edit these paths)
    # ----------------------------------------------------

    OBJECT_CONFIGS = {
        'blue_klt': {
            'mesh_path': f'{code_dir}/demo_data/kisten/mesh/blue_klt.ply',
            'ref_img': f'{code_dir}/data_glue/blue_klt.png',
            'scene_dir': f'{code_dir}/demo_data/realstream',
            'est_refine': 5,
            'imgsz': 640,
            'color': (0, 255, 0),
            'obj_id' : 4
        },
        
        'big_klt': {
            'mesh_path': f'{code_dir}/demo_data/kisten/mesh/big_klt.ply',
            'ref_img': f'{code_dir}/data_glue/big_klt.png',
            'scene_dir': f'{code_dir}/demo_data/realstream',
            'est_refine': 5,
            'imgsz': 640,
            'color': (255, 0, 0),
            'obj_id' : 3
        }
    }
    
    # ----------------------------------------------------
    # Initialize shared heavyweight models once
    # ----------------------------------------------------
    log.info("Initializing shared models (DISK, LightGlue, FastSAM). This may take a while...")
    try:
        #shared_extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
        #shared_matcher = LightGlue(features="superpoint", depth_confidence=0.9, width_confidence=0.95).eval().to(device)
        shared_extractor = DISK(max_num_keypoints=2048).eval().to(device)
        shared_matcher = LightGlue(features="disk", depth_confidence=0.9, width_confidence=0.95).eval().to(device)
    except Exception:
        log.exception("Failed to initialize LightGlue/SuperPoint.")
        sys.exit(1)

    try:
        fastsam_model = FastSAM(FASTSAM_WEIGHTS)
    except Exception:
        log.exception("Failed to initialize FastSAM model.")
        sys.exit(1)
    
    # ----------------------------------------------------
    # Start pipeline timing
    # ----------------------------------------------------


    # Determine frame0 path from one object's scene_dir (assumes they share same dataset)
    # Determine frame0 path from one object's scene_dir (assumes they share same dataset)
    sample_scene_dir = next(iter(OBJECT_CONFIGS.values()))['scene_dir']
    reader = RealSenseStreamReader(
            width=640, height=480, fps=60,
            shorter_side=480,   # keep your FoundationPose setting
            zfar=3.0,           # your choice
            enable_filters=True
        )
    reader._force_reset()  # ensure clean start
    img_rgb = reader.get_color(0)
    
    
    mask_save_dir = os.path.join(sample_scene_dir, "masks")
    os.makedirs(mask_save_dir, exist_ok=True)

    # Load frame0 once (RGB) and reuse for all objects
    img_stem = '000000'  # or format based on your dataset

    # Run segmentation for each object
    mask_paths = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"[SEGMENTATION] Object: {obj_name}")
        mask_path = fastglue_segment_object(
            img_rgb=img_rgb,
            img_stem=img_stem,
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
    
    # ----------------------------------------------------
    # Initialize FoundationPose estimators
    # ----------------------------------------------------
    try:
        log.info("Initializing FoundationPose resources (scorer, refiner, rasterizer context).")
        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
    except Exception:
        log.exception("Failed to initialize FoundationPose shared resources.")
        # cleanup and exit
        try:
            del fastsam_model
            del shared_extractor
            del shared_matcher
            torch.cuda.empty_cache()
        except Exception:
            pass
        sys.exit(1)

    # Load scene (frame 0)
    try:
        color0 = reader.get_color()
        depth0 = reader.get_depth()
    except Exception:
        log.exception("Failed to initialize data reader or load frame 0.")
        sys.exit(1)

    # Load meshes and create per-object estimator (sharing scorer/refiner/glctx)
    estimators = {}
    meshes = {}
    to_origins = {}
    bboxes = {}
    multi_model_normals = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        try:
            log.info(f"Loading mesh for {obj_name}: {cfg['mesh_path']}")
            mesh = trimesh.load(cfg['mesh_path'])
            # optional: ensure it has normals
            if not hasattr(mesh, "vertex_normals") or mesh.vertex_normals is None:
                mesh.vertex_normals = mesh.vertex_normals  # trigger compute if lazy
            # convert mm->m if needed

            #mesh.vertices = mesh.vertices / 1000.0 
            mesh.apply_scale(0.001)  # convert mm to m (adjust if your meshes are in a different unit)
            meshes[obj_name] = mesh
            multi_model_normals[obj_name] = mesh.vertex_normals
            to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
            to_origins[obj_name] = to_origin
            bboxes[obj_name] = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

            est = FoundationPose(
                model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                scorer=scorer, refiner=refiner, glctx=glctx, debug=debug, debug_dir=debug_dir
            )
            estimators[obj_name] = est
            log.info(f"Estimator initialized for {obj_name}")
        except Exception:
            log.exception(f"Failed loading mesh or creating estimator for {obj_name}. Removing object from pipeline.")
            # Mark with None to skip later
            estimators[obj_name] = None
    '''
    # For testing, use pre-segmented masks from demo_data
    mask_paths = {
        'blue_klt': f'{code_dir}/demo_data/kisten/masks/ground_truth/000011_blue_klt.png',
        'big_klt': f'{code_dir}/demo_data/kisten/masks/ground_truth/000011_big_klt.png'
    }

    mask_paths = {
        'choco_drink': f'{code_dir}/demo_data/ycbv/masks/ground_truth/000000_choco_drink.png',
        'kellogs': f'{code_dir}/demo_data/ycbv/masks/ground_truth/000000_kellogs.png'
    }
    '''
    # ----------------------------------------------------
    # Run sequential registration for each object
    # ----------------------------------------------------
    current_poses = {}
    for obj_name, est in estimators.items():
        if est is None:
            log.warning(f"Skipping {obj_name} (estimator not available).")
            continue

        log.info(f"[REGISTRATION] Estimating pose for {obj_name} ...")
        try:
            mask_path = mask_paths.get(obj_name, None)
            if mask_path is None or not os.path.exists(mask_path):
                log.warning(f"Mask for {obj_name} missing; using empty mask.")
                H_img, W_img = color0.shape[:2]
                ob_mask = np.zeros((H_img, W_img), dtype=bool)
            else:
                raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                ob_mask = (raw_mask > 128).astype(bool)
                # <<< FIX: Resize mask to depth resolution to avoid broadcast error >>>
                ob_mask = resize_mask_to_depth(ob_mask, depth0)


            # register; catch errors in estimator
            #print(reader.K.dtype)
            #print('mesh', mesh.vertices.dtype)
            pose = est.register(
                K=reader.K, rgb=color0, depth=depth0, ob_mask=ob_mask,
                iteration=OBJECT_CONFIGS[obj_name].get('est_refine', args.est_refine_iter)
            )
            
            current_poses[obj_name] = pose
            log.info(f"Pose registered for {obj_name}")
        except Exception:
            log.exception(f"Registration failed for {obj_name}. Saving no-pose.")
            current_poses[obj_name] = None
        finally:
            # critical: free any temporary GPU memory that may linger per-estimator iteration
            torch.cuda.empty_cache()
    '''
    try:
        vis_img = color0.copy()
        for obj_name, pose in current_poses.items():
            if pose is None:
                continue
            
            center_pose = pose @ np.linalg.inv(to_origins[obj_name])
            vis_img = draw_posed_3d_box(reader.K, img=vis_img, ob_in_cam=center_pose, bbox=bboxes[obj_name], line_color=OBJECT_CONFIGS[obj_name]['color'])
            vis_img = draw_xyz_axis(vis_img, ob_in_cam=center_pose, scale=0.1, K=reader.K, thickness=3, transparency=0, is_input_rgb=True)
        out_vis_path = os.path.join(debug_dir, "track_vis", "frame0_vis.png")
        safe_imwrite_or_show(out_vis_path, vis_img[..., ::-1], "Multi-Object Registration (Frame 0)")

    except Exception:
        log.exception("Visualization failed; skipping.")
    '''

    # Copying one estimator for tracking
    tracker = estimators[next(iter(estimators))]
    # Multi-object track simultaneously 

    log.info("Video writing disabled: streaming display only.")

    # Suppress verbose per-frame logging from the refiner/estimater during tracking
    # (dozens of logging.info calls per frame kill performance via stdout flush)
    logging.getLogger().setLevel(logging.WARNING)

    # Enable cuDNN autotuner for faster convolutions during tracking
    # (set_seed() sets benchmark=False and deterministic=True — we don't need that for inference)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    i = 1
    t_loop_start = time.time()
    t_prev_frame = t_loop_start         # wall-clock of previous frame
    draw_overlays = bool(args.draw_overlays)
    draw_fps_text = bool(args.draw_fps_text)
    last_no_frame_log_t = 0.0
    last_vis_error_log_t = 0.0
    display_enabled = is_display_available()
    if not display_enabled:
        log.warning("No GUI display session detected (DISPLAY/WAYLAND_DISPLAY missing). Running without live window.")
    else:
        cv2.namedWindow("Multi-object Tracking", cv2.WINDOW_NORMAL)
    while True:
        t0 = time.time()
        # Only process when a new camera frame is available.
        # This avoids repeatedly tracking the same cached frame.
        if hasattr(reader, "is_new_frame") and not reader.is_new_frame():
            if display_enabled:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
            continue

        # Single non-blocking read — the background thread keeps the cache fresh
        color, depth = reader.get_color_depth()
        if color is None or depth is None:
            now = time.time()
            if now - last_no_frame_log_t > 2.0:
                log.warning("No frame from RealSense; retrying...")
                last_no_frame_log_t = now
            continue
        
        t_track = time.time()
        tracker_poses = tracker.track_multi(
            rgb=color, depth=depth, K=reader.K,
            multi_mesh=meshes,
            multi_pose=current_poses,
            model_normals=multi_model_normals,
            iteration=args.track_refine_iter
        )
        current_poses = tracker_poses
        t_track_end = time.time()

        # ---- Visualization for multi-object tracking ----
        vis_img = color.copy()
        if draw_overlays:
            try:
                for obj_name, pose in tracker_poses.items():
                    if pose is None:
                        continue

                    center_pose = pose @ np.linalg.inv(to_origins[obj_name])
                    vis_img = draw_posed_3d_box(reader.K, img=vis_img, ob_in_cam=center_pose,
                                                bbox=bboxes[obj_name], line_color=OBJECT_CONFIGS[obj_name]['color'])
                    vis_img = draw_xyz_axis(vis_img, ob_in_cam=center_pose, scale=0.1, K=reader.K,
                                            thickness=3, transparency=0, is_input_rgb=True)

            except Exception as e:
                now = time.time()
                if now - last_vis_error_log_t > 2.0:
                    log.warning(f"Visualization failed (throttled): {e}")
                    last_vis_error_log_t = now

        t_vis_end = time.time()

        # Measure actual loop time
        t_now = time.time()
        dt = t_now - t_prev_frame
        t_prev_frame = t_now
        loop_fps = 1.0 / max(dt, 1e-6)
        track_ms = (t_track_end - t_track) * 1000
        vis_ms = (t_vis_end - t_track_end) * 1000

        # FPS overlay with timing breakdown
        if draw_fps_text:
            cv2.putText(vis_img, f"FPS: {loop_fps:.1f}  track:{track_ms:.0f}ms  vis:{vis_ms:.0f}ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display (quit on key)
        if display_enabled:
            try:
                cv2.imshow("Multi-object Tracking", vis_img)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
            except Exception as e:
                log.warning(f"cv2.imshow failed this frame: {e}")
        i += 1

    # --- Release video writer & camera ---
    logging.getLogger().setLevel(logging.INFO)   # restore logging
    total_time = time.time() - t_loop_start
    avg_fps = i / max(total_time, 1e-6)
    reader.stop()
    cv2.destroyAllWindows()
    log.info(f"Tracking finished: {i} iterations in {total_time:.1f}s  (avg {avg_fps:.1f} fps)")

    # ----------------------------------------------------
    # Visualization (Frame 0)
    # ----------------------------------------------------
    #skippin for now


    #save_bop_results_csv(
    #    results,
     #   out_csv="bop_format_output/mr6d_test2_zivid_ciatronic.csv"
    #)

    # ----------------------------------------------------
    # Final cleanup
    # ----------------------------------------------------
    log.info("Cleaning up resources...")

    try:
        # delete estimators mapping (lets Python garbage collect them)
        del estimators
    except Exception:
        pass

    try:
        del scorer
        del refiner
    except Exception:
        pass

    try:
        # explicitly delete the rasterizer context (nvdiffrast)
        del glctx
    except Exception:
        pass

    # shared segmentation resources
    try:
        del fastsam_model
        del shared_extractor
        del shared_matcher
    except Exception:
        pass

if __name__ == "__main__":
    main()
