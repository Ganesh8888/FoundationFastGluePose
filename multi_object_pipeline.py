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
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image

# LightGlue / SuperPoint
from lightglue import LightGlue, SuperPoint, match_pair, DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image

# FastSAM (Ultralytics wrapper)
from ultralytics import FastSAM
# FastSAM (Ultralytics wrapper) — compatible imports
from ultralytics import FastSAM

try:
    # newer-ish layouts (some versions)
    from ultralytics.models.fastsam import FastSAMPrompt
except Exception:
    # older layouts (many versions)
    from ultralytics.yolo.fastsam import FastSAMPrompt


# FoundationPose / dataset helpers (assumed to be in your repo)
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, draw_posed_3d_box, draw_xyz_axis
from datareader import YcbineoatReader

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
    """Return True if X display is available for cv2.imshow."""
    return os.environ.get("DISPLAY", "") != ""

def safe_imwrite_or_show(out_path: str, img_bgr: np.ndarray, window_name: str = "vis"):
    """If DISPLAY exists, show; otherwise write file."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img_bgr)
    if is_display_available():
        try:
            cv2.imshow(window_name, img_bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            log.warning("cv2.imshow failed even though DISPLAY is set.")
    else:
        log.info(f"Saved visualization to: {out_path}")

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
def fastglue_segment_object(
    img_path,
    ref_img_path,
    save_dir,
    object_name,
    device,
    extractor,
    matcher,
    fastsam_model,
    imgsz=640,
):
    """
    Robust segmentation using LightGlue (bbox from matches) + FastSAM (mask via bbox prompt).
    Works with Ultralytics FastSAM versions where `bboxes=` is NOT a valid argument.

    Returns: absolute path to saved mask (guaranteed to exist).
    Mask is saved as 8-bit PNG (0 or 255).
    """
    os.makedirs(save_dir, exist_ok=True)

    # Pre-compute fallback sizes if we fail early
    fallback_mask_path = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}_empty.png")

    try:
        # -----------------------------
        # 1) Load reference + target images (LightGlue preproc)
        # -----------------------------
        image0 = load_image(ref_img_path)  # reference
        image1 = load_image(img_path)      # target frame

        image1_np_float = image1.permute(1, 2, 0).cpu().numpy()
        image1_np = (image1_np_float * 255).astype(np.uint8)
        H_img, W_img = image1_np.shape[:2]

        # -----------------------------
        # 2) Match features to get a bbox prompt
        # -----------------------------
        feats0, feats1, matches01 = match_pair(
            extractor, matcher, image0.to(device), image1.to(device), device=device
        )

        kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

        # Optional debugging keypoints (safe for headless)
        debug_box_path = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}_box.png")
        try:
            # If you really want keypoint debug, keep these.
            # But avoid cv2.imshow on headless machines.
            show_keypoints(image0, feats0, title="Reference Image Keypoints", debug_box_path=debug_box_path)
            show_keypoints(image1, feats1, title="Scene Image Keypoints", debug_box_path=debug_box_path)
        except Exception:
            log.warning("Keypoint visualization failed (ignored).")

        # Robustify bbox using RANSAC homography inliers
        if len(m_kpts1) > 4:
            src_pts = m_kpts0.detach().cpu().numpy()
            dst_pts = m_kpts1.detach().cpu().numpy()
            H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.0)
            if inlier_mask is not None:
                inlier_mask = inlier_mask.ravel().astype(bool)
                robust_kpts1 = dst_pts[inlier_mask] if inlier_mask.any() else dst_pts
            else:
                robust_kpts1 = dst_pts
        else:
            robust_kpts1 = m_kpts1.detach().cpu().numpy() if isinstance(m_kpts1, torch.Tensor) else np.array([])

        pad = 5
        if robust_kpts1.size > 0:
            x1, y1 = float(robust_kpts1[:, 0].min()), float(robust_kpts1[:, 1].min())
            x2, y2 = float(robust_kpts1[:, 0].max()), float(robust_kpts1[:, 1].max())
            box_prompt = [
                max(int(x1 - pad), 0),
                max(int(y1 - pad), 0),
                min(int(x2 + pad), W_img - 1),
                min(int(y2 + pad), H_img - 1),
            ]

            # Save bbox debug image
            try:
                x1i, y1i, x2i, y2i = map(int, box_prompt)
                img_draw = image1_np.copy()
                cv2.rectangle(img_draw, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
                cv2.imwrite(debug_box_path, cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR))
            except Exception:
                pass
        else:
            log.warning(f"No robust matches for '{object_name}', using full image bbox.")
            box_prompt = [0, 0, W_img - 1, H_img - 1]

        # -----------------------------
        # 3) Run FastSAM (no bboxes arg) + bbox prompt via FastSAMPrompt
        # -----------------------------
        mask_filename = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}.png")

        try:
            img_pil = Image.open(img_path).convert("RGB")

            # IMPORTANT: do NOT pass bboxes=... here (newer ultralytics rejects it)
            results = fastsam_model(
                img_pil,
                device=str(device) if isinstance(device, torch.device) else device,
                imgsz=imgsz,
                retina_masks=True,
                conf=0.75,
                iou=0.9,
            )

            prompt = FastSAMPrompt(img_path, results, device=device)

            # Ultralytics FastSAMPrompt expects list of bboxes: [[x1,y1,x2,y2], ...]
            ann = prompt.box_prompt(bbox=box_prompt)

            # ann is typically a list of HxW masks (bool/0-1). Handle a few possible shapes.
            if ann is None:
                raise RuntimeError("FastSAMPrompt.box_prompt returned None")
            if isinstance(ann, (list, tuple)) and len(ann) == 0:
                raise RuntimeError("FastSAMPrompt.box_prompt returned empty list")

            # Choose the largest mask if multiple returned
            masks = []
            if isinstance(ann, (list, tuple)):
                for m in ann:
                    m_np = np.array(m)
                    if m_np.ndim == 2:
                        masks.append(m_np)
            else:
                m_np = np.array(ann)
                if m_np.ndim == 2:
                    masks = [m_np]
                elif m_np.ndim == 3:
                    masks = [m_np[i] for i in range(m_np.shape[0])]

            if len(masks) == 0:
                raise RuntimeError(f"Unexpected annotation format from box_prompt: type={type(ann)}")

            areas = [float(m.astype(np.uint8).sum()) for m in masks]
            best_idx = int(np.argmax(areas))
            best_mask = masks[best_idx].astype(np.uint8) * 255

            cv2.imwrite(mask_filename, best_mask)
            log.info(f"Saved mask for '{object_name}' -> {mask_filename}")

        except Exception:
            log.exception(f"FastSAM inference/prompt failed for {object_name}; writing empty mask.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.imwrite(mask_filename, empty)
            torch.cuda.empty_cache()
            return mask_filename

        # -----------------------------
        # 4) Cleanup
        # -----------------------------
        try:
            del results
        except Exception:
            pass
        torch.cuda.empty_cache()
        return mask_filename

    except Exception:
        # Hard fallback if anything above crashes before we know image shape
        log.exception(f"Segmentation pipeline crashed for {object_name}; returning empty mask path.")
        try:
            # Try to infer size from image file if possible
            img_pil = Image.open(img_path).convert("RGB")
            H_img, W_img = img_pil.size[1], img_pil.size[0]
        except Exception:
            H_img, W_img = 480, 640

        cv2.imwrite(fallback_mask_path, np.zeros((H_img, W_img), dtype=np.uint8))
        torch.cuda.empty_cache()
        return fallback_mask_path

# -------------------------
# Main
# -------------------------
def main():
    pipeline_start = time.time()
    segmentation_start = time.time()
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser(description="Multi-object FoundationPose registration (robust)")
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=5)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f'{code_dir}/debug')
    parser.add_argument("--fastsam_weights", type=str, default="./weights/FastSAM-x.pt")
    parser.add_argument("--imgsz", type=int, default=640)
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
            'scene_dir': f'{code_dir}/demo_data/kisten',
            'est_refine': 5,
            'imgsz': 640,
            'color': (0, 255, 0)
        },
        'big_klt': {
            'mesh_path': f'{code_dir}/demo_data/kisten/mesh/big_klt.ply',
            'ref_img': f'{code_dir}/data_glue/big_klt.png',
            'scene_dir': f'{code_dir}/demo_data/kisten',
            'est_refine': 5,
            'imgsz': 640,
            'color': (255, 0, 0)
        }
    }

    # ----------------------------------------------------
    # Initialize shared heavyweight models once
    # ----------------------------------------------------
    log.info("Initializing shared models (SuperPoint, LightGlue, FastSAM). This may take a while...")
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
    sample_scene_dir = next(iter(OBJECT_CONFIGS.values()))['scene_dir']
    img_path_frame0 = os.path.join(sample_scene_dir, "rgb", "000011.png")
    mask_save_dir = os.path.join(sample_scene_dir, "masks")
    os.makedirs(mask_save_dir, exist_ok=True)

    # Run segmentation for each object
    mask_paths = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"[SEGMENTATION] Object: {obj_name}")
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

    segmentation_end = time.time()
    log.info(f"Segmentation completed in {segmentation_end - segmentation_start:.3f}s")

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
        reader = YcbineoatReader(video_dir=sample_scene_dir, shorter_side=480, zfar=2.0)#zfar=np.inf, 
        color0 = reader.get_color(0)
        depth0 = reader.get_depth(0)
    except Exception:
        log.exception("Failed to initialize data reader or load frame 0.")
        # safe cleanup and exit
        try:
            del scorer; del refiner; del glctx
        except Exception:
            pass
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
            mesh.vertices = mesh.vertices / 1000.0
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

    # ----------------------------------------------------
    # Run sequential registration for each object
    # ----------------------------------------------------
    reg_start = time.time()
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

    reg_end = time.time()
    log.info(f"Registration completed in {reg_end - reg_start:.3f}s")
    pipeline_end = time.time()
    
    # Copying one estimator for tracking
    tracker = estimators[next(iter(estimators))]
    # Multi-object track simultaneously 
    for i in range(len(reader.color_files)):
        logging.info(f'i:{i}')
        color = reader.get_color(i)
        depth = reader.get_depth(i)
        if i==0:
            continue  # already done registration for frame 0
        else:
            tracker_poses = tracker.track_multi(
                rgb=color, depth=depth, K=reader.K,
                multi_mesh = meshes,
                multi_pose = current_poses,
                model_normals = multi_model_normals,
                iteration=args.track_refine_iter
            )
            # ---- Visualization for multi-object tracking ----
            try:
                vis_img = color.copy()

                for obj_name, pose in tracker_poses.items():
                    if pose is None:
                        continue

                    # Convert pose from canonical origin -> real mesh pose
                    center_pose = pose @ np.linalg.inv(to_origins[obj_name])

                    # Draw 3D bounding box
                    vis_img = draw_posed_3d_box(
                        reader.K,
                        img=vis_img,
                        ob_in_cam=center_pose,
                        bbox=bboxes[obj_name],
                        line_color=OBJECT_CONFIGS[obj_name]['color']
                    )

                    # Draw XYZ axis
                    vis_img = draw_xyz_axis(
                        vis_img,
                        ob_in_cam=center_pose,
                        scale=0.1,
                        K=reader.K,
                        thickness=3,
                        transparency=0,
                        is_input_rgb=True
                    )

                # Save visualized frame
                out_vis_path = os.path.join(debug_dir, "track_vis", f"frame_{i:06d}.png")
                safe_imwrite_or_show(out_vis_path, vis_img[..., ::-1])

            except Exception as e:
                log.exception(f"Visualization failed at frame {i}: {e}")
    
    # ----------------------------------------------------
    # Visualization (Frame 0)
    # ----------------------------------------------------
    #skippin for now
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

    torch.cuda.empty_cache()
    
    log.info(f"Total segmentation time: {segmentation_end - segmentation_start:.3f}s")
    log.info(f"Total registration time: {reg_end - reg_start:.3f}s")
    log.info(f"Full pipeline time: {pipeline_end - pipeline_start:.3f}s")
    log.info("Done.")

if __name__ == "__main__":
    main()
