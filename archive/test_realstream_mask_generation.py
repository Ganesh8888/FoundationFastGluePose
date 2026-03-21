import os
import sys
import time
import argparse
import logging
from pathlib import Path
from contextlib import nullcontext

import cv2
import torch
import numpy as np
from PIL import Image

# LightGlue / SuperPoint
from lightglue import LightGlue, match_pair, DISK, SuperPoint
from lightglue.utils import load_image

# FastSAM (Ultralytics wrapper)
from ultralytics import FastSAM
from datareader import RealSenseStreamReader


# -------------------------
# Logging
# -------------------------
log = logging.getLogger("multi_object_pipeline")
log.setLevel(logging.INFO)
if not log.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    log.addHandler(ch)

# -------------------------
# Debug toggles
# -------------------------
DEBUG_SHOW = False   # keep False to avoid blocking + VRAM staying allocated
DEBUG_SAVE = True


def is_display_available():
    """Return True if X display is available for cv2.imshow."""
    return os.environ.get("DISPLAY", "") != ""


def resize_mask_to_depth(ob_mask, depth):
    """Ensure ob_mask matches depth resolution."""
    if ob_mask.shape != depth.shape:
        ob_mask = cv2.resize(
            ob_mask.astype(np.uint8),
            (depth.shape[1], depth.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
    return ob_mask.astype(bool)


def fastglue_segment_object(
    img_rgb,
    ref_img_path,
    save_dir,
    object_name,
    device,
    extractor,
    matcher,
    fastsam_model,
    imgsz=512,          # lowered default for safety
    conf=0.75,
    iou=0.9,
):
    """
    Robust segmentation using shared extractor/matcher/model.
    Takes the scene image directly as a numpy RGB image (HxWx3 uint8).
    Returns the saved mask path (always).

    Memory-safety:
      - torch.inference_mode()
      - frees GPU tensors early
      - avoids any cv2.waitKey(0) pauses
    """
    os.makedirs(save_dir, exist_ok=True)
    # No img_path anymore -> generate a safe stem from time + object name
    stem = f"live_{int(time.time()*1000)}"
    mask_filename = os.path.join(save_dir, f"{stem}_{object_name}.png")

    try:
        # ---- Validate input ----
        if img_rgb is None:
            raise ValueError("img_rgb is None")
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(f"img_rgb must be HxWx3 RGB, got shape {img_rgb.shape}")
        if img_rgb.dtype != np.uint8:
            # allow float images but convert safely
            img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

        H_img, W_img = img_rgb.shape[:2]

        # ---- Load reference (path-based is fine) ----
        image0 = load_image(ref_img_path)  # torch 3xHxW in [0,1]

        # ---- Scene image: numpy -> torch (3xHxW in [0,1]) ----
        image1 = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        # ---- Matching (DISK + LightGlue) ----
        with torch.inference_mode():
            feats0, feats1, matches01 = match_pair(
                extractor, matcher,
                image0.to(device), image1.to(device),
                device=device
            )

        kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

        # Move only what we need to CPU and free GPU tensors early
        src_pts = m_kpts0.detach().cpu().numpy()
        dst_pts = m_kpts1.detach().cpu().numpy()

        del feats0, feats1, matches01, kpts0, kpts1, matches, m_kpts0, m_kpts1
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- RANSAC bbox prompt ----
        if len(dst_pts) > 4:
            Hm, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.0)
            if inlier_mask is not None:
                robust_kpts1 = dst_pts[inlier_mask.ravel() == 1]
            else:
                robust_kpts1 = dst_pts
        else:
            robust_kpts1 = dst_pts

        if robust_kpts1.shape[0] > 0:
            pad = 5
            x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
            x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
            box_prompt = [
                max(int(x1 - pad), 0), max(int(y1 - pad), 0),
                min(int(x2 + pad), W_img - 1), min(int(y2 + pad), H_img - 1)
            ]
        else:
            log.warning(f"No robust matches for '{object_name}', using full image bbox.")
            box_prompt = [0, 0, W_img - 1, H_img - 1]

        # ---- FastSAM inference (no disk, use PIL from numpy) ----
        pil_img = Image.fromarray(img_rgb)  # RGB
        with torch.inference_mode():
            results = fastsam_model(
                pil_img,
                device=device,
                imgsz=imgsz,
                retina_masks=True,
                conf=conf,
                iou=iou,
                bboxes=[box_prompt],
            )

        if len(results) > 0 and getattr(results[0], "masks", None) is not None:
            masks_np = results[0].masks.data.detach().cpu().numpy()
            if masks_np.shape[0] > 1:
                areas = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1)
                idx = int(np.argmax(areas))
            else:
                idx = 0
            final_mask = (masks_np[idx] * 255).astype(np.uint8)
        else:
            log.warning(f"FastSAM returned no masks for {object_name}; writing empty mask.")
            final_mask = np.zeros((H_img, W_img), dtype=np.uint8)

        # Save mask (so you can use it for registration)
        cv2.imwrite(mask_filename, final_mask)
        log.info(f"Saved mask for '{object_name}' -> {mask_filename}")

        if DEBUG_SHOW and is_display_available():
            cv2.imshow("Final Mask", final_mask)
            cv2.waitKey(1)

        # Cleanup
        del results
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return mask_filename

    except Exception:
        log.exception(f"Segmentation pipeline crashed for {object_name}; saving empty mask.")
        empty = np.zeros((480, 640), dtype=np.uint8)
        cv2.imwrite(mask_filename, empty)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return mask_filename

def main():
    pipeline_start = time.time()
    segmentation_start = time.time()
    code_dir = os.path.dirname(os.path.realpath(__file__))

    parser = argparse.ArgumentParser(description="Mask generation test (robust, GPU-safe)")
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f'{code_dir}/debug')
    parser.add_argument("--fastsam_weights", type=str, default="./weights/FastSAM-x.pt")
    parser.add_argument("--imgsz", type=int, default=512)  # lowered from 640
    args = parser.parse_args()

    debug_dir = args.debug_dir
    os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/masks')

    # GPU setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # Ensure FastSAM weights exist
    FASTSAM_WEIGHTS = args.fastsam_weights
    if not os.path.exists(FASTSAM_WEIGHTS):
        log.error(f"FastSAM weights not found at '{FASTSAM_WEIGHTS}'. Please update path.")
        sys.exit(1)

    # ----------------------------------------------------
    # Define objects
    # ----------------------------------------------------
    OBJECT_CONFIGS = {
        'blue_klt': {
            'mesh_path': f'{code_dir}/demo_data/kisten/mesh/blue_klt.ply',
            'ref_img': f'{code_dir}/data_glue/obj_00004.jpg',
            'scene_dir': f'{code_dir}/demo_data/kisten',
            'est_refine': 5,
            'imgsz': 640,
            'color': (0, 255, 0),
            'obj_id' : 4
        },
        'big_klt': {
            'mesh_path': f'{code_dir}/demo_data/kisten/mesh/big_klt.ply',
            'ref_img': f'{code_dir}/data_glue/big_klt.png',
            'scene_dir': f'{code_dir}/demo_data/kisten',
            'est_refine': 5,
            'imgsz': 640,
            'color': (255, 0, 0),
            'obj_id' : 3
        }
    }


    # ----------------------------------------------------
    # Initialize shared heavyweight models once
    # ----------------------------------------------------
    log.info("Initializing shared models (DISK, LightGlue, FastSAM)...")
    try:
        shared_extractor = DISK(max_num_keypoints=2048).eval().to(device)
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
    # Select a single image path for test (as you had)
    # ----------------------------------------------------
    rs_reader = RealSenseStreamReader()
    rs_reader._force_reset()  # ensure clean start
    color0 = rs_reader.get_color(0)

    mask_save_dir = os.path.join(debug_dir, "masks")
    os.makedirs(mask_save_dir, exist_ok=True)

    # Run segmentation for each object
    mask_paths = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"[SEGMENTATION] Object: {obj_name}")
        mask_path = fastglue_segment_object(
            img_rgb=color0,
            ref_img_path=cfg['ref_img'],
            save_dir=mask_save_dir,
            object_name=obj_name,
            device=device,
            extractor=shared_extractor,
            matcher=shared_matcher,
            fastsam_model=fastsam_model,
            imgsz=cfg.get('imgsz', args.imgsz),
        )
        mask_paths[obj_name] = mask_path

    segmentation_end = time.time()
    log.info(f"Segmentation completed in {segmentation_end - segmentation_start:.3f}s")
    log.info(f"Masks: {mask_paths}")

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
    
    rs_reader.stop()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

if __name__ == '__main__':
    print("--- Starting Mask_generation ---")
    try:
        main()
    except Exception:
        log.exception("Unhandled exception in multi-object pipeline.")
    print("--- Mask_generation Finished ---")