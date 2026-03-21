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
from lightglue import LightGlue, SuperPoint, match_pair,  DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image

# FastSAM (Ultralytics wrapper)
from ultralytics import FastSAM

# -------------------------
# Logging
# -------------------------
log = logging.getLogger("multi_object_pipeline")
log.setLevel(logging.INFO)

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

def visualize_matches(
    img0_rgb: np.ndarray,
    img1_rgb: np.ndarray,
    kpts0: np.ndarray,
    kpts1: np.ndarray,
    inlier_mask=None,
    max_draw=100,
    save_path=None,
    window_name="Feature Matches"
):
    """
    Visualize feature matches between two images.

    img0_rgb, img1_rgb : RGB uint8 images
    kpts0, kpts1       : Nx2 matched keypoints
    inlier_mask        : optional boolean mask (RANSAC inliers)
    """

    # Convert to BGR for OpenCV
    img0 = cv2.cvtColor(img0_rgb, cv2.COLOR_RGB2BGR)
    img1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2BGR)

    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:] = img1

    # Subsample matches for clarity
    idxs = np.arange(len(kpts0))
    if len(idxs) > max_draw:
        idxs = np.random.choice(idxs, max_draw, replace=False)

    for i in idxs:
        pt0 = tuple(map(int, kpts0[i]))
        pt1 = tuple(map(int, kpts1[i] + np.array([w0, 0])))

        if inlier_mask is None:
            color = (255, 0, 0)      # blue = raw match
        else:
            color = (0, 255, 0) if inlier_mask[i] else (0, 0, 255)

        cv2.circle(canvas, pt0, 3, color, -1)
        cv2.circle(canvas, pt1, 3, color, -1)
        cv2.line(canvas, pt0, pt1, color, 1)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, canvas)

    if is_display_available():
        cv2.imshow(window_name, canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return canvas

def visualize_glue_matches(
    img0, img1,
    kpts0, kpts1,
    color=(0, 255, 0),
    radius=3,
    line_thickness=1
):
    """
    img0, img1: uint8 RGB images
    kpts0, kpts1: Nx2 matched keypoints (numpy)
    """

    img0_np = (img0.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img1_np = (img1.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    h0, w0 = img0_np.shape[:2]
    h1, w1 = img1_np.shape[:2]

    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0_np
    canvas[:h1, w0:w0 + w1] = img1_np

    for (x0, y0), (x1, y1) in zip(
        kpts0.cpu().numpy(),
        kpts1.cpu().numpy()
    ):
        p0 = (int(x0), int(y0))
        p1 = (int(x1 + w0), int(y1))

        cv2.circle(canvas, p0, 3, (0, 255, 0), -1)
        cv2.circle(canvas, p1, 3, (0, 255, 0), -1)
        cv2.line(canvas, p0, p1, (0, 255, 0), 1)

    cv2.imshow("LightGlue matches", canvas)
    cv2.waitKey(0)


def show_keypoints(image, feats, title="SuperPoint Keypoints"):
    img = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    kpts = feats["keypoints"].cpu().numpy()

    for x, y in kpts[:2096]:          # draw only first 2096
        cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)

    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def fastglue_segment_object(img_path, ref_img_path, save_dir, object_name, device,
                            extractor, matcher, fastsam_model, imgsz=640):
    """
    Robust segmentation using shared extractor/matcher/model.
    Returns absolute path to saved mask (guaranteed to exist).
    """
    try:
        # Load images via LightGlue helper to ensure consistent preproc
        image0 = load_image(ref_img_path)   # reference
        image1 = load_image(img_path)       # scene image/frame 0

        image1_np_float = image1.permute(1, 2, 0).cpu().numpy()
        image1_np = (image1_np_float * 255).astype(np.uint8)
        H_img, W_img = image1_np.shape[:2]

        # Matching
        feats0, feats1, matches01 = match_pair(extractor, matcher, image0.to(device), image1.to(device), device=device)
        kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

        #show_keypoints(image0, feats0, title="Reference Image Keypoints")
        show_keypoints(image1, feats1, title="Scene Image Keypoints")

        # Convert to numpy
        img0_np = (image0.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img1_np = (image1.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        h0, w0 = img0_np.shape[:2]
        h1, w1 = img1_np.shape[:2]

        canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
        canvas[:h0, :w0] = img0_np
        canvas[:h1, w0:w0 + w1] = img1_np

        for (x0, y0), (x1, y1) in zip(
            m_kpts0.cpu().numpy(),
            m_kpts1.cpu().numpy()
        ):
            p0 = (int(x0), int(y0))
            p1 = (int(x1 + w0), int(y1))

            cv2.circle(canvas, p0, 3, (0, 255, 0), -1)
            cv2.circle(canvas, p1, 3, (0, 255, 0), -1)
            cv2.line(canvas, p0, p1, (0, 255, 0), 3)

        #ligtglue_save_path = '//home/thesis_tracking/Desktop'

        #cv2.imshow("LightGlue matches", canvas)
        #cv2.imwrite(os.path.join(ligtglue_save_path, f"{Path(img_path).stem}_{object_name}_lightglue_matches.png"), canvas)
        #cv2.waitKey(0)
        #cv2.destroyAllWindows()


        pts = m_kpts1.cpu().numpy()

        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        box_prompt = [x1, y1, x2, y2]

        img_draw = image1_np.copy()
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 10)

        #cv2.imshow("Bounding Box Prompt before RANSAC", img_draw)
        #cv2.waitKey(0)
        #cv2.destroyAllWindows()

        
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
            # fallback to raw matches if not enough for homography
            robust_kpts1 = m_kpts1.cpu().numpy() if isinstance(m_kpts1, torch.Tensor) else np.array([])

        pad = 5
        if len(robust_kpts1) > 0:
            x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
            x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
            box_prompt = [max(int(x1 - pad), 0), max(int(y1 - pad), 0),
                          min(int(x2 + pad), W_img - 1), min(int(y2 + pad), H_img - 1)]
            x1, y1, x2, y2 = map(int, box_prompt)
            img_draw = image1_np.copy()
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow("Bounding Box Prompt after RANSAC", img_draw)
            cv2.waitKey(0)
            cv2.destroyAllWindows() 
            #debug_box_path = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}_box.png")
            #cv2.imwrite(debug_box_path, cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR))
        else:
            log.warning(f"No robust matches for '{object_name}', using full image bbox.")
            box_prompt = [0, 0, W_img - 1, H_img - 1]

        

        # FastSAM inference (catch exceptions)
        #os.makedirs(save_dir, exist_ok=True)
        #mask_filename = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}.png")
        try:
            # Use the shared FastSAM model; the model object will handle internal caching.
            results = fastsam_model(Image.open(img_path).convert("RGB"),
                                    device=device, imgsz=imgsz, retina_masks=True,
                                    conf=0.75, iou=0.9, bboxes=[box_prompt])
        except Exception:
            log.exception(f"FastSAM inference failed for {object_name}; writing empty mask.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            #cv2.imwrite(mask_filename, empty)
            torch.cuda.empty_cache()
            return None
            #return mask_filename

        # Save the best mask (largest area) or fallback empty
        try:
            if len(results) > 0 and getattr(results[0], "masks", None) is not None:
                masks_np = results[0].masks.data.cpu().numpy()
                if masks_np.shape[0] > 1:
                    areas = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1)
                    idx = int(np.argmax(areas))
                else:
                    idx = 0
                final_mask = (masks_np[idx] * 255).astype(np.uint8)
                cv2.imshow("Final Mask", final_mask)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                #cv2.imwrite(mask_filename, final_mask)
                #log.info(f"Saved mask for '{object_name}' -> {mask_filename}")
            else:
                log.warning(f"FastSAM returned no masks for {object_name}; writing empty mask.")
                empty = np.zeros((H_img, W_img), dtype=np.uint8)
                #cv2.imwrite(mask_filename, empty)
        except Exception:
            log.exception("Error while saving mask; writing empty mask as fallback.")
            empty = np.zeros((H_img, W_img), dtype=np.uint8)
            #cv2.imwrite(mask_filename, empty)

        # Cleanup local refs
        if 'results' in locals():
            del results
        torch.cuda.empty_cache()
        return None
        #return mask_filename

    except Exception:
        log.exception(f"Segmentation pipeline crashed for {object_name}; returning empty mask path.")
        H_img, W_img = 480, 640
        #os.makedirs(save_dir, exist_ok=True)
        #fallback = os.path.join(save_dir, f"{Path(img_path).stem}_{object_name}_empty.png")
        #cv2.imwrite(fallback, np.zeros((H_img, W_img), dtype=np.uint8))
        #torch.cuda.empty_cache()
        #return fallback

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
    OBJECT_CONFIGS =  {   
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
    log.info("Initializing shared models (DISK, LightGlue, FastSAM). This may take a while...")
    try:
        shared_extractor = DISK(max_num_keypoints=2048).eval().to(device)
        shared_matcher = LightGlue(features="disk", depth_confidence=0.9, width_confidence=0.95).eval().to(device)
    except Exception:
        log.exception("Failed to initialize LightGlue/Superpoint.")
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
    #sample_scene_dir = next(iter(OBJECT_CONFIGS.values()))['scene_dir']
    sample_scene_dir = OBJECT_CONFIGS['big_klt']['scene_dir']
    img_path_frame0 = os.path.join(sample_scene_dir, "rgb", "000011.png")
    #img_path_frame0 = '/home/thesis_tracking/Desktop/DATASET/test_bin/000163/rgb/000000.jpg'
    #img_path_frame0 = '/home/thesis_tracking/Desktop/hopev2/test/000002/rgb/000027.png'
    #img_path_frame0 = '/home/thesis_tracking/FoundationPose/demo_data/ycbv/rgb/000000.jpg'
    #mask_save_dir = os.path.join(sample_scene_dir, "masks")
    #os.makedirs(mask_save_dir, exist_ok=True)

    # Run segmentation for each object
    mask_paths = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        log.info(f"[SEGMENTATION] Object: {obj_name}")
        mask_path = fastglue_segment_object(
            img_path=img_path_frame0,
            ref_img_path=cfg['ref_img'],
            #save_dir=mask_save_dir,
            save_dir=None,  # No need to save masks to disk for this demo; we can keep them in memory if desired.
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


if __name__ == '__main__':
    print("--- Starting Mask_generation ---")
    try:
        main()
    except Exception:
        log.exception("Unhandled exception in multi-object pipeline.")
    print("--- Mask_generation Finished ---")