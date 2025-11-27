import os
import cv2
import torch
import numpy as np
import time
from PIL import Image
from lightglue import LightGlue, SuperPoint, match_pair
from lightglue.utils import load_image
from ultralytics import FastSAM

# --- Setup Environment (Keep as is) ---
cuda_path = '/usr/local/cuda'
os.environ['CUDA_HOME'] = cuda_path
os.environ['CUDA_PATH'] = cuda_path
existing_path = os.environ.get('PATH', '')
new_path = f"{cuda_path}/bin:{existing_path}"
os.environ['PATH'] = new_path
existing_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
new_ld_path = f"{cuda_path}/lib64:{existing_ld_path}"
os.environ['LD_LIBRARY_PATH'] = new_ld_path
# ---------------------------------------------

from estimater import * # Assuming these are FoundationPose related imports
from datareader import * # Assuming these are FoundationPose related imports
import argparse
import logging
import trimesh
import imageio
import nvdiffrast.torch as dr # Required for FoundationPose

# --- Global Variables ---
global fp_start_time, segmentation_start_time, segmentation_end_time, fp_end_time, FP_RUNTIME_FRAME_0


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --------------------------------------------------------

def fastglue_segment_object(img_path, ref_img_path, save_dir, object_name, device):
    """
    Runs LightGlue/SuperPoint matching to get a bounding box, then uses FastSAM
    to generate and save the binary mask for a single object.
    
    Returns: The path to the saved mask.
    """
    torch.set_grad_enabled(False)
    # 1. Feature Extraction and Matching (LightGlue + SuperPoint)
    extractor = SuperPoint(max_num_keypoints=1024).eval().to(device)
    matcher = LightGlue(
        features="superpoint",
        depth_confidence=0.9,
        width_confidence=0.95
    ).eval().to(device)

    image0 = load_image(ref_img_path)  # Reference image (e.g., from template)
    image1 = load_image(img_path)      # Scene image (Frame 0)

    image1_np_float = image1.permute(1, 2, 0).cpu().numpy()
    image1_np = (image1_np_float * 255).astype(np.uint8)
    H_img, W_img = image1_np.shape[:2]

    # Perform matching
    feats0, feats1, matches01 = match_pair(
        extractor, matcher, image0.to(device), image1.to(device), device=device
    )
    kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
    m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

    # 2. RANSAC Filtering for Robustness
    if len(m_kpts1) > 4:
        src_pts = m_kpts0.cpu().numpy()
        dst_pts = m_kpts1.cpu().numpy()
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inlier_mask = mask.ravel() == 1
        robust_kpts1 = dst_pts[inlier_mask]
    else:
        robust_kpts1 = m_kpts1.cpu().numpy()

    # 3. Compute Bounding Box from Inliers
    pad = 5
    if len(robust_kpts1) > 0:
        x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
        x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
        box_prompt = [
            max(int(x1 - pad), 0), max(int(y1 - pad), 0),
            min(int(x2 + pad), W_img - 1), min(int(y2 + pad), H_img - 1),
        ]
    else:
        print(f"WARNING: No robust matches for {object_name}. Using full image box.")
        box_prompt = [0, 0, W_img - 1, H_img - 1]

    # 4. FastSAM Integration
    model = FastSAM("FastSAM-x.pt")
    source = Image.open(img_path).convert("RGB")
    
    results = model(
        source, device=device, imgsz=640, retina_masks=True, 
        conf=0.75, iou=0.9, bboxes=[box_prompt]
    )

    # 5. Extract and Save Binary Mask
    os.makedirs(save_dir, exist_ok=True)
    mask_filename = os.path.join(save_dir, f"{os.path.basename(img_path).split('.')[0]}_{object_name}.png")
    
    if results[0].masks is not None:
        masks_np = results[0].masks.data.cpu().numpy()
        final_mask = (masks_np[0] * 255).astype(np.uint8)
        cv2.imwrite(mask_filename, final_mask)
        print(f"✅ Mask for {object_name} saved.")
    else:
        # Create an empty mask if segmentation fails, to avoid errors later
        final_mask = np.zeros((H_img, W_img), dtype=np.uint8)
        cv2.imwrite(mask_filename, final_mask)
        print(f"❌ WARNING: FastSAM failed for {object_name}. Saved empty mask.")
    # 6. CRITICAL VRAM CLEANUP 🧹
    # Delete the model and clear the cache before the function returns
    del model
    del results
    torch.cuda.empty_cache() # Force the GPU driver to free allocated memory
    
    # Clean up LightGlue/SuperPoint as well, since they aren't needed again until the next call
    del extractor
    del matcher
    torch.cuda.empty_cache()
    return mask_filename

# ---------------------------------------------------------------------
if __name__=='__main__':
    print("--- Starting Multi-Object Registration Pipeline ---")
    fp_start_time = time.time()
    
    # 1. DEFINE OBJECTS AND THEIR DATA
    
    # Define where the data for each object is located
    # NOTE: You MUST replace the paths for Object B with your actual data!
    OBJECT_CONFIGS = {
        'blue_klt': {
            'mesh_path': './demo_data/kisten/mesh/blue_klt.ply',
            'ref_img': './data_glue/blue_klt.png', # Reference image for LightGlue
            'scene_dir': './demo_data/kisten', # Scene data directory
            'est_refine': 2,
            'color': (0, 255, 0) # Green for visualization
        },
        'big_klt': {
            'mesh_path': './demo_data/kisten/mesh/big_klt.ply',
            'ref_img': './data_glue/big_klt.png', # Reference image for LightGlue
            'scene_dir': './demo_data/kisten', # Scene data directory
            'est_refine': 2,
            'color': (255, 0, 0) # Red for visualization
        }
    }
    
    # Common Scene Data (Frame 0)
    img_path_frame0 = f"{OBJECT_CONFIGS['blue_klt']['scene_dir']}/rgb/000011.png"
    mask_save_dir = f"{OBJECT_CONFIGS['blue_klt']['scene_dir']}/masks" # Masks go into the scene dir

    # 2. SEQUENTIAL SEGMENTATION (fastglue) for Each Object
    segmentation_start_time = time.time()
    
    MASK_PATHS = {}
    for obj_name, cfg in OBJECT_CONFIGS.items():
        print(f"\n[SEGMENTATION] Processing {obj_name}...")
        mask_path = fastglue_segment_object(
            img_path=img_path_frame0,
            ref_img_path=cfg['ref_img'],
            save_dir=mask_save_dir,
            object_name=obj_name,
            device=device
        )
        MASK_PATHS[obj_name] = mask_path
        
    segmentation_end_time = time.time()

    # =========================================================
    # 💡 REINSERTED ARGUMENT PARSER
    # =========================================================
    parser = argparse.ArgumentParser()
    code_dir = os.path.dirname(os.path.realpath(__file__))
    
    # NOTE: mesh_file and test_scene_dir are now handled by OBJECT_CONFIGS
    # We keep the configuration parameters.
    parser.add_argument('--est_refine_iter', type=int, default=5) 
    parser.add_argument('--track_refine_iter', type=int, default=2)
    parser.add_argument('--debug', type=int, default=1)
    parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')
    args = parser.parse_args()
    # =========================================================
    
    # Use parsed arguments for debug and iteration settings
    debug = args.debug
    debug_dir = args.debug_dir
    os.makedirs(f'{debug_dir}/track_vis', exist_ok=True) # Ensure initial dirs are made
    
    # 3. INITIALIZE FOUNDATIONPOSE ESTIMATORS
    estimators = {}
    meshes = {}
    to_origins = {}
    bboxes = {}
    
    # --- Shared Resources (Defined outside the main loop) ---
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    # Load scene data for Frame 0 (using one reader, assuming synchronized data)
    reader = YcbineoatReader(video_dir=OBJECT_CONFIGS['blue_klt']['scene_dir'], shorter_side=360, zfar=np.inf)
    color0 = reader.get_color(0)
    depth0 = reader.get_depth(0)

    for obj_name, cfg in OBJECT_CONFIGS.items():
        mesh = trimesh.load(cfg['mesh_path'])
        mesh.vertices /= 1000 # Convert to meters
        meshes[obj_name] = mesh
        
        # Bounding box and transforms (for visualization)
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        to_origins[obj_name] = to_origin
        bboxes[obj_name] = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

        # Create unique estimator instance, sharing scorer/refiner/glctx
        est = FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, 
            scorer=scorer, refiner=refiner, glctx=glctx
        )
        estimators[obj_name] = est
        print(f"Initialized estimator for {obj_name}.")


    # 4. SEQUENTIAL REGISTRATION
    
    current_poses = {}
    for obj_name, est in estimators.items():
        print(f"\n[REGISTRATION] Starting pose estimation for {obj_name}...")
        
        # Load the mask generated by fastglue
        mask_path = MASK_PATHS[obj_name]
        raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        ob_mask = (raw_mask > 128).astype(bool) # Convert to boolean mask
        
        # Run registration sequentially (memory efficient)
        pose = est.register(
            K=reader.K, rgb=color0, depth=depth0, ob_mask=ob_mask, 
            iteration=OBJECT_CONFIGS[obj_name]['est_refine']
        )
        current_poses[obj_name] = pose
        print(f"Pose for {obj_name} registered.")

    fp_end_time = time.time()
    FP_RUNTIME_FRAME_0 = fp_end_time - fp_start_time
    
    # 5. VISUALIZE RESULTS (Frame 0)
    vis_img = color0.copy()
    for obj_name, pose in current_poses.items():
        center_pose = pose @ np.linalg.inv(to_origins[obj_name])
        vis_img = draw_posed_3d_box(
            reader.K, img=vis_img, ob_in_cam=center_pose, bbox=bboxes[obj_name], 
            color=OBJECT_CONFIGS[obj_name]['color']
        )
        vis_img = draw_xyz_axis(vis_img, ob_in_cam=center_pose, scale=0.1, K=reader.K, thickness=3)

    cv2.imshow('Multi-Object Registration (Frame 0)', vis_img[...,::-1])
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 6. CRITICAL GLOBAL CLEANUP 🧹
    # Clear all FoundationPose models and the CUDA rasterization context
    
    # 6.1 Delete all unique estimators
    del estimators 
    
    # 6.2 Delete the shared PyTorch models (Scorer and Refiner)
    del scorer
    del refiner
    
    # 6.3 Manually delete the NVDIFfrast CUDA context (This is crucial!)
    # NVDIFfrast contexts often persist in memory after the script ends.
    del glctx

    # 6.4 Clear PyTorch cache one last time
    torch.cuda.empty_cache()

    # 6.5 Explicitly quit the FastSAM model if it has a persistent process (less common, but safe)
    # The 'del model' inside fastglue should handle this, but if the main script is re-running 
    # without a full kernel restart, residual processes could cause issues.
    
    print("\n--- Resources Cleaned Up. ---")

    # 6. TIME REPORT
    print(f"\nTotal Segmentation time (2 objects): {segmentation_end_time - segmentation_start_time:.4f} seconds")
    print(f"Total FOUNDATIONPOSE Registration (2 objects, sequential): {FP_RUNTIME_FRAME_0 - (segmentation_end_time - segmentation_start_time):.4f} seconds")
    print(f"--- 🏁 Full pipeline time (Frame 0): {FP_RUNTIME_FRAME_0:.4f} seconds ---")