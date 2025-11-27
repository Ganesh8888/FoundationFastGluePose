import os
import cv2
import torch
import numpy as np
import time
from PIL import Image
from lightglue import LightGlue, SuperPoint, match_pair
from lightglue.utils import load_image
from ultralytics import FastSAM, SAM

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
global FP_RUNTIME_FRAME_0, segmentation_start_time, segmentation_end_time, fp_end_time, fp_start_time

# ------------------------


def samglue():
    # 💥 FIX: Declare global variables here to assign to them
    global segmentation_start_time, segmentation_end_time
    
    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    segmentation_start_time = time.time() # Now updates the global variable

    ## 1. Feature Extraction and Matching (LightGlue + SuperPoint)
    # ... (Code for extractor, matcher, loading images) ...
    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(
        features="superpoint",
        depth_confidence=0.9,
        width_confidence=0.95
    ).eval().to(device)

    # Load images
    image0 = load_image('000038.png')
    image1 = load_image('./demo_data/kisten/rgb/000000.png')

    # Convert image1 PyTorch tensor to uint8 NumPy array (fix for cv2 error)
    image1_np_float = image1.permute(1, 2, 0).cpu().numpy() # Shape (C, H, W) -> (H, W, C)
    image1_np = (image1_np_float * 255).astype(np.uint8)
    H_img, W_img = image1_np.shape[:2]

    # Perform matching
    feats0, feats1, matches01 = match_pair(
        extractor, matcher, image0.to(device), image1.to(device), device=device
    )
    kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
    m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

    print(f"Total initial matches found: {len(m_kpts1)}")

    ## 2. RANSAC Filtering for Robustness
    if len(m_kpts1) > 4:
        src_pts = m_kpts0.cpu().numpy()
        dst_pts = m_kpts1.cpu().numpy()
        H, mask = cv2.findHomography(
            src_pts, dst_pts, 
            cv2.RANSAC, 
            5.0
        )
        inlier_mask = mask.ravel() == 1
        robust_kpts1 = dst_pts[inlier_mask]
        print(f"Matches after RANSAC filtering (inliers): {len(robust_kpts1)}")
    else:
        robust_kpts1 = m_kpts1.cpu().numpy()
        print("Not enough matches for RANSAC, proceeding with all matches.")

    ## 3. Compute Bounding Box from Inliers
    pad = 5
    if len(robust_kpts1) > 0:
        x1, y1 = robust_kpts1[:, 0].min(), robust_kpts1[:, 1].min()
        x2, y2 = robust_kpts1[:, 0].max(), robust_kpts1[:, 1].max()
        
        box_prompt = [
            max(int(x1 - pad), 0),
            max(int(y1 - pad), 0),
            min(int(x2 + pad), W_img - 1),
            min(int(y2 + pad), H_img - 1),
        ]
    else:
        box_prompt = [0, 0, W_img - 1, H_img - 1] 
    '''
    # display bounding box in image1 for verification
    img1_with_box = image1_np.copy()
    cv2.rectangle(
        img1_with_box,
        (box_prompt[0], box_prompt[1]),
        (box_prompt[2], box_prompt[3]),
        (0, 255, 0),
        2,
    )
    cv2.imshow("Image 1 with Bounding Box Prompt", img1_with_box)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    '''
    # ----------------------------------

    # USER SETTINGS 
    img_path = "./demo_data/kisten/rgb/000000.png"
    save_dir = "./demo_data/kisten/masks"
    sam_model_path = "sam_b.pt" # Or "mobile_sam.pt", "sam_l.pt", "sam_h.pt"
    device_sam = "cuda:0" 

    os.makedirs(save_dir, exist_ok=True)

    ## 4. Ultralytics SAM Integration
    # Load SAM model (will download weights automatically if not present)
    model = SAM(sam_model_path) 

    # Prepare the bounding box prompt
    # The ultralytics model expects a list of boxes, and each box is [x_min, y_min, x_max, y_max].
    # box_prompt is already in the correct format [x1, y1, x2, y2].
    input_bboxes = [box_prompt] 

    # Run inference with the bounding box prompt
    # Note: The model() call automatically handles image loading, pre-processing, and prediction.
    results = model(
        source=img_path,
        device=device_sam,
        imgsz=1024, # SAM models typically use 1024 or higher
        conf=0.85,  # Confidence threshold for results (can be adjusted)
        bboxes=input_bboxes # Pass the bounding box prompt here
    )

    segmentation_end_time = time.time() # Now updates the global variable

    print(f"Bounding Box Prompt for SAM: x1={box_prompt[0]}, y1={box_prompt[1]}, x2={box_prompt[2]}, y2={box_prompt[3]}")

    ## 5. Extract and Save Binary Mask for FoundationPose
    # The Ultralytics result object handles masks cleanly.
    # We expect one result (for one image) and one mask (since we gave one box prompt).
    if results and results[0].masks is not None:
        # Get the raw mask data (as a torch tensor or numpy array, depends on Ultralytics version)
        # The output is (N, H, W) where N is the number of predicted masks
        # We take the first and only expected mask: masks.data[0]
        masks_data = results[0].masks.data.cpu().numpy()
        
        # Ultralytics masks are typically boolean/float. Convert to uint8 (0 or 255).
        final_mask = (masks_data[0] * 255).astype(np.uint8) 
        
        base_name = os.path.basename(img_path).split('.')[0]
        mask_filename = os.path.join(save_dir, f"{base_name}.png")
        
        # Save the mask
        cv2.imwrite(mask_filename, final_mask)
        print(f"✅ Binary mask successfully saved to: {mask_filename}")
    else:
        print("❌ Ultralytics SAM did not generate a mask for the given bounding box.")

# ----------------------------------------------------
if __name__=='__main__':
    print("--- Starting Full Pipeline Execution ---")
    
    # 💡 FOUNDATIONPOSE REGISTRATION END TIME (Frame 0) - Assign to global
    fp_start_time = time.time()
   
    samglue()
    
    parser = argparse.ArgumentParser()
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser.add_argument('--mesh_file', type=str, default=f'{code_dir}/demo_data/kisten/mesh/kisten.ply')
    parser.add_argument('--test_scene_dir', type=str, default=f'{code_dir}/demo_data/kisten')
    parser.add_argument('--est_refine_iter', type=int, default=2) #5
    parser.add_argument('--track_refine_iter', type=int, default=2)
    parser.add_argument('--debug', type=int, default=1)
    parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')
    args = parser.parse_args()

    # Assuming set_logging_format and set_seed are defined/imported
    # set_logging_format()
    # set_seed(0)ICCV 2023

    mesh = trimesh.load(args.mesh_file)
    mesh.vertices/=1000

    debug = args.debug
    debug_dir = args.debug_dir
    os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer, refiner=refiner, debug_dir=debug_dir, debug=debug, glctx=glctx)
    logging.info("estimator initialization done")

    reader = YcbineoatReader(video_dir=args.test_scene_dir, shorter_side=360, zfar=np.inf)
    
    # Modification to store the output as a video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out_path = os.path.join(debug_dir, 'kisten_output.mp4')
    height, width, _ = reader.get_color(0).shape
    video_writer = cv2.VideoWriter(video_out_path, fourcc, 1, (width, height))

    for i in range(len(reader.color_files)):
        logging.info(f'i:{i}')
        color = reader.get_color(i)
        depth = reader.get_depth(i)
        if i==0:
            mask = reader.get_mask(0).astype(bool)
            
            
            pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
            
            fp_end_time = time.time()
            FP_RUNTIME_FRAME_0 = fp_end_time - fp_start_time
        '''
            if debug>=3:
                m = mesh.copy()
                m.apply_transform(pose)
                m.export(f'{debug_dir}/model_tf.obj')
        else:
            pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_refine_iter)

        os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
        np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4))
        '''
        if debug>=1:
            center_pose = pose@np.linalg.inv(to_origin)
            vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
            vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=reader.K, thickness=3, transparency=0, is_input_rgb=True)
            video_writer.write(vis[..., ::-1])  # RGB to BGR #saving each frame
            cv2.imshow('1', vis[...,::-1])
            cv2.waitKey(1)

        if debug>=2:
            os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
            imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)

    video_writer.release()

    # 💡 FIX: The print block now relies on the globally updated values
    if segmentation_start_time is not None and segmentation_end_time is not None and FP_RUNTIME_FRAME_0 is not None:
        print(f"Total Segmentation time: {segmentation_end_time - segmentation_start_time:.4f} seconds")
        print(f"--- 🏁 Total FOUNDATIONPOSE (Registration - Frame 0) runtime: {FP_RUNTIME_FRAME_0:.4f} seconds ---")
        full_pipeline_time = (segmentation_end_time - segmentation_start_time) + FP_RUNTIME_FRAME_0
        print(f"--- 🏁 Full pipeline time (Segmentation + FOUNDATIONPOSE Frame 0): {full_pipeline_time:.4f} seconds ---")