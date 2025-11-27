# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import sys
import time # <-- ADDED: Import the time module

#initialiting cuda path
cuda_path = '/usr/local/cuda'

#setting up env related paths
os.environ['CUDA_HOME'] = cuda_path
os.environ['CUDA_PATH'] = cuda_path

# --- For PATH ---
existing_path = os.environ.get('PATH', '')
new_path = f"{cuda_path}/bin:{existing_path}"
os.environ['PATH'] = new_path

# --- LD Library PATH ---
existing_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
new_ld_path = f"{cuda_path}/lib64:{existing_ld_path}"
os.environ['LD_LIBRARY_PATH'] = new_ld_path

from PIL import Image
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from ultralytics.models.fastsam import FastSAMPredictor
import clip
from estimater import * # Assuming these are FoundationPose related imports
from datareader import * # Assuming these are FoundationPose related imports
import argparse
import logging

# Global variable to store the runtime of the first frame
global FP_RUNTIME_FRAME_0 
global fp_start_time

def fastsam():
    # -------------------------------
    # USER SETTINGS
    # -------------------------------
    img_path = "./demo_data/kisten/rgb/000000.png"
    save_dir = "./demo_data/kisten/masks"
    text_prompt_str = "euro pallet"  # your prompt here
    device = "cuda:0"  # "cuda:0" for GPU or "cpu"

    os.makedirs(save_dir, exist_ok=True)

    # -------------------------------
    # LOAD IMAGE
    # -------------------------------
    input_img = Image.open(img_path).convert("RGB")
    source = np.array(input_img)

    # -------------------------------
    # LOAD FastSAM via YOLO
    # -------------------------------
    model = YOLO("FastSAM-x.pt")  # path to your FastSAM weights #
    #input_img.show()
    # Run everything mode (all objects)
    results = model.predict(
        source,
        device=device,
        imgsz=640, #1024
        retina_masks=True,
        conf=0.90,
        iou=0.9
    )
    # show the mask results
    # vis = results[0].plot()  # returns an annotated image
    # # convert PIL -> numpy if necessary
    # if isinstance(vis, Image.Image):
    #     vis = np.array(vis)
    # ultralytics plot is RGB; convert to BGR for OpenCV display/save
    # vis_bgr = vis[..., ::-1].copy()
    # cv2.imshow('FastSAM_0', vis_bgr)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # -------------------------------
    # LOAD CLIP
    # -------------------------------
    clip_model, preprocess = clip.load("RN50", device=device) #ViT-B/32
    text_tokens = clip.tokenize([text_prompt_str]).to(device)

    # -------------------------------
    # COMPUTE CLIP SIMILARITIES
    # -------------------------------
    similarity_scores = []

    for idx, res in enumerate(results):
        if res.masks is None:
            continue

        for mask_idx, polygon in enumerate(res.masks.xy):
            # Convert polygon to Nx2 array
            polygon_np = np.array(polygon, dtype=np.int32).reshape(-1, 2)

            # Compute bounding box to crop image
            x_min, y_min = polygon_np[:, 0].min(), polygon_np[:, 1].min()
            x_max, y_max = polygon_np[:, 0].max(), polygon_np[:, 1].max()

            # Crop object from original image
            cropped_img = source[y_min:y_max, x_min:x_max]
            if cropped_img.size == 0:
                continue  # skip empty crops
            cropped_img = Image.fromarray(cropped_img)
            cropped_tensor = preprocess(cropped_img).unsqueeze(0).to(device)

            # Compute similarity with CLIP
            with torch.no_grad():
                img_features = clip_model.encode_image(cropped_tensor)
                text_features = clip_model.encode_text(text_tokens)
                img_features /= img_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = (img_features @ text_features.T).squeeze().item()

            similarity_scores.append((similarity, idx, mask_idx))

    # -------------------------------
    # SELECT BEST MATCHfastsam()
    # -------------------------------
    if len(similarity_scores) == 0:
        print("No masks found for this prompt.")
        exit()

    # Pick the mask with highest similarity
    similarity_scores.sort(reverse=True)
    best_similarity, best_idx, best_mask_idx = similarity_scores[0]
    print("Best similarity:", best_similarity)

    best_polygon = results[best_idx].masks.xy[best_mask_idx]

    # -------------------------------
    # CREATE BINARY MASK
    # -------------------------------
    binary_mask = np.zeros((source.shape[0], source.shape[1]), dtype=np.uint8)
    polygon_np = np.array(best_polygon, dtype=np.int32).reshape(-1, 2)
    # DEBUG show the best mask 
    # cv2.imshow('Best Mask', binary_mask)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    cv2.fillPoly(binary_mask, [polygon_np], 255)

    # Save mask
    mask_path = os.path.join(save_dir, img_path.split("/")[-1])
    cv2.imwrite(mask_path, binary_mask)
    #cv2.imshow('Final Mask Saved', binary_mask)
    ##cv2.waitKey(0)
    #cv2.destroyAllWindows()
    print(f"Saved selected mask at: {mask_path}")

if __name__=='__main__':
    
    print("--- Starting Full Pipeline Execution ---")
    fp_start_time = time.time()
    # REMOVED: start_time = time.time() # This was for total time
    fastsam()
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
    # set_seed(0)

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
            
            # 💡 FOUNDATIONPOSE REGISTRATION START TIME (Frame 0)
            #fp_start_time = time.time()
            
            pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
            
            # 💡 FOUNDATIONPOSE REGISTRATION END TIME (Frame 0)
            fp_end_time = time.time()
            
            FP_RUNTIME_FRAME_0 = fp_end_time - fp_start_time
            print(f"--- ⏱️ FOUNDATIONPOSE (Registration - Frame 0) RUNTIME: **{FP_RUNTIME_FRAME_0:.4f} seconds** ---")
            
            # REMOVED: end_time = time.time() # This was part of the old total time calculation
            
            if debug>=3:
                m = mesh.copy()
                m.apply_transform(pose)
                m.export(f'{debug_dir}/model_tf.obj')
                # Assuming depth2xyzmap and toOpen3dCloud are defined/imported
                # xyz_map = depth2xyzmap(depth, reader.K)
                # valid = depth>=0.001
                # pcd = toOpen3dCloud(xyz_map[valid], color[valid])
                # o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd)
        else:
            pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_refine_iter)

        os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
        np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4))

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
    
    # REMOVED: final total runtime calculation as it was misleading.
    # We already printed the specific Frame 0 runtime inside the loop.
    if FP_RUNTIME_FRAME_0 is not None:
        print(f"--- 🏁 Final isolated Frame 0 runtime report: {FP_RUNTIME_FRAME_0:.4f} seconds ---")