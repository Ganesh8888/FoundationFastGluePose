import json
import numpy as np

# Modify these paths
#scene_camera_path = '/home/thesis_tracking/Desktop/DATASET/test_bin/000012/scene_camera.json'
scene_camera_path = '/home/thesis_tracking/FoundationPose/demo_data/mr6d_test2_zivid_ciatronic/scene_camera.json'
frame_id = '28'  # or any other string key for the frame

# Load scene_camera.json
with open(scene_camera_path, 'r') as f:
    scene_camera = json.load(f)

# Extract cam_K
K_flat = scene_camera[frame_id]['cam_K']
K = np.array(K_flat).reshape(3, 3)

# Save to cam_K.txt
np.savetxt('cam_K.txt', K, fmt='%.6f')
print("Saved cam_K.txt for frame", frame_id)
