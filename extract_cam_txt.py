import json
import numpy as np

# Modify these paths
scene_camera_path = '/home/thesis_tracking/Desktop/hopev2/train/000011/scene_camera.json'
frame_id = '0'  # or any other string key for the frame

# Load scene_camera.json
with open(scene_camera_path, 'r') as f:
    scene_camera = json.load(f)

# Extract cam_K
K_flat = scene_camera[frame_id]['cam_K']
K = np.array(K_flat).reshape(3, 3)

# Save to cam_K.txt
np.savetxt('cam_K.txt', K, fmt='%.6f')
print("Saved cam_K.txt for frame", frame_id)
