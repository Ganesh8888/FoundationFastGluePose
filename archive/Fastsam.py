import os
from PIL import Image
import numpy as np
import cv2
import torch
from ultralytics import YOLO
import clip

# -------------------------------
# USER SETTINGS
# -------------------------------
img_path = "./demo_data/kisten/rgb/000010.png"
save_dir = "./demo_data/kisten/masks"
text_prompt_str = "blue box"  # your prompt here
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
model = YOLO("FastSAM-x.pt")  # path to your FastSAM weights

# Run everything mode (all objects)
results = model.predict(
    source,
    device=device,
    imgsz=1024,
    retina_masks=True,
    conf=0.4,
    iou=0.9
)

# -------------------------------
# LOAD CLIP
# -------------------------------
clip_model, preprocess = clip.load("ViT-B/32", device=device)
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
# SELECT BEST MATCH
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
cv2.fillPoly(binary_mask, [polygon_np], 255)

# Save mask
mask_path = os.path.join(save_dir, img_path.split("/")[-1])
cv2.imwrite(mask_path, binary_mask)
print(f"Saved selected mask at: {mask_path}")


