import matplotlib.pyplot as plt
import cv2
import os

def load_rgb(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"OpenCV failed to read image: {path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- Load images ----------
big_klt_template = load_rgb("data_glue/big_klt.png")
big_reference_keypoints = load_rgb(
    "demo_data/kisten/masks/000011_big_klt_reference_keypoints.png"
)
img_input = load_rgb("demo_data/kisten/rgb/000011.png")
img_kp = load_rgb(
    "demo_data/kisten/masks/000011_big_klt_box_keypoints.png"
)

# ---------- Create figure (a b / c d) ----------
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# ---- (a) ----
axs[0, 0].imshow(big_klt_template)
axs[0, 0].axis("off")
axs[0, 0].text(
    0.5, -0.12,
    "(a) Big KLT reference template",
    ha="center", va="top",
    transform=axs[0, 0].transAxes
)

# ---- (b) ----
axs[0, 1].imshow(big_reference_keypoints)
axs[0, 1].axis("off")
axs[0, 1].text(
    0.5, -0.12,
    "(b) Extracted keypoints on reference template",
    ha="center", va="top",
    transform=axs[0, 1].transAxes
)

# ---- (c) ----
axs[1, 0].imshow(img_input)
axs[1, 0].axis("off")
axs[1, 0].text(
    0.5, -0.12,
    "(c) Input RGB scene",
    ha="center", va="top",
    transform=axs[1, 0].transAxes
)

# ---- (d) ----
axs[1, 1].imshow(img_kp)
axs[1, 1].axis("off")
axs[1, 1].text(
    0.5, -0.12,
    "(d) Extracted keypoints in the scene",
    ha="center", va="top",
    transform=axs[1, 1].transAxes
)

# ---------- Layout & save ----------
plt.tight_layout(h_pad=3.0, w_pad=2.0)

out_path = "fig_klt_feature_matching_pipeline.pdf"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved figure to: {out_path}")
