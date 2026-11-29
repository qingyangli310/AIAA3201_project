from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import loadmat


DATA_DIR = Path("data/nyu")
OUTPUT_DIR = Path("outputs/nyu_loader")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# splits.mat 使用 MATLAB 索引，从 1 开始；Python 需要减 1。
splits = loadmat(DATA_DIR / "splits.mat")
train_ids = splits["trainNdxs"].reshape(-1).astype(np.int64) - 1
test_ids = splits["testNdxs"].reshape(-1).astype(np.int64) - 1

assert len(train_ids) == 795
assert len(test_ids) == 654
assert len(np.unique(train_ids)) == 795
assert len(np.unique(test_ids)) == 654
assert len(np.intersect1d(train_ids, test_ids)) == 0

# 先检查一张开发集图像，不做模型推理。
image_id = int(train_ids[0])

with h5py.File(DATA_DIR / "nyu_depth_v2_labeled.mat", "r") as f:
    print("Stored images shape:", f["images"].shape)
    print("Stored depths shape:", f["depths"].shape)

    all_ids = np.concatenate([train_ids, test_ids])
    assert all_ids.min() >= 0
    assert all_ids.max() < len(f["images"])

    # 按课程要求转成 HWC 的 RGB 和 HW 的深度。
    rgb = f["images"][image_id].transpose(2, 1, 0)
    depth_m = f["depths"][image_id].T.astype(np.float32)

assert rgb.shape == (480, 640, 3)
assert depth_m.shape == (480, 640)
assert rgb.dtype == np.uint8

valid = np.isfinite(depth_m) & (depth_m > 0)
assert valid.any()

print("Train/test:", len(train_ids), len(test_ids))
print("Image ID (Python):", image_id)
print("RGB:", rgb.shape, rgb.dtype)
print("Depth:", depth_m.shape, depth_m.dtype)
print("Positive depth range (m):",
      float(depth_m[valid].min()), float(depth_m[valid].max()))

Image.fromarray(rgb).save(OUTPUT_DIR / "rgb.png")
np.save(OUTPUT_DIR / "gt_depth_m.npy", depth_m)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(rgb)
axes[0].set_title(f"RGB — image {image_id}")
axes[1].set_title("Ground-truth depth (m)")
im = axes[1].imshow(
    np.ma.masked_invalid(depth_m),
    cmap="viridis", vmin=0, vmax=10
)
for ax in axes:
    ax.axis("off")
fig.colorbar(im, ax=axes[1], label="Depth (m)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "preview.png", dpi=150)
plt.close(fig)

print("Saved to:", OUTPUT_DIR.resolve())