"""NYU 数据读取与课程评估协议；不依赖 PyTorch 或 UniDepth。"""
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


def load_splits(data_dir):
    raw = loadmat(Path(data_dir) / "splits.mat")
    splits = {name: raw[key].reshape(-1).astype(np.int64) - 1
              for name, key in [("train", "trainNdxs"), ("test", "testNdxs")]}
    for name, count in [("train", 795), ("test", 654)]:
        ids = splits[name]
        if len(ids) != count or len(np.unique(ids)) != count:
            raise ValueError(f"Invalid {name} split")
    all_ids = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(all_ids), np.arange(1449)):
        raise ValueError("Splits must partition all 1449 images without overlap")
    return splits


def read_sample(dataset, image_id):
    rgb = dataset["images"][image_id].transpose(2, 1, 0).copy()
    depth = dataset["depths"][image_id].T.astype(np.float32)
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB with shape (480,640,3)")
    if depth.shape != (480, 640):
        raise ValueError("Expected depth with shape (480,640)")
    return rgb, depth


def evaluate_depth(prediction, gt):
    """每张图分别计算；不做尺度对齐，不按预测有效性删掉困难像素。"""
    if prediction.shape != (480, 640) or gt.shape != prediction.shape:
        raise ValueError("Resize predictions to (480,640) before evaluation")
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite prediction: stop rather than silently drop pixels")
    pred = np.clip(prediction.astype(np.float64), 0.001, 10)[45:471, 41:601]
    target = gt.astype(np.float64)[45:471, 41:601]
    mask = np.isfinite(target) & (target > 0.001) & (target < 10)
    if not mask.any():
        raise ValueError("No valid GT pixels inside the course crop")
    pred, target = pred[mask], target[mask]
    error = pred - target
    return dict(abs_rel=float(np.mean(np.abs(error) / target)),
                rmse_m=float(np.sqrt(np.mean(error ** 2))),
                delta1=float(np.mean(np.maximum(pred / target, target / pred) < 1.25)),
                valid_pixels=int(mask.sum()))


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty run")
    return {key: float(np.mean([r[key] for r in rows]))
            for key in ("abs_rel", "rmse_m", "delta1", "inference_ms")}


def save_preview(path, rgb, gt, pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    axes[1].imshow(np.ma.masked_invalid(gt), cmap="viridis", vmin=0, vmax=10)
    axes[1].set_title("GT depth (m)")
    im = axes[2].imshow(pred, cmap="viridis", vmin=0, vmax=10)
    axes[2].set_title("UniDepthV2 depth (m)")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1:], label="Depth (m); display clipped to 0-10")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def check_data(data_dir):
    splits = load_splits(data_dir)
    with h5py.File(Path(data_dir) / "nyu_depth_v2_labeled.mat", "r") as dataset:
        if dataset["images"].shape != (1449, 3, 640, 480):
            raise ValueError("Unexpected RGB dataset shape")
        if dataset["depths"].shape != (1449, 640, 480):
            raise ValueError("Unexpected depth dataset shape")
        # 逐张读取检查文件是否截断，无模型推理，也不保存额外图片。
        for ids in splits.values():
            for image_id in ids:
                rgb, gt = read_sample(dataset, int(image_id))
                if not (np.isfinite(gt) & (gt > 0)).any():
                    raise ValueError(f"No valid depth: {image_id}")
    return {name: len(ids) for name, ids in splits.items()}
