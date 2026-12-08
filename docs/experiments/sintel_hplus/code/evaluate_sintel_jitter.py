#!/usr/bin/env python3
"""Evaluate video-depth jitter on MPI Sintel using the Depth Pro 2 protocol.

The prediction for each frame is aligned in inverse-depth space with one robust
affine fit per sequence. Jitter is the mean absolute frame-to-frame change of
the log-depth residual along unoccluded ground-truth optical-flow tracks.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np


TAG_FLOAT = 202021.25


def read_sintel_array(path: Path, channels: int) -> np.ndarray:
    with path.open("rb") as handle:
        tag = struct.unpack("f", handle.read(4))[0]
        if tag != TAG_FLOAT:
            raise ValueError(f"Bad Sintel tag in {path}: {tag}")
        width = struct.unpack("i", handle.read(4))[0]
        height = struct.unpack("i", handle.read(4))[0]
        data = np.fromfile(handle, np.float32)
    expected = width * height * channels
    if data.size != expected:
        raise ValueError(f"Bad payload in {path}: {data.size} != {expected}")
    shape = (height, width) if channels == 1 else (height, width, channels)
    return data.reshape(shape)


def read_prediction(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        value = np.load(path)
    else:
        value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if value is None:
            raise FileNotFoundError(path)
    value = np.asarray(value, np.float32).squeeze()
    if value.ndim != 2:
        raise ValueError(f"Expected HxW prediction, got {value.shape} in {path}")
    return value


def find_prediction(root: Path, sequence: str, stem: str) -> Path:
    candidates = [
        root / sequence / f"{stem}.npy",
        root / "sintel" / "clean" / sequence / f"{stem}.npy",
        root / "sintel" / sequence / f"{stem}.npy",
        root / sequence / f"{stem}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No prediction for {sequence}/{stem} below {root}")


def resize_nearest(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape == shape:
        return image
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def robust_affine(
    pred_disp: list[np.ndarray],
    gt_disp: list[np.ndarray],
    masks: list[np.ndarray],
    keep: float = 0.8,
    max_samples: int = 2_000_000,
    seed: int = 0,
) -> tuple[float, float]:
    x = np.concatenate([p[m] for p, m in zip(pred_disp, masks)]).astype(np.float64)
    y = np.concatenate([g[m] for g, m in zip(gt_disp, masks)]).astype(np.float64)
    if x.size > max_samples:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(x.size, max_samples, replace=False)
        x, y = x[chosen], y[chosen]
    design = np.stack([x, np.ones_like(x)], axis=1)
    selected = np.ones(x.size, dtype=bool)
    fit = np.array([1.0, 0.0])
    for _ in range(5):
        fit = np.linalg.lstsq(design[selected], y[selected], rcond=None)[0]
        residual2 = np.square(design @ fit - y)
        threshold = np.quantile(residual2, keep)
        updated = residual2 <= threshold
        if np.array_equal(updated, selected):
            break
        selected = updated
    return float(fit[0]), float(fit[1])


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # The caller masks out-of-frame points. Replication keeps the exact
    # last row/column valid when OpenCV reads a zero-weight border neighbor.
    return cv2.remap(
        image,
        x.astype(np.float32),
        y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def nearest_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        image,
        x.astype(np.float32),
        y.astype(np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def chained_track_jitter(
    residuals: list[np.ndarray],
    valid: list[np.ndarray],
    depth_files: list[Path],
    flow_root: Path,
    occlusion_root: Path,
    invalid_root: Path | None,
    sequence: str,
) -> tuple[float, int, int]:
    """Pool per-track mean jitter for dense tracks seeded in the first frame."""
    height, width = residuals[0].shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    x = grid_x.reshape(-1)
    y = grid_y.reshape(-1)
    current_residual = residuals[0].reshape(-1)
    active = valid[0].reshape(-1) & np.isfinite(current_residual)
    jitter_sum = np.zeros(x.size, np.float64)
    jitter_count = np.zeros(x.size, np.int32)

    def linear_at(image: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return bilinear_sample(image, px.reshape(height, width), py.reshape(height, width)).reshape(-1)

    def nearest_at(image: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return nearest_sample(image, px.reshape(height, width), py.reshape(height, width)).reshape(-1)

    for index in range(len(depth_files) - 1):
        flow = read_sintel_array(
            flow_root / sequence / f"{depth_files[index].stem}.flo", 2
        )
        flow_x = linear_at(flow[..., 0], x, y)
        flow_y = linear_at(flow[..., 1], x, y)
        occluded = cv2.imread(
            str(occlusion_root / sequence / f"{depth_files[index].stem}.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        if occluded is None:
            raise FileNotFoundError(depth_files[index])
        blocked = nearest_at(occluded, x, y) != 0
        if invalid_root is not None:
            invalid = cv2.imread(
                str(invalid_root / sequence / f"{depth_files[index].stem}.png"),
                cv2.IMREAD_GRAYSCALE,
            )
            if invalid is not None:
                blocked |= nearest_at(invalid, x, y) != 0

        next_x = x + flow_x
        next_y = y + flow_y
        in_bounds = (
            (next_x >= 0)
            & (next_x <= width - 1)
            & (next_y >= 0)
            & (next_y <= height - 1)
        )
        next_residual = linear_at(residuals[index + 1], next_x, next_y)
        next_valid = nearest_at(valid[index + 1].astype(np.uint8), next_x, next_y) > 0
        step_valid = (
            active
            & ~blocked
            & in_bounds
            & next_valid
            & np.isfinite(flow_x)
            & np.isfinite(flow_y)
            & np.isfinite(next_residual)
        )
        delta = np.abs(next_residual - current_residual)
        jitter_sum[step_valid] += delta[step_valid]
        jitter_count[step_valid] += 1
        x, y, current_residual, active = next_x, next_y, next_residual, step_valid

    completed = jitter_count > 0
    per_track = jitter_sum[completed] / jitter_count[completed]
    return float(per_track.mean()), int(completed.sum()), int(jitter_count.sum())


def evaluate_sequence(
    sequence: str,
    pred_root: Path,
    depth_root: Path,
    flow_root: Path,
    occlusion_root: Path,
    max_frames: int,
    pred_is_disparity: bool,
    pred_clip: np.ndarray | None = None,
    invalid_root: Path | None = None,
    compute_chained: bool = True,
) -> dict:
    depth_files = sorted((depth_root / sequence).glob("*.dpt"))[:max_frames]
    if len(depth_files) < 2:
        raise ValueError(f"Need at least two depth frames for {sequence}")

    depths, predictions, valid = [], [], []
    for frame_index, depth_file in enumerate(depth_files):
        depth = read_sintel_array(depth_file, 1)
        if pred_clip is None:
            prediction = read_prediction(find_prediction(pred_root, sequence, depth_file.stem))
        else:
            prediction = np.asarray(pred_clip[frame_index], np.float32)
        prediction = resize_nearest(prediction, depth.shape)
        # Benchmark validity comes from ground truth only. A metric-depth model
        # may encode zero inverse depth as +inf depth; that value becomes a
        # valid zero before the video-level affine fit and must not be dropped.
        mask = np.isfinite(depth) & (depth > 1e-3)
        if invalid_root is not None:
            invalid_file = invalid_root / sequence / f"{depth_file.stem}.png"
            invalid = cv2.imread(str(invalid_file), cv2.IMREAD_GRAYSCALE)
            # Sintel provides invalid-flow masks for source frames only, so the
            # final image of a sequence legitimately has no corresponding mask.
            if invalid is not None:
                mask &= invalid == 0
        depths.append(depth)
        predictions.append(prediction)
        valid.append(mask)

    gt_disp = [np.where(m, 1.0 / np.maximum(d, 1e-6), 0.0) for d, m in zip(depths, valid)]
    if pred_is_disparity:
        pred_disp = predictions
    else:
        pred_disp = []
        for prediction in predictions:
            disparity = np.zeros_like(prediction)
            np.divide(
                1.0,
                prediction,
                out=disparity,
                where=np.isfinite(prediction) & (prediction > 0),
            )
            pred_disp.append(disparity)
    fit_valid = [mask & np.isfinite(pred) for pred, mask in zip(pred_disp, valid)]
    scale, shift = robust_affine(pred_disp, gt_disp, fit_valid)
    aligned_disp = [scale * p + shift for p in pred_disp]
    aligned_depth = [np.where(a > 1e-8, 1.0 / a, np.nan) for a in aligned_disp]
    residuals = [np.log(pred) - np.log(gt) for pred, gt in zip(aligned_depth, depths)]

    absrel_values = []
    edge_absrel_values = []
    for pred, gt, mask in zip(aligned_depth, depths, valid):
        eval_mask = mask & np.isfinite(pred) & (pred > 0)
        absrel_values.append(np.abs(pred[eval_mask] - gt[eval_mask]) / gt[eval_mask])
        dx = cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3)
        gradient = np.hypot(dx, dy)
        threshold = np.percentile(gradient[eval_mask], 90.0)
        edge_mask = eval_mask & (gradient >= threshold) & (gradient > 0)
        edge_absrel_values.append(np.abs(pred[edge_mask] - gt[edge_mask]) / gt[edge_mask])

    jitter_sum = 0.0
    jitter_count = 0
    pair_scores = []
    height, width = depths[0].shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    for index in range(len(depth_files) - 1):
        flow_file = flow_root / sequence / f"{depth_files[index].stem}.flo"
        flow = read_sintel_array(flow_file, 2)
        occ_file = occlusion_root / sequence / f"{depth_files[index].stem}.png"
        occluded = cv2.imread(str(occ_file), cv2.IMREAD_GRAYSCALE)
        if occluded is None:
            raise FileNotFoundError(occ_file)
        target_x = grid_x + flow[..., 0]
        target_y = grid_y + flow[..., 1]
        in_bounds = (target_x >= 0) & (target_x <= width - 1) & (target_y >= 0) & (target_y <= height - 1)

        e0 = np.log(aligned_depth[index]) - np.log(depths[index])
        target_pred = bilinear_sample(aligned_depth[index + 1], target_x, target_y)
        target_gt = bilinear_sample(depths[index + 1], target_x, target_y)
        target_valid = bilinear_sample(valid[index + 1].astype(np.float32), target_x, target_y) > 0.999
        mask = valid[index] & target_valid & in_bounds & (occluded == 0)
        mask &= np.isfinite(e0) & np.isfinite(target_pred) & np.isfinite(target_gt)
        mask &= (target_pred > 0) & (target_gt > 0)
        delta = np.abs((np.log(target_pred) - np.log(target_gt)) - e0)
        score = float(delta[mask].mean())
        pair_scores.append(score)
        jitter_sum += float(delta[mask].sum())
        jitter_count += int(mask.sum())

    if compute_chained:
        track_jitter, track_count, chained_steps = chained_track_jitter(
            residuals,
            valid,
            depth_files,
            flow_root,
            occlusion_root,
            invalid_root,
            sequence,
        )
    else:
        track_jitter, track_count, chained_steps = float("nan"), 0, 0

    return {
        "sequence": sequence,
        "frames": len(depth_files),
        "scale": scale,
        "shift": shift,
        "absrel": float(np.concatenate(absrel_values).mean()),
        "edge_absrel_p90": float(np.concatenate(edge_absrel_values).mean()),
        "jitter": jitter_sum / jitter_count,
        "jitter_x100": 100.0 * jitter_sum / jitter_count,
        "track_jitter_x100": 100.0 * track_jitter,
        "track_count": track_count,
        "chained_track_steps": chained_steps,
        "valid_track_steps": jitter_count,
        "pair_jitter_x100": [100.0 * value for value in pair_scores],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--depth-root", type=Path, required=True)
    parser.add_argument("--flow-root", type=Path, required=True)
    parser.add_argument("--occlusion-root", type=Path, required=True)
    parser.add_argument("--invalid-root", type=Path)
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--pred-is-disparity", action="store_true")
    parser.add_argument("--pred-clip", type=Path)
    parser.add_argument("--pred-clip-key", default="depths")
    parser.add_argument("--skip-chained", action="store_true")
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sequences = args.sequence or sorted(path.name for path in args.depth_root.iterdir() if path.is_dir())
    pred_clip = None
    if args.pred_clip:
        if len(sequences) != 1:
            raise ValueError("--pred-clip requires exactly one --sequence")
        if args.pred_clip.suffix == ".npz":
            with np.load(args.pred_clip) as archive:
                pred_clip = archive[args.pred_clip_key]
        else:
            pred_clip = np.load(args.pred_clip)
    results = [
        evaluate_sequence(
            sequence,
            args.pred_root,
            args.depth_root,
            args.flow_root,
            args.occlusion_root,
            args.max_frames,
            args.pred_is_disparity,
            pred_clip,
            args.invalid_root,
            not args.skip_chained,
        )
        for sequence in sequences
    ]
    total_steps = sum(item["valid_track_steps"] for item in results)
    summary = {
        "protocol": "Depth Pro 2 F.1; one video-level trimmed affine fit in inverse depth",
        "sequences": results,
        "pooled_jitter_x100": sum(item["jitter"] * item["valid_track_steps"] for item in results)
        / total_steps
        * 100.0,
        "mean_sequence_absrel": float(np.mean([item["absrel"] for item in results])),
        "total_track_steps": total_steps,
    }
    payload = json.dumps(summary, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")


if __name__ == "__main__":
    main()
