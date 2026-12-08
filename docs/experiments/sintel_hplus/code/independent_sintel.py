"""Cross-check Sintel prediction clips with a shared-support scoring protocol.

Inputs must represent the same contiguous RGB frames in frame order. Predictions
are inverse depth. The reference model supplies one inverse-depth affine fit;
every method shares that fit and the intersection of valid evaluation pixels.
This command uses neither the project scorer nor Apple's boundary code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import cv2
import numpy as np


EPSILON = 1e-8
EDGE_RATIOS = (1.10, 1.20)
EDGE_DIRECTIONS = (
    (np.s_[:, :-1], np.s_[:, 1:]),
    (np.s_[:-1, :], np.s_[1:, :]),
)
ONE_PIXEL = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def sintel_array(path: Path, channels: int) -> np.ndarray:
    with path.open("rb") as stream:
        magic, width, height = struct.unpack("<fii", stream.read(12))
        data = np.fromfile(stream, dtype="<f4")
    if magic != 202021.25 or width < 1 or height < 1 or data.size != width * height * channels:
        raise ValueError(f"Invalid Sintel data: {path}")
    return data.reshape((height, width) if channels == 1 else (height, width, channels))


def inverse_prediction(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return np.asarray(archive["depths"], np.float32)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    raise ValueError(f"Expected an NPY or NPZ prediction, got {path}")


def resize_nearest(clip: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    rows = np.arange(height) * clip.shape[1] // height
    columns = np.arange(width) * clip.shape[2] // width
    return clip[:, rows[:, None], columns] if clip.shape[1:] != shape else clip


def fit_reference(reference: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    support = np.flatnonzero(valid.ravel() & np.isfinite(reference.ravel()))
    if support.size < 2:
        raise ValueError("Too few valid reference pixels to fit an affine transform")
    # Deterministic subsampling without dependence on other methods or their masks.
    sample = support[np.linspace(0, support.size - 1, min(250_000, support.size), dtype=np.int64)]
    x = reference.ravel()[sample].astype(np.float64)
    y = 1.0 / truth.ravel()[sample].astype(np.float64)
    design = np.column_stack((x, np.ones_like(x)))
    selected = np.arange(x.size)
    transform = None
    keep = max(2, int(0.8 * x.size))
    for _ in range(5):
        candidate, _, rank, _ = np.linalg.lstsq(design[selected], y[selected], rcond=None)
        if rank < 2:
            break
        transform = candidate
        errors = np.abs(design @ transform - y)
        selected = np.argpartition(errors, keep - 1)[:keep]
    if transform is None or transform[0] <= 0 or not np.isfinite(transform).all():
        raise ValueError("Cannot fit a reference affine transform that preserves depth ordering")
    return float(transform[0]), float(transform[1])


def bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    dx, dy = x - x0, y - y0
    suffix = (None,) * (image.ndim - 2)
    dx, dy = dx[(slice(None), *suffix)], dy[(slice(None), *suffix)]
    return ((1 - dx) * (1 - dy) * image[y0, x0] + dx * (1 - dy) * image[y0, x1]
            + (1 - dx) * dy * image[y1, x0] + dx * dy * image[y1, x1])


def track_jitter(depths, truth, common, flows, flow_valid, seed_frames, pixel_stride):
    """Score the log-depth change error along the same GT tracks for all methods."""
    height, width = truth.shape[1:]
    grid_y, grid_x = np.mgrid[0:height:pixel_stride, 0:width:pixel_stride]
    totals = np.zeros(len(depths), dtype=np.float64)
    num_tracks = num_steps = eligible_seeds = 0
    for start in seed_frames:
        seed_mask = common[start, grid_y, grid_x]
        x, y = grid_x[seed_mask].astype(np.float64), grid_y[seed_mask].astype(np.float64)
        track = np.arange(len(x))
        eligible_seeds += len(track)
        sums = np.zeros((len(depths), len(track)), np.float64)
        steps = np.zeros(len(track), np.int32)
        observed = np.log(bilinear(truth[start], x, y))
        errors = np.stack([np.log(bilinear(item[start], x, y)) - observed for item in depths])
        for frame in range(start, len(flows)):
            if not len(track):
                break
            displacement = bilinear(flows[frame], x, y)
            nxt_x, nxt_y = x + displacement[:, 0], y + displacement[:, 1]
            possible = (bilinear(flow_valid[frame], x, y) >= 1.0 - 1e-7)
            possible &= (np.isfinite(nxt_x) & np.isfinite(nxt_y) & (nxt_x >= 0) & (nxt_x <= width - 1)
                         & (nxt_y >= 0) & (nxt_y <= height - 1))
            candidates = np.flatnonzero(possible)
            inside = bilinear(common[frame + 1], nxt_x[candidates], nxt_y[candidates]) >= 1.0 - 1e-7
            take = candidates[inside]
            track, x, y = track[take], nxt_x[take], nxt_y[take]
            observed = np.log(bilinear(truth[frame + 1], x, y))
            next_errors = np.stack([np.log(bilinear(item[frame + 1], x, y)) - observed for item in depths])
            sums[:, track] += np.abs(next_errors - errors[:, take])
            steps[track] += 1
            errors = next_errors
        used = steps > 0
        num_tracks += int(used.sum())
        num_steps += int(steps.sum())
        totals += (sums[:, used] / steps[used]).sum(axis=1)
    if num_tracks == 0:
        raise ValueError("The comparison has no valid shared ground-truth tracks")
    return totals / num_tracks * 100.0, dict(tracks=num_tracks, steps=num_steps, eligible_seeds=eligible_seeds)


def boundary_counts(gt_log, pred_log, valid, ratio):
    """Count directional jump matches at exact and one-pixel tolerances."""
    counts = np.zeros((2, 4), dtype=np.int64)
    threshold = np.log(ratio)
    for low, high in EDGE_DIRECTIONS:
        safe = valid[low] & valid[high]
        a, b = gt_log[high] - gt_log[low], pred_log[high] - pred_log[low]
        for sign in (1, -1):
            target = safe & (sign * a > threshold)
            found = safe & (sign * b > threshold)
            exact = np.count_nonzero(target & found)
            found_n, target_n = np.count_nonzero(found), np.count_nonzero(target)
            counts[0] += (exact, found_n, exact, target_n)
            near_target = cv2.dilate(target.astype(np.uint8), ONE_PIXEL) != 0
            near_found = cv2.dilate(found.astype(np.uint8), ONE_PIXEL) != 0
            counts[1] += (np.count_nonzero(found & near_target), found_n,
                          np.count_nonzero(target & near_found), target_n)
    return counts


def f1_score(counts):
    matched_prediction, predicted, matched_truth, truth = counts
    if not truth:
        return None
    precision = matched_prediction / max(predicted, 1)
    recall = matched_truth / truth
    return float(200 * precision * recall / (precision + recall)) if precision + recall else 0.0


def score_clip(truth, predictions, flows, flow_valid, reference, pixel_stride):
    valid_truth = np.isfinite(truth) & (truth > 1e-3)
    if not valid_truth.any():
        raise ValueError("No valid ground-truth depth")
    scale, shift = fit_reference(predictions[reference], truth, valid_truth)
    aligned = [scale * array + shift for array in predictions.values()]
    positive = [np.isfinite(array) & (array > EPSILON) for array in aligned]
    common = valid_truth & np.logical_and.reduce(positive)
    if not common.any():
        raise ValueError("No common valid depth pixels")
    coverage = [float((valid_truth & item).sum() / valid_truth.sum()) for item in positive]
    # Zero-weight invalid neighbors must stay finite during NumPy interpolation.
    truth = np.where(common, truth, 1.0)
    depth = [1.0 / np.where(common, item, 1.0) for item in aligned]
    first, support = track_jitter(depth, truth, common, flows, flow_valid, (0,), pixel_stride)
    all_seeds, later_support = track_jitter(depth, truth, common, flows, flow_valid,
                                          range(0, len(flows), 10), pixel_stride)
    gt_log = np.log(truth)
    scores = {}
    for index, (name, array) in enumerate(zip(predictions, depth, strict=True)):
        logs = np.log(array)
        boundaries = {}
        for ratio in EDGE_RATIOS:
            counts = sum(boundary_counts(gt, estimate, mask, ratio)
                         for gt, estimate, mask in zip(gt_log, logs, common, strict=True))
            boundaries[str(ratio)] = {"exact_f1_x100": f1_score(counts[0]),
                                      "one_pixel_f1_x100": f1_score(counts[1])}
        scores[name] = {"jitter_first_frame_x100": float(first[index]),
                        "jitter_every_tenth_frame_x100": float(all_seeds[index]),
                        "boundary": boundaries,
                        "common_absrel": float(np.mean(np.abs(array[common] / truth[common] - 1))),
                        "individual_coverage": coverage[index]}
    return {"alignment": {"reference": reference, "scale": scale, "shift": shift},
            "common_valid_pixels": int(common.sum()), "valid_truth_pixels": int(valid_truth.sum()),
            "common_coverage": float(common.sum() / valid_truth.sum()),
            "first_frame_support": support, "every_tenth_frame_support": later_support, "scores": scores}


def load_clip(dataset, sequence, max_frames):
    training = dataset / "training"
    paths = sorted((training / "depth" / sequence).glob("*.dpt"))[:max_frames]
    if len(paths) < 2 or [p.stem for p in paths] != [f"frame_{i:04d}" for i in range(1, len(paths) + 1)]:
        raise ValueError("Expected contiguous depth frames starting at frame_0001")
    truth = np.stack([sintel_array(path, 1) for path in paths])
    flows, flow_valid = [], []
    for frame in paths[:-1]:
        flow = sintel_array(training / "flow" / sequence / f"{frame.stem}.flo", 2)
        eligible = np.isfinite(flow).all(axis=-1)
        for name in ("invalid", "occlusions"):
            path = training / name / sequence / f"{frame.stem}.png"
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != truth.shape[1:]:
                raise ValueError(f"Missing or misaligned flow mask: {path}")
            eligible &= mask == 0
        if flow.shape[:2] != truth.shape[1:]:
            raise ValueError(f"Ground-truth depth and flow shapes differ at {frame}")
        flows.append(np.where(eligible[..., None], flow, 0.0))
        flow_valid.append(eligible)
    return truth, flows, flow_valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--reference", required=True, help="Name of the raw-model reference prediction")
    parser.add_argument("--prediction", nargs=2, action="append", required=True, metavar=("LABEL", "FILE"))
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_frames < 2 or args.pixel_stride < 1:
        parser.error("Expected --max-frames >= 2 and --pixel-stride >= 1")
    files = dict(args.prediction)
    if len(files) != len(args.prediction) or args.reference not in files:
        parser.error("Prediction labels must be unique and include --reference")
    cv2.setNumThreads(2)
    truth, flows, flow_valid = load_clip(args.dataset, args.sequence, args.max_frames)
    predictions = {}
    for name, filename in files.items():
        clip = inverse_prediction(Path(filename))
        if clip.ndim != 3 or clip.shape[0] != len(truth):
            raise ValueError(f"{name}: expected {len(truth)} frames with T x H x W layout")
        predictions[name] = resize_nearest(clip, truth.shape[1:])
    report = score_clip(truth, predictions, flows, flow_valid, args.reference, args.pixel_stride)
    report.update(sequence=args.sequence, frames=len(truth), point_pixel_stride=args.pixel_stride,
                  scored_raster=list(truth.shape[1:]), source_predictions=files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
