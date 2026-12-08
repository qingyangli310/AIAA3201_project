#!/usr/bin/env python3
"""Compare cached H+ and fusion on identical valid ground-truth tracks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from evaluate_sintel_jitter import chained_track_jitter, read_sintel_array, resize_nearest


def score(task):
    gt, baseline_root, candidate_root, base, fused, seed_stride = task
    cv2.setNumThreads(2)
    sequence = base["sequence"]
    paths = sorted((gt / "depth" / sequence).glob("*.dpt"))[:50]
    if len(paths) != base["frames"] or len(paths) != fused["frames"]:
        raise ValueError(f"Frame count mismatch for {sequence}")
    truth = [read_sintel_array(path, 1) for path in paths]
    with np.load(baseline_root / sequence / "inverse_depths_metric.npz") as clip:
        original = clip["depths"]
    flat = candidate_root / (sequence + ".npy")
    enhanced = np.load(flat if flat.is_file() else candidate_root / sequence / "depths.npy")
    if len(original) != len(paths) or len(enhanced) != len(paths):
        raise ValueError(f"Prediction length mismatch for {sequence}")
    valid, original_errors, enhanced_errors = [], [], []
    for path, depth, a, b in zip(paths, truth, original, enhanced):
        mask = np.isfinite(depth) & (depth > 1e-3)
        invalid = gt / "invalid" / sequence / (path.stem + ".png")
        if invalid.is_file():
            mask &= cv2.imread(str(invalid), cv2.IMREAD_GRAYSCALE) == 0
        a = base["scale"] * resize_nearest(a, depth.shape) + base["shift"]
        b = fused["scale"] * resize_nearest(b, depth.shape) + fused["shift"]
        mask &= np.isfinite(a) & np.isfinite(b) & (a > 1e-8) & (b > 1e-8)
        valid.append(mask)
        for disparity, bucket in ((a, original_errors), (b, enhanced_errors)):
            residual = np.full(depth.shape, np.nan, dtype=np.float32)
            residual[mask] = np.log(1.0 / disparity[mask]) - np.log(depth[mask])
            bucket.append(residual)
    base_sum = fused_sum = 0.0
    count = steps = 0
    # A zero stride uses only frame one, matching the previous common-track check.
    starts = range(0, len(paths) - 1, seed_stride) if seed_stride else (0,)
    for start in starts:
        args = (valid[start:], paths[start:], gt / "flow", gt / "occlusions", gt / "invalid", sequence)
        base_jitter, n, transitions = chained_track_jitter(original_errors[start:], *args)
        fused_jitter, other_count, other_steps = chained_track_jitter(enhanced_errors[start:], *args)
        if not n or (n, transitions) != (other_count, other_steps):
            raise ValueError(f"Common tracking support differs for {sequence} at frame {start + 1}")
        base_sum += n * base_jitter
        fused_sum += n * fused_jitter
        count += n
        steps += transitions
    return dict(sequence=sequence, tracks=count, steps=steps,
                baseline_x100=100 * base_sum / count, fused_x100=100 * fused_sum / count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-stride", type=int, default=0,
                        help="Also start tracks at this frame interval; zero means frame one only")
    options = parser.parse_args()
    if options.seed_stride < 0:
        parser.error("--seed-stride must be non-negative")
    base = json.loads(options.baseline_report.read_text())["sequences"]
    candidate = json.loads(options.candidate_report.read_text())["sequences"]
    tasks = []
    for x, y in zip(base, candidate, strict=True):
        if x["sequence"] != y["sequence"]:
            raise ValueError("Reports contain different sequence IDs")
        tasks.append((options.training, options.baseline_root, options.candidate_root, x, y, options.seed_stride))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(score, tasks))
    weights = np.array([row["tracks"] for row in rows])
    original = np.array([row["baseline_x100"] for row in rows])
    enhanced = np.array([row["fused_x100"] for row in rows])
    baseline = float(np.average(original, weights=weights))
    fused = float(np.average(enhanced, weights=weights))
    draws = np.random.default_rng(0).integers(len(rows), size=(10000, len(rows)))
    gain = 1 - np.sum((enhanced * weights)[draws], axis=1) / np.sum((original * weights)[draws], axis=1)
    result = dict(baseline_x100=baseline, fused_x100=fused, seed_stride=options.seed_stride,
                  improvement=1 - fused / baseline,
                  improvement_bootstrap_95_percentile=np.quantile(gain, [.025, .975]).tolist(),
                  sequences=rows)
    options.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(baseline, fused, result["improvement_bootstrap_95_percentile"], flush=True)


if __name__ == "__main__":
    main()
