#!/usr/bin/env python3
"""Compare two prediction sets with Apple's official SI Boundary F1 metric."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_sintel_jitter import read_sintel_array, robust_affine


def load_clip(path: Path, key: str) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path) as archive:
            return np.asarray(archive[key], np.float32)
    return np.asarray(np.load(path), np.float32)


def aligned_depth(prediction: np.ndarray, gt: np.ndarray, is_disparity: bool) -> np.ndarray:
    prediction = cv2.resize(
        prediction, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    if is_disparity:
        disparity = prediction
    else:
        disparity = np.zeros_like(prediction)
        np.divide(
            1.0,
            prediction,
            out=disparity,
            where=np.isfinite(prediction) & (prediction > 0),
        )
    gt_disparity = 1.0 / np.maximum(gt, 1e-6)
    valid = np.isfinite(gt) & (gt > 1e-3) & np.isfinite(disparity)
    scale, shift = robust_affine(
        [disparity], [gt_disparity], [valid], max_samples=50_000
    )
    aligned = scale * disparity + shift
    return np.where(aligned > 1e-8, 1.0 / aligned, 1e8).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--official-depth-pro", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metric_path = (
        args.official_depth_pro / "src" / "depth_pro" / "eval" / "boundary_metrics.py"
    )
    spec = importlib.util.spec_from_file_location("official_boundary_metrics", metric_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official boundary metric from {metric_path}")
    boundary_metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boundary_metrics)
    SI_boundary_F1 = boundary_metrics.SI_boundary_F1

    rows = []
    for sequence_dir in sorted(path for path in args.depth_root.iterdir() if path.is_dir()):
        sequence = sequence_dir.name
        depth_files = sorted(sequence_dir.glob("*.dpt"))[: args.max_frames]
        baseline = load_clip(
            args.baseline_root / sequence / "depths_metric.npz", "depths"
        )
        candidate = load_clip(args.candidate_root / f"{sequence}.npy", "depths")
        for index, depth_file in enumerate(depth_files):
            gt = read_sintel_array(depth_file, 1)
            baseline_depth = aligned_depth(baseline[index], gt, False)
            candidate_depth = aligned_depth(candidate[index], gt, True)
            rows.append(
                {
                    "sequence": sequence,
                    "frame": index,
                    "baseline_f1": float(SI_boundary_F1(baseline_depth, gt)),
                    "candidate_f1": float(SI_boundary_F1(candidate_depth, gt)),
                }
            )
        print(sequence, flush=True)
    summary = {
        "frames": len(rows),
        "baseline_boundary_f1": float(np.mean([row["baseline_f1"] for row in rows])),
        "candidate_boundary_f1": float(np.mean([row["candidate_f1"] for row in rows])),
        "rows": rows,
    }
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
