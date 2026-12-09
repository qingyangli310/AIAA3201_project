#!/usr/bin/env python3
"""Compare clip-normalized adjacent changes for two relative-depth methods.

This is a diagnostic, not an accuracy metric. Camera motion, object motion,
occlusion, and model instability all contribute to adjacent-frame changes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from aiaa3201.video import (
    clip_percentile_range,
    load_depth_clip,
    validate_depth_clip,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framewise-depths", required=True, type=Path)
    parser.add_argument("--video-depths", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", required=True, type=int)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def normalized_adjacent_change(
    clip: np.ndarray, low_percentile: float, high_percentile: float
) -> tuple[np.ndarray, tuple[float, float]]:
    low, high = clip_percentile_range(clip, low_percentile, high_percentile)
    normalized = np.clip((clip - low) / (high - low), 0.0, 1.0)
    changes = np.mean(np.abs(np.diff(normalized, axis=0)), axis=(1, 2))
    return changes.astype(np.float64), (low, high)


def method_summary(
    changes: np.ndarray, value_range: tuple[float, float], top_k: int
) -> dict[str, object]:
    order = np.argsort(changes)[::-1][: min(top_k, changes.size)]
    return {
        "fixed_raw_range": [float(value_range[0]), float(value_range[1])],
        "mean_adjacent_normalized_abs_change": float(changes.mean()),
        "median_adjacent_normalized_abs_change": float(np.median(changes)),
        "largest_transitions": [
            {
                "from_frame": int(index),
                "to_frame": int(index + 1),
                "mean_normalized_abs_change": float(changes[index]),
            }
            for index in order
        ],
    }


def main() -> None:
    args = parse_args()
    if args.max_frames < 2:
        raise ValueError("At least two frames are required")
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")

    framewise = validate_depth_clip(
        load_depth_clip(args.framewise_depths), args.max_frames
    )
    video = validate_depth_clip(load_depth_clip(args.video_depths), args.max_frames)
    framewise_change, framewise_range = normalized_adjacent_change(
        framewise, args.low_percentile, args.high_percentile
    )
    video_change, video_range = normalized_adjacent_change(
        video, args.low_percentile, args.high_percentile
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "temporal_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "from_frame",
                "to_frame",
                "framewise_normalized_abs_change",
                "video_normalized_abs_change",
            ]
        )
        for index, (framewise_value, video_value) in enumerate(
            zip(framewise_change, video_change)
        ):
            writer.writerow(
                [
                    index,
                    index + 1,
                    f"{framewise_value:.9f}",
                    f"{video_value:.9f}",
                ]
            )

    ratio = float(video_change.mean() / framewise_change.mean())
    summary = {
        "warning": (
            "Diagnostic only; camera motion, object motion, and occlusion are not "
            "separated from model instability. A lower value is not accuracy."
        ),
        "frames": args.max_frames,
        "normalization": "fixed_clip_percentile_per_method",
        "low_percentile": args.low_percentile,
        "high_percentile": args.high_percentile,
        "framewise": method_summary(framewise_change, framewise_range, args.top_k),
        "video": method_summary(video_change, video_range, args.top_k),
        "video_to_framewise_mean_change_ratio": ratio,
        "per_transition_file": str(csv_path),
    }
    output_path = args.output_dir / "temporal_comparison.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
