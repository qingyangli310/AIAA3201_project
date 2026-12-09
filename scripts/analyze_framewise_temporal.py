#!/usr/bin/env python3
"""Produce a diagnostic summary of adjacent frame-wise depth changes.

This is not a temporal-accuracy metric: camera and object motion are not
separated from model flicker. It only helps identify transitions for visual
inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from aiaa3201.video import load_depth_clip, validate_depth_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", required=True, type=int)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    depths = validate_depth_clip(load_depth_clip(args.depths), args.max_frames)
    if args.max_frames < 2:
        raise ValueError("At least two frames are required")
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")

    adjacent_change = np.mean(np.abs(np.diff(depths, axis=0)), axis=(1, 2))
    order = np.argsort(adjacent_change)[::-1]
    largest = order[: min(args.top_k, len(order))]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "adjacent_frame_change.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["from_frame", "to_frame", "mean_raw_abs_change"])
        for index, value in enumerate(adjacent_change):
            writer.writerow([index, index + 1, f"{float(value):.9f}"])

    summary = {
        "warning": (
            "Diagnostic only; camera and object motion are not separated from "
            "frame-wise model flicker."
        ),
        "depth_type": "relative",
        "unit": "none",
        "frames": args.max_frames,
        "mean_adjacent_raw_abs_change": float(adjacent_change.mean()),
        "median_adjacent_raw_abs_change": float(np.median(adjacent_change)),
        "largest_transitions": [
            {
                "from_frame": int(index),
                "to_frame": int(index + 1),
                "mean_raw_abs_change": float(adjacent_change[index]),
            }
            for index in largest
        ],
        "per_transition_file": str(csv_path),
    }
    summary_path = args.output_dir / "temporal_diagnostic.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
