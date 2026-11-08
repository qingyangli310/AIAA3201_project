#!/usr/bin/env python3
"""Create a fixed-normalization RGB/depth comparison video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aiaa3201.video import (
    clip_percentile_range,
    frame_paths,
    load_depth_clip,
    normalize_depth,
    validate_depth_clip,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        help="Optional directory for fixed-range per-frame color PNGs",
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--max-frames", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required: pip install -e .") from exc

    paths = frame_paths(args.frames, args.max_frames)
    depths = validate_depth_clip(load_depth_clip(args.depths), args.max_frames)
    low, high = clip_percentile_range(
        depths, args.low_percentile, args.high_percentile
    )

    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Could not read frame: {paths[0]}")
    height, width = first.shape[:2]
    margin = 24
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.visualization_dir is not None:
        args.visualization_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width * 2 + margin, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {args.output}")

    try:
        for index, (frame_path, depth) in enumerate(zip(paths, depths)):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Could not read frame: {frame_path}")
            if depth.shape != (height, width):
                depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
            normalized = normalize_depth(depth, low, high)
            colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
            if args.visualization_dir is not None:
                destination = args.visualization_dir / f"{index:06d}_color.png"
                if not cv2.imwrite(str(destination), colored):
                    raise RuntimeError(f"Could not write visualization: {destination}")
            cv2.putText(
                frame,
                f"RGB frame {index:03d}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                colored,
                f"{args.label} - relative depth",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            separator = np.full((height, margin, 3), 255, dtype=np.uint8)
            writer.write(cv2.hconcat([frame, separator, colored]))
    finally:
        writer.release()

    metadata = {
        "label": args.label,
        "depth_type": "relative",
        "unit": "none",
        "frames": args.max_frames,
        "fps": args.fps,
        "normalization": "fixed_clip_percentile",
        "low_percentile": args.low_percentile,
        "high_percentile": args.high_percentile,
        "low_value": low,
        "high_value": high,
        "color_map": "OpenCV COLORMAP_INFERNO",
        "visualization_directory": (
            str(args.visualization_dir) if args.visualization_dir is not None else None
        ),
        "depth_source": str(args.depths),
        "frame_source": str(args.frames),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved comparison video to {args.output}")


if __name__ == "__main__":
    main()

