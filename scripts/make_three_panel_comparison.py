#!/usr/bin/env python3
"""Create RGB + frame-wise + video-depth comparison with frozen ranges."""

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
    parser.add_argument("--framewise-depths", required=True, type=Path)
    parser.add_argument("--video-depths", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    return parser.parse_args()


def add_label(cv2: object, image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required: pip install -e .") from exc

    paths = frame_paths(args.frames, args.max_frames)
    framewise = validate_depth_clip(
        load_depth_clip(args.framewise_depths), args.max_frames
    )
    video = validate_depth_clip(load_depth_clip(args.video_depths), args.max_frames)
    framewise_range = clip_percentile_range(
        framewise, args.low_percentile, args.high_percentile
    )
    video_range = clip_percentile_range(
        video, args.low_percentile, args.high_percentile
    )

    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Could not read frame: {paths[0]}")
    height, width = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width * 3, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {args.output}")

    try:
        for index, path in enumerate(paths):
            rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if rgb is None:
                raise RuntimeError(f"Could not read frame: {path}")
            da = framewise[index]
            vda = video[index]
            if da.shape != (height, width):
                da = cv2.resize(da, (width, height), interpolation=cv2.INTER_LINEAR)
            if vda.shape != (height, width):
                vda = cv2.resize(vda, (width, height), interpolation=cv2.INTER_LINEAR)
            da_color = cv2.applyColorMap(
                normalize_depth(da, *framewise_range), cv2.COLORMAP_INFERNO
            )
            vda_color = cv2.applyColorMap(
                normalize_depth(vda, *video_range), cv2.COLORMAP_INFERNO
            )
            add_label(cv2, rgb, f"RGB - frame {index:03d}")
            add_label(cv2, da_color, "Depth Anything V2-S - relative")
            add_label(cv2, vda_color, "Video Depth Anything-S - relative")
            writer.write(cv2.hconcat([rgb, da_color, vda_color]))
    finally:
        writer.release()

    metadata = {
        "frames": args.max_frames,
        "fps": args.fps,
        "normalization": "fixed_clip_percentile_per_method",
        "low_percentile": args.low_percentile,
        "high_percentile": args.high_percentile,
        "framewise_range": framewise_range,
        "video_range": video_range,
        "color_map": "OpenCV COLORMAP_INFERNO",
        "depth_type": "relative",
        "shared_metric_scale": False,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved three-panel comparison to {args.output}")


if __name__ == "__main__":
    main()

