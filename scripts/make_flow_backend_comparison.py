#!/usr/bin/env python3
"""Compare final Farneback/RAFT and recursive/non-recursive variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.video import clip_percentile_range, load_depth_clip, normalize_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--farneback", required=True, type=Path)
    parser.add_argument("--farneback-recursive", required=True, type=Path)
    parser.add_argument("--raft", required=True, type=Path)
    parser.add_argument("--raft-recursive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--panel-width", type=int, default=280)
    return parser.parse_args()


def panel(image: np.ndarray, text: str, width: int) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    result = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(result, (0, 0), (width, 31), (0, 0, 0), -1)
    cv2.putText(result, text, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    original = load_depth_clip(args.original.resolve())[: args.max_frames]
    variants = [
        ("Original VDA", original),
        ("Farneback", load_depth_clip(args.farneback.resolve())[: args.max_frames]),
        ("Farneback recursive", load_depth_clip(args.farneback_recursive.resolve())[: args.max_frames]),
        ("RAFT-Small", load_depth_clip(args.raft.resolve())[: args.max_frames]),
        ("RAFT-Small recursive", load_depth_clip(args.raft_recursive.resolve())[: args.max_frames]),
    ]
    if any(clip.shape != original.shape for _, clip in variants):
        raise ValueError("all depth clips must have the same shape")
    low, high = clip_percentile_range(original, 1.0, 99.0)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for index in range(args.max_frames):
            rgb = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
            if rgb is None:
                raise RuntimeError(f"Could not read frame {index}")
            panels = [panel(rgb, f"RGB | frame {index:02d}", args.panel_width)]
            for name, clip in variants:
                color = cv2.applyColorMap(normalize_depth(clip[index], low, high), cv2.COLORMAP_INFERNO)
                panels.append(panel(color, name, args.panel_width))
            row = np.concatenate(panels, axis=1)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (row.shape[1], row.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {output}")
            writer.write(row)
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
