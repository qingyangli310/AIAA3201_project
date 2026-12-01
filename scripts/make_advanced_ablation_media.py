#!/usr/bin/env python3
"""Create fixed-range video/contact-sheet media for the advanced ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.video import clip_percentile_range, load_depth_clip, normalize_depth


METHODS = (
    ("original", "Original VDA"),
    ("current", "Current adaptive"),
    ("scale-shift", "+ robust scale/shift"),
    ("bidirectional", "+ t-1 and t+1"),
    ("full", "Full radius-2"),
)


def panel(image: np.ndarray, label: str, width: int) -> np.ndarray:
    height = round(image.shape[0] * width / image.shape[1])
    result = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(result, (0, 0), (width, 30), (0, 0, 0), -1)
    cv2.putText(
        result, label, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--scale-shift", required=True, type=Path)
    parser.add_argument("--bidirectional", required=True, type=Path)
    parser.add_argument("--full", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--panel-width", type=int, default=280)
    parser.add_argument("--diagnostic-frames", type=int, nargs="+", default=[30, 55, 56, 65, 66])
    args = parser.parse_args()
    clips = {
        key: np.asarray(load_depth_clip(getattr(args, key.replace("-", "_")))[: args.max_frames])
        for key, _ in METHODS
    }
    low, high = clip_percentile_range(clips["original"], 1.0, 99.0)

    def row(index: int) -> np.ndarray:
        rgb = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
        if rgb is None:
            raise FileNotFoundError(f"frame {index}")
        parts = [panel(rgb, f"RGB | frame {index}", args.panel_width)]
        for key, label in METHODS:
            color = cv2.applyColorMap(
                normalize_depth(clips[key][index], low, high), cv2.COLORMAP_INFERNO
            )
            parts.append(panel(color, label, args.panel_width))
        return np.concatenate(parts, axis=1)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    first = row(0)
    writer = cv2.VideoWriter(
        str(output / "advanced_ablation.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps, (first.shape[1], first.shape[0]),
    )
    writer.write(first)
    for index in range(1, args.max_frames):
        writer.write(row(index))
    writer.release()
    selected = [row(index) for index in args.diagnostic_frames if 0 <= index < args.max_frames]
    cv2.imwrite(
        str(output / "advanced_difficult_frames.jpg"), np.concatenate(selected, axis=0),
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )


if __name__ == "__main__":
    main()
