#!/usr/bin/env python3
"""Create a depth-aware background-blur comparison video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.video import clip_percentile_range, load_depth_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--original-depths", required=True, type=Path)
    parser.add_argument("--improved-depths", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--focus-threshold", type=float, default=0.45)
    parser.add_argument("--transition-width", type=float, default=0.12)
    parser.add_argument("--blur-kernel", type=int, default=31)
    parser.add_argument("--panel-width", type=int, default=480)
    return parser.parse_args()


def depth_blur(
    image: np.ndarray,
    depth: np.ndarray,
    low: float,
    high: float,
    focus_threshold: float,
    transition_width: float,
    blur_kernel: int,
) -> np.ndarray:
    normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
    sharp_mask = np.clip(
        (normalized - focus_threshold) / max(transition_width, 1e-6) + 0.5,
        0.0,
        1.0,
    )
    sharp_mask = cv2.resize(sharp_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    sharp_mask = cv2.GaussianBlur(sharp_mask, (0, 0), 2.0)[..., None]
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
    return np.rint(sharp_mask * image + (1.0 - sharp_mask) * blurred).astype(np.uint8)


def panel(image: np.ndarray, label: str, width: int) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    result = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(result, (0, 0), (width, 34), (0, 0, 0), -1)
    cv2.putText(result, label, (9, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    if args.blur_kernel <= 0 or args.blur_kernel % 2 == 0:
        raise ValueError("blur-kernel must be a positive odd integer")
    original = load_depth_clip(args.original_depths.resolve())[: args.max_frames]
    improved = load_depth_clip(args.improved_depths.resolve())[: args.max_frames]
    if original.shape != improved.shape:
        raise ValueError("depth clips must have the same shape")
    low, high = clip_percentile_range(original, 1.0, 99.0)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for index in range(args.max_frames):
            image = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
            if image is None:
                raise RuntimeError(f"Could not read frame {index}")
            original_blur = depth_blur(image, original[index], low, high, args.focus_threshold, args.transition_width, args.blur_kernel)
            improved_blur = depth_blur(image, improved[index], low, high, args.focus_threshold, args.transition_width, args.blur_kernel)
            row = np.concatenate(
                [
                    panel(image, f"RGB | frame {index:02d}", args.panel_width),
                    panel(original_blur, "Original VDA blur", args.panel_width),
                    panel(improved_blur, "Adaptive-fusion blur", args.panel_width),
                ],
                axis=1,
            )
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (row.shape[1], row.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {output}")
            writer.write(row)
    finally:
        if writer is not None:
            writer.release()
    record = {
        "frames": args.max_frames,
        "fps": args.fps,
        "depth_type": "relative",
        "unit": "none",
        "fixed_original_vda_range": [low, high],
        "focus_threshold_normalized": args.focus_threshold,
        "transition_width": args.transition_width,
        "blur_kernel": args.blur_kernel,
        "output": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
