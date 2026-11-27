#!/usr/bin/env python3
"""Visualize flow reliability and fusion behavior on difficult transitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.temporal_fusion import (
    FusionConfig,
    farneback_flow,
    reliability_weight,
    resize_gray,
)
from aiaa3201.video import clip_percentile_range, load_depth_clip, normalize_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--improved-depths", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--flow-pairs", type=Path)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    parser.add_argument("--panel-width", type=int, default=320)
    parser.add_argument("--transitions", type=int, nargs="+", default=[30, 55, 56, 65, 66])
    return parser.parse_args()


def heatmap(values: np.ndarray, maximum: float) -> np.ndarray:
    normalized = np.clip(values / max(maximum, 1e-6), 0.0, 1.0)
    return cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def label(image: np.ndarray, text: str, width: int) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (0, 0), (width, 29), (0, 0, 0), -1)
    cv2.putText(panel, text, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    args = parse_args()
    original = load_depth_clip(args.depths.resolve())
    improved = load_depth_clip(args.improved_depths.resolve())
    if original.shape != improved.shape:
        raise ValueError("original and improved depth clips must have the same shape")
    height, width = original.shape[1:]
    low, high = clip_percentile_range(original, 1.0, 99.0)
    depth_scale = high - low
    config = FusionConfig(
        alpha=args.alpha,
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )
    precomputed = None
    if args.flow_pairs:
        with np.load(args.flow_pairs.resolve()) as archive:
            precomputed = (
                np.asarray(archive["current_to_previous"], dtype=np.float32),
                np.asarray(archive["previous_to_current"], dtype=np.float32),
            )

    rows = []
    for index in args.transitions:
        previous_bgr = cv2.imread(str(args.frames / f"{index - 1:06d}.png"))
        current_bgr = cv2.imread(str(args.frames / f"{index:06d}.png"))
        if previous_bgr is None or current_bgr is None:
            raise RuntimeError(f"Could not read transition ending at frame {index}")
        previous_gray = resize_gray(previous_bgr, width, height)
        current_gray = resize_gray(current_bgr, width, height)
        if precomputed is None:
            current_to_previous = farneback_flow(current_gray, previous_gray, config)
            previous_to_current = farneback_flow(previous_gray, current_gray, config)
        else:
            current_to_previous = precomputed[0][index - 1]
            previous_to_current = precomputed[1][index - 1]
        weight, diagnostics = reliability_weight(
            current_gray,
            previous_gray,
            original[index],
            original[index - 1],
            current_to_previous,
            previous_to_current,
            depth_scale,
            config,
        )
        flow_magnitude = np.linalg.norm(current_to_previous, axis=2)
        original_color = cv2.applyColorMap(normalize_depth(original[index], low, high), cv2.COLORMAP_INFERNO)
        improved_color = cv2.applyColorMap(normalize_depth(improved[index], low, high), cv2.COLORMAP_INFERNO)
        difference = np.abs(improved[index] - original[index]) / max(depth_scale, 1e-6)
        panels = [
            label(current_bgr, f"RGB | frame {index}", args.panel_width),
            label(heatmap(flow_magnitude, 20.0), "Flow magnitude (0-20 px)", args.panel_width),
            label(heatmap(diagnostics["fb_error"], config.fb_threshold), "FB error / threshold", args.panel_width),
            label(heatmap(diagnostics["photo_error"], config.photo_threshold), "Photometric error", args.panel_width),
            label(heatmap(diagnostics["depth_error"], config.depth_threshold), "Depth residual", args.panel_width),
            label(heatmap(weight, config.alpha), "History weight", args.panel_width),
            label(original_color, "Original VDA", args.panel_width),
            label(improved_color, "Adaptive fusion", args.panel_width),
            label(heatmap(difference, 0.05), "Absolute output change", args.panel_width),
        ]
        rows.append(np.concatenate(panels, axis=1))
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output.resolve()), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f"Could not write {args.output}")


if __name__ == "__main__":
    main()
