#!/usr/bin/env python3
"""Evaluate all fusion outputs under one fixed flow and reliability mask."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.temporal_fusion import (
    FusionConfig,
    aligned_change,
    farneback_flow,
    reliability_weight,
    resize_gray,
)
from aiaa3201.video import clip_percentile_range, load_depth_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method in NAME=PATH form; may be repeated",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--flow-pairs", type=Path)
    parser.add_argument("--evaluator", default="farneback")
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    parser.add_argument("--edge-percentile", type=float, default=90.0)
    return parser.parse_args()


def parse_methods(entries: list[str], frames: int) -> dict[str, np.ndarray]:
    methods = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected NAME=PATH, got {entry!r}")
        name, path = entry.split("=", 1)
        if not name or name in methods:
            raise ValueError(f"Invalid or duplicate method name: {name!r}")
        methods[name] = load_depth_clip(Path(path).resolve())[:frames]
    return methods


def gradient_magnitude(depth: np.ndarray, scale: float) -> np.ndarray:
    normalized = np.asarray(depth, dtype=np.float32) / max(scale, 1e-6)
    dx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(dx, dy)


def main() -> None:
    args = parse_args()
    original = load_depth_clip(args.original.resolve())[: args.max_frames]
    methods = parse_methods(args.method, args.max_frames)
    methods = {"original_vda": original, **methods}
    if any(clip.shape != original.shape for clip in methods.values()):
        raise ValueError("all method clips must match the original shape")
    height, width = original.shape[1:]
    low, high = clip_percentile_range(original, 1.0, 99.0)
    depth_scale = high - low
    config = FusionConfig(
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )

    frames = []
    for index in range(args.max_frames):
        image = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
        if image is None:
            raise RuntimeError(f"Could not read frame {index}")
        frames.append(resize_gray(image, width, height))

    precomputed = None
    if args.flow_pairs:
        with np.load(args.flow_pairs.resolve()) as archive:
            precomputed = (
                np.asarray(archive["current_to_previous"], dtype=np.float32),
                np.asarray(archive["previous_to_current"], dtype=np.float32),
            )

    transition_rows = []
    for index in range(1, args.max_frames):
        if precomputed is None:
            current_to_previous = farneback_flow(frames[index], frames[index - 1], config)
            previous_to_current = farneback_flow(frames[index - 1], frames[index], config)
        else:
            current_to_previous = precomputed[0][index - 1]
            previous_to_current = precomputed[1][index - 1]
        _, diagnostics = reliability_weight(
            frames[index],
            frames[index - 1],
            original[index],
            original[index - 1],
            current_to_previous,
            previous_to_current,
            depth_scale,
            config,
        )
        row: dict[str, float | int] = {
            "from_frame": index - 1,
            "to_frame": index,
            "valid_fraction": float(np.mean(diagnostics["valid"])),
            "reliable_fraction": float(np.mean(diagnostics["reliable"])),
        }
        for name, clip in methods.items():
            row[f"{name}_change_valid"] = aligned_change(
                clip[index], clip[index - 1], current_to_previous, diagnostics["valid"], depth_scale
            )
            row[f"{name}_change_reliable"] = aligned_change(
                clip[index], clip[index - 1], current_to_previous, diagnostics["reliable"], depth_scale
            )
        transition_rows.append(row)

    spatial = {}
    for name, clip in methods.items():
        edge_ratios = []
        deviations = []
        for index in range(args.max_frames):
            original_gradient = gradient_magnitude(original[index], depth_scale)
            method_gradient = gradient_magnitude(clip[index], depth_scale)
            threshold = np.percentile(original_gradient, args.edge_percentile)
            edge_mask = original_gradient >= threshold
            denominator = float(np.mean(original_gradient[edge_mask]))
            edge_ratios.append(float(np.mean(method_gradient[edge_mask])) / max(denominator, 1e-9))
            deviations.append(float(np.mean(np.abs(clip[index] - original[index])) / depth_scale))
        spatial[name] = {
            "mean_original_edge_gradient_ratio": float(np.mean(edge_ratios)),
            "mean_normalized_abs_deviation_from_original": float(np.mean(deviations)),
        }

    original_valid = np.asarray([r["original_vda_change_valid"] for r in transition_rows], dtype=np.float64)
    original_reliable = np.asarray([r["original_vda_change_reliable"] for r in transition_rows], dtype=np.float64)
    summaries = {}
    for name in methods:
        valid = np.asarray([r[f"{name}_change_valid"] for r in transition_rows], dtype=np.float64)
        reliable = np.asarray([r[f"{name}_change_reliable"] for r in transition_rows], dtype=np.float64)
        summaries[name] = {
            "mean_aligned_change_valid": float(np.nanmean(valid)),
            "mean_aligned_change_reliable": float(np.nanmean(reliable)),
            "valid_reduction_vs_original_percent": float((1.0 - np.nanmean(valid) / np.nanmean(original_valid)) * 100.0),
            "reliable_reduction_vs_original_percent": float((1.0 - np.nanmean(reliable) / np.nanmean(original_reliable)) * 100.0),
            **spatial[name],
        }

    result = {
        "evaluator": args.evaluator,
        "flow_pairs_file": str(args.flow_pairs.resolve()) if args.flow_pairs else None,
        "shared_reliability_mask_source": "original_vda",
        "frames": args.max_frames,
        "mean_valid_fraction": float(np.mean([r["valid_fraction"] for r in transition_rows])),
        "mean_reliable_fraction": float(np.mean([r["reliable_fraction"] for r in transition_rows])),
        "edge_percentile": args.edge_percentile,
        "warning": "Flow-aligned change is diagnostic only; edge ratio checks spatial smoothing but is not ground-truth accuracy.",
        "methods": summaries,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(transition_rows[0]))
        writer.writeheader()
        writer.writerows(transition_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
