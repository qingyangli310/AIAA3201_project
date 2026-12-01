#!/usr/bin/env python3
"""Run scale/shift, bidirectional, boundary, and multi-frame ablations."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.advanced_temporal_fusion import AdvancedFusionConfig, fuse_advanced_clip
from aiaa3201.temporal_fusion import FusionConfig, fuse_depth_clip, resize_gray
from aiaa3201.video import load_depth_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--flow-pairs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    parser.add_argument("--boundary-dilation", type=int, default=3)
    parser.add_argument("--temporal-decay", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    depths = np.asarray(load_depth_clip(args.depths.resolve())[: args.max_frames], np.float32)
    height, width = depths.shape[1:]
    gray = []
    for index in range(args.max_frames):
        image = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
        if image is None:
            raise FileNotFoundError(f"frame {index}")
        gray.append(resize_gray(image, width, height))
    with np.load(args.flow_pairs.resolve()) as archive:
        backward = np.asarray(archive["current_to_previous"], np.float32)
        forward = np.asarray(archive["previous_to_current"], np.float32)
    pairs = list(zip(backward, forward))
    base = FusionConfig(
        alpha=args.alpha,
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )
    baseline, _, baseline_timing = fuse_depth_clip(
        depths, gray, base, flow_pairs=pairs, recursive_history=False
    )
    variants = {
        "scale_shift": AdvancedFusionConfig(
            scale_shift=True, bidirectional=False, boundary_protection=False
        ),
        "bidirectional": AdvancedFusionConfig(
            scale_shift=False, bidirectional=True, boundary_protection=False
        ),
        "full_radius1": AdvancedFusionConfig(
            scale_shift=True,
            bidirectional=True,
            boundary_protection=True,
            boundary_dilation=args.boundary_dilation,
        ),
        "full_radius2": AdvancedFusionConfig(
            scale_shift=True,
            bidirectional=True,
            boundary_protection=True,
            radius=2,
            temporal_decay=args.temporal_decay,
            boundary_dilation=args.boundary_dilation,
        ),
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "current_adaptive.npy", baseline["adaptive_fusion"])
    summary: dict[str, object] = {
        "frames": args.max_frames,
        "base_configuration": asdict(base),
        "current_baseline_timing": baseline_timing,
        "variants": {},
        "warning": (
            "Generation does not establish improvement. Evaluate all arrays under a fixed "
            "independent flow/mask and inspect difficult-frame videos and ground truth."
        ),
    }
    for name, config in variants.items():
        clip, records = fuse_advanced_clip(depths, gray, pairs, base, config)
        np.save(output / f"{name}.npy", clip)
        with (output / f"{name}_frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary["variants"][name] = {
            "configuration": asdict(config),
            "mean_scale": float(np.mean([row["mean_scale"] for row in records])),
            "mean_shift": float(np.mean([row["mean_shift"] for row in records])),
            "mean_reliable_fraction": float(
                np.mean([row["reliable_fraction_across_neighbors"] for row in records])
            ),
            "mean_protected_fraction": float(
                np.mean([row["protected_fraction_across_neighbors"] for row in records])
            ),
        }
    (output / "generation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
