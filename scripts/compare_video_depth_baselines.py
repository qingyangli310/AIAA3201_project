#!/usr/bin/env python3
"""Compare heterogeneous video-depth methods under one flow protocol.

Each input is converted to proximity and normalized once per complete clip by
its global 1st--99th percentile range. No per-frame fitting is used, so temporal
scale changes are not hidden. The output is a diagnostic, not an accuracy claim.
"""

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
from aiaa3201.video import load_depth_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--reference-vda", required=True, type=Path)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="NAME=PATH=DOMAIN, where DOMAIN is proximity or metric_depth",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--flow-pairs", type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    return parser.parse_args()


def resize_clip(clip: np.ndarray, height: int, width: int) -> np.ndarray:
    if clip.shape[1:] == (height, width):
        return clip.astype(np.float32, copy=False)
    return np.stack(
        [cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR) for frame in clip]
    ).astype(np.float32)


def normalize_clip(clip: np.ndarray, domain: str) -> tuple[np.ndarray, list[float]]:
    values = np.asarray(clip, dtype=np.float32)
    if domain == "metric_depth":
        proximity = np.zeros_like(values)
        np.divide(
            1.0,
            values,
            out=proximity,
            where=np.isfinite(values) & (values > 0),
        )
    elif domain == "proximity":
        proximity = values.copy()
    else:
        raise ValueError(f"Unsupported domain {domain!r}")
    finite = proximity[np.isfinite(proximity)]
    low, high = np.percentile(finite, [1.0, 99.0])
    normalized = np.clip((proximity - low) / max(high - low, 1e-12), 0.0, 1.0)
    return normalized.astype(np.float32), [float(low), float(high)]


def main() -> None:
    args = parse_args()
    reference = load_depth_clip(args.reference_vda.resolve())[: args.max_frames]
    height, width = reference.shape[1:]
    reference, reference_range = normalize_clip(reference, "proximity")
    methods: dict[str, np.ndarray] = {"original_vda": reference}
    ranges = {"original_vda": reference_range}
    domains = {"original_vda": "proximity"}
    for entry in args.method:
        try:
            name, path, domain = entry.split("=", 2)
        except ValueError as exc:
            raise ValueError(f"Expected NAME=PATH=DOMAIN, got {entry!r}") from exc
        if name in methods:
            raise ValueError(f"Duplicate method name {name!r}")
        clip = load_depth_clip(Path(path).resolve())[: args.max_frames]
        if len(clip) != len(reference):
            raise ValueError(f"{name} has {len(clip)} frames; expected {len(reference)}")
        clip = resize_clip(clip, height, width)
        methods[name], ranges[name] = normalize_clip(clip, domain)
        domains[name] = domain

    config = FusionConfig(
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )
    frames = []
    for index in range(len(reference)):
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

    rows = []
    for index in range(1, len(reference)):
        if precomputed is None:
            backward = farneback_flow(frames[index], frames[index - 1], config)
            forward = farneback_flow(frames[index - 1], frames[index], config)
        else:
            backward, forward = precomputed[0][index - 1], precomputed[1][index - 1]
        _, diagnostics = reliability_weight(
            frames[index],
            frames[index - 1],
            reference[index],
            reference[index - 1],
            backward,
            forward,
            1.0,
            config,
        )
        row: dict[str, float | int] = {
            "from_frame": index - 1,
            "to_frame": index,
            "valid_fraction": float(np.mean(diagnostics["valid"])),
            "reference_reliable_fraction": float(np.mean(diagnostics["reliable"])),
        }
        for name, clip in methods.items():
            row[f"{name}_change_valid"] = aligned_change(
                clip[index], clip[index - 1], backward, diagnostics["valid"], 1.0
            )
            row[f"{name}_change_reference_reliable"] = aligned_change(
                clip[index], clip[index - 1], backward, diagnostics["reliable"], 1.0
            )
        rows.append(row)

    summaries = {}
    for name in methods:
        valid = np.asarray([row[f"{name}_change_valid"] for row in rows])
        reliable = np.asarray(
            [row[f"{name}_change_reference_reliable"] for row in rows]
        )
        summaries[name] = {
            "input_domain": domains[name],
            "global_input_percentiles_1_99": ranges[name],
            "mean_flow_aligned_change_valid": float(np.nanmean(valid)),
            "mean_flow_aligned_change_reference_reliable": float(np.nanmean(reliable)),
        }
    result = {
        "frames": len(reference),
        "normalization": "global per-clip proximity percentiles 1--99; no per-frame fitting",
        "reliability_mask_source": "original_vda",
        "warning": (
            "Cross-model flow-aligned change is a scale-normalized temporal diagnostic, not "
            "ground-truth depth accuracy. Metric accuracy must be evaluated separately."
        ),
        "methods": summaries,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
