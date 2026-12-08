#!/usr/bin/env python3
"""Run visibility-gated bidirectional fusion with optional same-layer sampling."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.advanced_temporal_fusion import AdvancedFusionConfig, fuse_advanced_clip
from aiaa3201.temporal_fusion import FusionConfig, remap_with_flow, resize_gray
from aiaa3201.video import load_depth_clip


def resize_flow_clip(flow: np.ndarray, width: int, height: int) -> np.ndarray:
    if flow.shape[1:3] == (height, width):
        return flow
    source_height, source_width = flow.shape[1:3]
    resized = []
    for field in flow:
        value = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
        value[..., 0] *= width / source_width
        value[..., 1] *= height / source_height
        resized.append(value)
    return np.asarray(resized, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--flow-pairs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    parser.add_argument("--same-layer-warp", action="store_true",
                        help="Avoid averaging foreground and background when warping inverse depth")
    parser.add_argument("--boundary-protection", action="store_true")
    parser.add_argument("--boundary-weight-scale", type=float, default=0.5)
    parser.add_argument("--boundary-dilation", type=int, default=3)
    parser.add_argument("--depth-ratio-boundary", type=float, default=0.0)
    parser.add_argument("--rgb-boundary-threshold", type=float, default=0.12)
    parser.add_argument("--depth-boundary-threshold", type=float, default=0.08)
    parser.add_argument("--flow-boundary-threshold", type=float, default=1.0)
    parser.add_argument("--exclude-fb-boundary", action="store_true")
    parser.add_argument("--motion-scale-pixels", type=float, default=0.0)
    args = parser.parse_args()

    depths = np.asarray(load_depth_clip(args.depths)[: args.max_frames], np.float32)
    frame_count = len(depths)
    height, width = depths.shape[1:]
    gray = []
    frame_paths = sorted(args.frames.glob("*.png"))[:frame_count]
    if len(frame_paths) != frame_count:
        raise FileNotFoundError(
            f"Expected {frame_count} PNG frames in {args.frames}, found {len(frame_paths)}"
        )
    for frame_path in frame_paths:
        image = cv2.imread(str(frame_path))
        if image is None:
            raise FileNotFoundError(frame_path)
        gray.append(resize_gray(image, width, height))
    with np.load(args.flow_pairs) as archive:
        backward = np.asarray(archive["current_to_previous"], np.float32)
        forward = np.asarray(archive["previous_to_current"], np.float32)
    backward = resize_flow_clip(backward, width, height)
    forward = resize_flow_clip(forward, width, height)
    base = FusionConfig(
        alpha=args.alpha,
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )
    advanced = AdvancedFusionConfig(
        scale_shift=False,
        bidirectional=True,
        boundary_protection=args.boundary_protection,
        boundary_weight_scale=args.boundary_weight_scale,
        boundary_dilation=args.boundary_dilation,
        depth_ratio_boundary=args.depth_ratio_boundary,
        rgb_boundary_threshold=args.rgb_boundary_threshold,
        depth_boundary_threshold=args.depth_boundary_threshold,
        flow_boundary_threshold=args.flow_boundary_threshold,
        include_fb_boundary=not args.exclude_fb_boundary,
        motion_scale_pixels=args.motion_scale_pixels,
    )
    flow_pairs = list(zip(backward, forward, strict=True))
    if args.same_layer_warp:
        from aiaa3201.edge_aware_warp import warp_same_layer

        sampling = dict(edge_ratio=1.15, match_ratio=1.15, min_layer_weight=0.25,
                        depth_floor=max(1e-5, float(np.percentile(depths, 99)) * 1e-3))

        def sample_depth(neighbor, flow, current):
            warped, valid, _ = warp_same_layer(neighbor, flow, current, remap=remap_with_flow, **sampling)
            return warped, valid

        clip, records = fuse_advanced_clip(depths, gray, flow_pairs, base, advanced, depth_sampler=sample_depth)
    else:
        clip, records = fuse_advanced_clip(depths, gray, flow_pairs, base, advanced)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, clip)
    metadata = {
        "frames": int(len(clip)),
        "base_configuration": asdict(base),
        "advanced_configuration": asdict(advanced),
        "mean_reliable_fraction": float(
            np.mean([row["reliable_fraction_across_neighbors"] for row in records])
        ),
        "frame_records": records,
    }
    if args.same_layer_warp:
        metadata["same_layer_sampling"] = sampling
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
