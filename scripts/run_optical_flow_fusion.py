#!/usr/bin/env python3
"""Run the 70-frame Farneback temporal-fusion ablation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.temporal_fusion import FusionConfig, fuse_depth_clip, resize_gray
from aiaa3201.video import clip_percentile_range, load_depth_clip, normalize_depth


METHODS = (
    ("original_vda", "Original VDA"),
    ("direct_average", "Direct average"),
    ("flow_unfiltered", "Flow, no filtering"),
    ("adaptive_fusion", "Adaptive fusion"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--depths", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--photo-threshold", type=float, default=0.08)
    parser.add_argument("--depth-threshold", type=float, default=0.08)
    parser.add_argument("--panel-width", type=int, default=320)
    parser.add_argument(
        "--flow-pairs",
        type=Path,
        help="Optional NPZ containing current_to_previous and previous_to_current",
    )
    parser.add_argument("--flow-backend", default="farneback")
    parser.add_argument("--recursive-history", action="store_true")
    parser.add_argument("--skip-arrays", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument(
        "--diagnostic-frames",
        type=int,
        nargs="+",
        default=[30, 55, 56, 65, 66],
    )
    return parser.parse_args()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def ordered_frames(directory: Path, count: int) -> list[Path]:
    paths = [directory / f"{index:06d}.png" for index in range(count)]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} frames, first: {missing[0]}")
    return paths


def colorize(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    normalized = normalize_depth(depth, low, high)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)


def labeled_panel(image: np.ndarray, label: str, width: int) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (width, 31), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, panel, 0.38, 0.0, panel)
    cv2.putText(
        panel,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def make_row(
    rgb: np.ndarray,
    clips: dict[str, np.ndarray],
    index: int,
    low: float,
    high: float,
    panel_width: int,
) -> np.ndarray:
    panels = [labeled_panel(rgb, f"RGB | frame {index:02d}", panel_width)]
    for key, label in METHODS:
        panels.append(
            labeled_panel(colorize(clips[key][index], low, high), label, panel_width)
        )
    return np.concatenate(panels, axis=1)


def write_media(
    frames: list[np.ndarray],
    clips: dict[str, np.ndarray],
    output_dir: Path,
    fps: float,
    low: float,
    high: float,
    panel_width: int,
    diagnostic_frames: list[int],
) -> None:
    first = make_row(frames[0], clips, 0, low, high, panel_width)
    height, width = first.shape[:2]
    video_path = output_dir / "ablation_comparison.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {video_path}")
    try:
        writer.write(first)
        for index in range(1, len(frames)):
            writer.write(
                make_row(
                    frames[index], clips, index, low, high, panel_width
                )
            )
    finally:
        writer.release()

    diagnostic_rows = [
        make_row(frames[index], clips, index, low, high, panel_width)
        for index in diagnostic_frames
        if 0 <= index < len(frames)
    ]
    if diagnostic_rows:
        cv2.imwrite(
            str(output_dir / "diagnostic_frames_030_055_056_065_066.jpg"),
            np.concatenate(diagnostic_rows, axis=0),
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        )


def summarize_records(records: list[dict[str, float]]) -> dict[str, object]:
    summary: dict[str, object] = {
        "transitions": len(records),
        "mean_valid_fraction": float(np.mean([r["valid_fraction"] for r in records])),
        "mean_reliable_fraction": float(
            np.mean([r["reliable_fraction"] for r in records])
        ),
        "mean_history_weight": float(
            np.mean([r["mean_history_weight"] for r in records])
        ),
        "mean_history_weight_reliable": float(
            np.mean([r["mean_history_weight_reliable"] for r in records])
        ),
        "warning": (
            "Flow-aligned depth change is a diagnostic, not ground-truth error. "
            "Inspect RGB boundaries and the comparison video for oversmoothing."
        ),
    }
    methods: dict[str, object] = {}
    for key, _ in METHODS:
        valid_values = np.asarray(
            [r[f"{key}_aligned_change_valid"] for r in records], dtype=np.float64
        )
        reliable_values = np.asarray(
            [r[f"{key}_aligned_change_reliable"] for r in records],
            dtype=np.float64,
        )
        methods[key] = {
            "mean_aligned_change_valid": float(np.nanmean(valid_values)),
            "mean_aligned_change_reliable": float(np.nanmean(reliable_values)),
        }
    summary["methods"] = methods
    return summary


def main() -> None:
    args = parse_args()
    if args.max_frames < 2:
        raise ValueError("At least two frames are required")
    if args.fps <= 0.0:
        raise ValueError("fps must be positive")

    paths = ordered_frames(args.frames.resolve(), args.max_frames)
    original = load_depth_clip(args.depths.resolve())
    if original.shape[0] < args.max_frames:
        raise ValueError(
            f"Requested {args.max_frames} frames but depths contain {original.shape[0]}"
        )
    original = np.asarray(original[: args.max_frames], dtype=np.float32)
    height, width = original.shape[1:]
    rgb_frames = []
    gray_frames = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read frame: {path}")
        rgb_frames.append(image)
        gray_frames.append(resize_gray(image, width, height))

    config = FusionConfig(
        alpha=args.alpha,
        fb_threshold=args.fb_threshold,
        photo_threshold=args.photo_threshold,
        depth_threshold=args.depth_threshold,
    )
    flow_pairs = None
    if args.flow_pairs is not None:
        with np.load(args.flow_pairs.resolve()) as archive:
            current_to_previous = np.asarray(
                archive["current_to_previous"], dtype=np.float32
            )
            previous_to_current = np.asarray(
                archive["previous_to_current"], dtype=np.float32
            )
        if current_to_previous.shape[0] != args.max_frames - 1:
            raise ValueError("precomputed flow count does not match --max-frames")
        flow_pairs = list(zip(current_to_previous, previous_to_current))
    clips, records, timing = fuse_depth_clip(
        original,
        gray_frames,
        config,
        flow_pairs=flow_pairs,
        recursive_history=args.recursive_history,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_arrays:
        for key in ("direct_average", "flow_unfiltered", "adaptive_fusion"):
            np.save(output_dir / f"{key}.npy", clips[key])

    with (output_dir / "per_transition_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    low, high = clip_percentile_range(original, 1.0, 99.0)
    if not args.skip_video:
        write_media(
            rgb_frames,
            clips,
            output_dir,
            args.fps,
            low,
            high,
            args.panel_width,
            args.diagnostic_frames,
        )
    summary = summarize_records(records)
    summary.update(
        {
            "git_commit": git_commit(),
            "model": (
                "Video Depth Anything-Small + "
                f"{args.flow_backend} post-processing"
            ),
            "flow_backend": args.flow_backend,
            "flow_pairs_file": (
                str(args.flow_pairs.resolve()) if args.flow_pairs else None
            ),
            "recursive_history": args.recursive_history,
            "depth_type": "relative",
            "unit": "none",
            "frames": args.max_frames,
            "prediction_shape": list(original.shape),
            "fixed_original_vda_visualization_range": [low, high],
            "configuration": asdict(config),
            "timing": timing,
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "outputs": {
                "comparison_video": (
                    None
                    if args.skip_video
                    else str(output_dir / "ablation_comparison.mp4")
                ),
                "diagnostic_image": (
                    None
                    if args.skip_video
                    else str(
                        output_dir
                        / "diagnostic_frames_030_055_056_065_066.jpg"
                    )
                ),
                "per_transition_metrics": str(
                    output_dir / "per_transition_metrics.csv"
                ),
            },
        }
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
