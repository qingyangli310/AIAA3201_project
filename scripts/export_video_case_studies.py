#!/usr/bin/env python3
"""Export three report-ready DA-V2/VDA case-study figures."""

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
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--edge-frame", type=int, default=30)
    parser.add_argument("--motion-one", type=int, nargs=2, default=(55, 56))
    parser.add_argument("--motion-two", type=int, nargs=2, default=(65, 66))
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    return parser.parse_args()


def add_label(cv2: object, image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(
        result,
        text,
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return result


def make_row(
    cv2: object,
    rgb_path: Path,
    frame_index: int,
    framewise: np.ndarray,
    video: np.ndarray,
    framewise_range: tuple[float, float],
    video_range: tuple[float, float],
) -> np.ndarray:
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"Could not read frame: {rgb_path}")
    height, width = rgb.shape[:2]

    da = framewise[frame_index]
    vda = video[frame_index]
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
    panels = [
        add_label(cv2, rgb, f"RGB - frame {frame_index:03d}"),
        add_label(cv2, da_color, "DA-V2-S - relative depth"),
        add_label(cv2, vda_color, "VDA-S - relative depth"),
    ]
    return cv2.hconcat(panels)


def write_case(
    cv2: object,
    output_path: Path,
    indices: list[int],
    paths: list[Path],
    framewise: np.ndarray,
    video: np.ndarray,
    framewise_range: tuple[float, float],
    video_range: tuple[float, float],
) -> None:
    rows = [
        make_row(
            cv2,
            paths[index],
            index,
            framewise,
            video,
            framewise_range,
            video_range,
        )
        for index in indices
    ]
    figure = rows[0] if len(rows) == 1 else cv2.vconcat(rows)
    if not cv2.imwrite(str(output_path), figure, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not write case-study figure: {output_path}")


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

    cases = [
        {
            "id": "case_01",
            "filename": "case_01_frame030_thin_structures.jpg",
            "frames": [args.edge_frame],
            "focus": "Thin rails and support edges",
            "observation_prompt": (
                "Compare fine-structure preservation and boundary sharpness; "
                "do not infer metric accuracy from color."
            ),
        },
        {
            "id": "case_02",
            "filename": "case_02_frames055_056_fast_motion.jpg",
            "frames": list(args.motion_one),
            "focus": "Fast motion around the roller-coaster train",
            "observation_prompt": (
                "Compare boundary movement, flicker, and temporal smoothing "
                "between two adjacent frames."
            ),
        },
        {
            "id": "case_03",
            "filename": "case_03_frames065_066_motion_occlusion.jpg",
            "frames": list(args.motion_two),
            "focus": "Large camera motion and occlusion",
            "observation_prompt": (
                "Compare edge stability and residual motion artifacts; the "
                "clip has no temporal ground truth."
            ),
        },
    ]
    for case in cases:
        for index in case["frames"]:
            if not 0 <= index < args.max_frames:
                raise ValueError(
                    f"Case frame {index} is outside 0..{args.max_frames - 1}"
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        write_case(
            cv2,
            args.output_dir / case["filename"],
            case["frames"],
            paths,
            framewise,
            video,
            framewise_range,
            video_range,
        )

    manifest = {
        "frame_count": args.max_frames,
        "depth_type": "relative",
        "shared_metric_scale": False,
        "normalization": "fixed_clip_percentile_per_method",
        "low_percentile": args.low_percentile,
        "high_percentile": args.high_percentile,
        "framewise_range": framewise_range,
        "video_range": video_range,
        "color_map": "OpenCV COLORMAP_INFERNO",
        "cases": cases,
    }
    manifest_path = args.output_dir / "case_studies.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(cases)} case-study figures and {manifest_path}")


if __name__ == "__main__":
    main()
