#!/usr/bin/env python3
"""Cache bidirectional Farneback flow for reproducible ablations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.temporal_fusion import FusionConfig, farneback_flow, resize_gray


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", required=True, type=int)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    args = parser.parse_args()
    config = FusionConfig()
    frames = []
    for index in range(args.max_frames):
        image = cv2.imread(str(args.frames.resolve() / f"{index:06d}.png"))
        if image is None:
            raise FileNotFoundError(f"frame {index}")
        frames.append(resize_gray(image, args.width, args.height))
    backward = []
    forward = []
    started = time.perf_counter()
    for index in range(1, len(frames)):
        backward.append(farneback_flow(frames[index], frames[index - 1], config))
        forward.append(farneback_flow(frames[index - 1], frames[index], config))
    seconds = time.perf_counter() - started
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        current_to_previous=np.stack(backward),
        previous_to_current=np.stack(forward),
    )
    record = {
        "backend": "farneback",
        "frames": args.max_frames,
        "transitions": args.max_frames - 1,
        "shape": [args.height, args.width],
        "seconds": seconds,
        "mean_ms_per_bidirectional_transition": seconds * 1000.0 / (args.max_frames - 1),
    }
    output.with_suffix(".json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
