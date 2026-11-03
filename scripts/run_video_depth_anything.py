#!/usr/bin/env python3
"""Run the official offline Video Depth Anything CLI with recorded settings."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encoder", choices=["vits"], default="vits")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--max-res", type=int, default=640)
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    run_script = repo / "run.py"
    checkpoint = repo / "checkpoints" / f"video_depth_anything_{args.encoder}.pth"

    if not run_script.is_file():
        raise FileNotFoundError(f"Not a Video Depth Anything checkout: {repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing official checkpoint: {checkpoint}")
    if not video.is_file():
        raise FileNotFoundError(video)
    if args.max_len != 100:
        raise ValueError("Course protocol requires --max-len 100")

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(run_script),
        "--input_video",
        str(video),
        "--output_dir",
        str(output_dir),
        "--encoder",
        args.encoder,
        "--input_size",
        str(args.input_size),
        "--max_len",
        str(args.max_len),
        "--max_res",
        str(args.max_res),
        "--target_fps",
        "-1",
    ]
    if args.save_npz:
        command.append("--save_npz")
    if args.fp32:
        command.append("--fp32")

    started = time.perf_counter()
    subprocess.run(command, cwd=repo, check=True)
    elapsed_seconds = time.perf_counter() - started

    record = {
        "model": "Video Depth Anything-Small",
        "encoder": args.encoder,
        "depth_type": "relative",
        "unit": "none",
        "precision": "fp32" if args.fp32 else "fp16",
        "input_size": args.input_size,
        "max_len": args.max_len,
        "max_res": args.max_res,
        "target_fps": "original",
        "save_npz": args.save_npz,
        "wall_clock_seconds_including_io": elapsed_seconds,
        "official_command": command,
    }
    (output_dir / "run_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"Official inference completed in {elapsed_seconds:.2f} seconds")


if __name__ == "__main__":
    main()

