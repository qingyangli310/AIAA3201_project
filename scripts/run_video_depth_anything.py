#!/usr/bin/env python3
"""Run and profile official offline Video Depth Anything-Small inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


MODEL_CONFIGS = {
    "vits": {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    }
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encoder", choices=["vits"], default="vits")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--max-res", type=int, default=640)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument(
        "--allow-short-clip",
        action="store_true",
        help="Allow fewer decoded frames than --max-len for development only",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail rather than silently benchmarking on CPU",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    checkpoint = repo / "checkpoints" / f"video_depth_anything_{args.encoder}.pth"

    if not (repo / "video_depth_anything").is_dir():
        raise FileNotFoundError(f"Not a Video Depth Anything checkout: {repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing official checkpoint: {checkpoint}")
    if not video.is_file():
        raise FileNotFoundError(video)
    if args.max_len != 100 and not args.allow_short_clip:
        raise ValueError("Course protocol requires --max-len 100")

    sys.path.insert(0, str(repo))
    try:
        import cv2
        import torch
        from utils.dc_utils import read_video_frames
        from video_depth_anything.video_depth import VideoDepthAnything
    except ImportError as exc:
        raise RuntimeError(
            "Install the CUDA dependencies documented in environments/cuda.txt"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        raise RuntimeError("CUDA was required but torch.cuda.is_available() is false")
    if device != "cuda" and not args.fp32:
        raise RuntimeError("FP16 offline inference requires CUDA; pass --fp32 for CPU")

    model = VideoDepthAnything(**MODEL_CONFIGS[args.encoder], metric=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model = model.to(device).eval()

    frames, fps = read_video_frames(
        str(video), args.max_len, target_fps=-1, max_res=args.max_res
    )
    decoded_frames = int(frames.shape[0])
    if decoded_frames != args.max_len and not args.allow_short_clip:
        raise RuntimeError(
            f"Expected {args.max_len} frames but official reader decoded "
            f"{decoded_frames}. Do not duplicate frames; clarify the course clip."
        )

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    depths, output_fps = model.infer_video_depth(
        frames,
        fps,
        input_size=args.input_size,
        device=device,
        fp32=args.fp32,
    )
    if device == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - started

    depths = np.asarray(depths, dtype=np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "depths.npz"
    np.savez_compressed(prediction_path, depths=depths)

    try:
        import xformers  # type: ignore

        xformers_version = xformers.__version__
    except ImportError:
        xformers_version = None

    record = {
        "model": "Video Depth Anything-Small",
        "encoder": args.encoder,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "source_video_sha256": file_sha256(video),
        "upstream_repository_commit": git_commit(repo),
        "depth_type": "relative",
        "unit": "none",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if device == "cuda" else None,
        "precision": "fp32" if args.fp32 else "fp16",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "opencv_version": cv2.__version__,
        "xformers_version": xformers_version,
        "input_size": args.input_size,
        "max_res": args.max_res,
        "requested_frames": args.max_len,
        "decoded_frames": decoded_frames,
        "source_fps": float(fps),
        "output_fps": float(output_fps),
        "inference_seconds_excluding_io": inference_seconds,
        "mean_ms_per_frame": inference_seconds * 1000.0 / decoded_frames,
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device == "cuda"
            else None
        ),
        "prediction_shape": list(depths.shape),
        "prediction_dtype": str(depths.dtype),
        "prediction_file": str(prediction_path),
    }
    (output_dir / "runtime.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
