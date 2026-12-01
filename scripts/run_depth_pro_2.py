#!/usr/bin/env python3
"""Run and profile official Depth Pro 2 video inference.

Execute with the environment from the official
``apple-aiml-research/ml-depth-pro-2`` checkout. The public Python API is used
instead of reimplementing model internals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="depthpro2-s")
    parser.add_argument("--mode", choices=("buffered", "unbuffered"), default="buffered")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=4)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    video_path = args.video.resolve()
    output_dir = args.output_dir.resolve()
    if not (repo / "src" / "depth_pro_2").is_dir():
        raise FileNotFoundError(f"Not an official Depth Pro 2 checkout: {repo}")
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if args.window < 1 or not 0 <= args.overlap < args.window:
        raise ValueError("Require window >= 1 and 0 <= overlap < window")

    # The official loader resolves local checkpoints from ./checkpoints.
    # Enter the official checkout after all user paths have been resolved so a
    # prepared offline checkpoint is used instead of an implicit re-download.
    os.chdir(repo)

    import av
    import cv2
    import torch
    from depth_pro_2 import create_model_and_transforms, upright

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    precision = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.precision]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    load_started = time.perf_counter()
    model, transform = create_model_and_transforms(args.model, device, precision)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model_load_seconds = time.perf_counter() - load_started

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        source_fps = float(stream.average_rate or 30.0)
        frames = (transform(upright(frame)) for frame in container.decode(stream))
        predictions = model.infer_video(
            frames, args.window, args.overlap, mode=args.mode
        )
        depths: list[np.ndarray] = []
        inverse_depths: list[np.ndarray] = []
        focal_lengths: list[float] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        infer_started = time.perf_counter()
        for prediction in predictions:
            depth = prediction["depth"]
            focal = prediction["focallength_px"]
            if depth is None or focal is None:
                raise RuntimeError("Depth Pro 2 did not return metric depth/focal length")
            depth_np = depth.float().cpu().numpy().astype(np.float32, copy=False)
            inverse_np = np.zeros_like(depth_np)
            np.divide(
                1.0,
                depth_np,
                out=inverse_np,
                where=np.isfinite(depth_np) & (depth_np > 0),
            )
            depths.append(depth_np)
            inverse_depths.append(inverse_np)
            focal_lengths.append(float(focal.item()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - infer_started

    depth_clip = np.stack(depths)
    inverse_clip = np.stack(inverse_depths)
    if args.expected_frames is not None and len(depth_clip) != args.expected_frames:
        raise RuntimeError(
            f"Expected {args.expected_frames} predictions, got {len(depth_clip)}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "depths_metric.npz", depths=depth_clip)
    np.savez_compressed(output_dir / "inverse_depths_metric.npz", depths=inverse_clip)

    finite = inverse_clip[np.isfinite(inverse_clip) & (inverse_clip > 0)]
    low, high = np.percentile(finite, [1.0, 99.0])
    writer = cv2.VideoWriter(
        str(output_dir / "depth_preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (depth_clip.shape[2], depth_clip.shape[1]),
    )
    for frame in inverse_clip:
        normalized = np.clip((frame - low) / max(high - low, 1e-12), 0.0, 1.0)
        writer.write(
            cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        )
    writer.release()

    record = {
        "model": args.model,
        "upstream_repository": "apple-aiml-research/ml-depth-pro-2",
        "upstream_commit": git_commit(repo),
        "source_video": str(video_path),
        "source_video_sha256": sha256(video_path),
        "depth_type": "metric",
        "unit": "meter",
        "mode": args.mode,
        "window": args.window,
        "overlap": args.overlap,
        "precision": args.precision,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "model_load_seconds": model_load_seconds,
        "inference_seconds_excluding_model_load_and_output_io": inference_seconds,
        "frames": int(len(depth_clip)),
        "source_fps": source_fps,
        "mean_ms_per_frame": inference_seconds * 1000.0 / len(depth_clip),
        "throughput_fps": len(depth_clip) / inference_seconds,
        "peak_gpu_memory_mb_inference": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else None
        ),
        "prediction_shape": list(depth_clip.shape),
        "prediction_dtype": str(depth_clip.dtype),
        "focallength_px_median": float(np.median(focal_lengths)),
        "focallength_px_min": float(np.min(focal_lengths)),
        "focallength_px_max": float(np.max(focal_lengths)),
        "preview_inverse_depth_percentiles": [float(low), float(high)],
    }
    (output_dir / "runtime.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
