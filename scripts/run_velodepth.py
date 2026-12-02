#!/usr/bin/env python3
"""Run and profile the official VeloDepth video model."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="lpiccinelli/velodepth")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--resolution-level", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: Path | None) -> str | None:
    if repo is None:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo.resolve()), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_video(path: Path) -> tuple[np.ndarray, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return np.stack(frames).astype(np.uint8), fps


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    output = args.output_dir.resolve()
    frames, fps = read_video(video)
    if args.expected_frames is not None and len(frames) != args.expected_frames:
        raise RuntimeError(f"Expected {args.expected_frames} frames, got {len(frames)}")

    from velodepth.models import VeloDepth

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    load_started = time.perf_counter()
    model = VeloDepth.from_pretrained(args.model)
    # VeloDepth overrides ``to`` without returning ``self``.
    model.to(device)
    model.eval()
    model.resolution_level = args.resolution_level
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_started

    rgb = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        prediction = model.infer(rgbs=rgb, camera=None, normalize=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - started
    depth = prediction["depth"].detach().float().cpu().numpy()
    while depth.ndim > 3 and depth.shape[1] == 1:
        depth = depth[:, 0]
    if depth.ndim != 3:
        raise RuntimeError(f"Unexpected depth shape {depth.shape}")

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "depths_metric.npz", depths=depth.astype(np.float32))
    finite = depth[np.isfinite(depth) & (depth > 0)]
    low, high = np.percentile(1.0 / finite, [1.0, 99.0])
    writer = cv2.VideoWriter(
        str(output / "depth_preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (depth.shape[2], depth.shape[1]),
    )
    for frame in depth:
        inverse = np.zeros_like(frame)
        np.divide(1.0, frame, out=inverse, where=np.isfinite(frame) & (frame > 0))
        normalized = np.clip((inverse - low) / max(high - low, 1e-12), 0.0, 1.0)
        writer.write(cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
    writer.release()

    record = {
        "model": args.model,
        "upstream_commit": git_commit(args.repo),
        "source_video": str(video),
        "source_video_sha256": sha256(video),
        "depth_type": "metric",
        "unit": "meter",
        "resolution_level": args.resolution_level,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "model_load_seconds": load_seconds,
        "inference_seconds_excluding_model_load_and_output_io": inference_seconds,
        "frames": len(depth),
        "source_fps": fps,
        "mean_ms_per_frame": inference_seconds * 1000.0 / len(depth),
        "throughput_fps": len(depth) / inference_seconds,
        "peak_gpu_memory_mb_inference": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda" else None
        ),
        "prediction_shape": list(depth.shape),
        "prediction_dtype": str(depth.dtype),
        "preview_inverse_depth_percentiles": [float(low), float(high)],
    }
    (output / "runtime.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
