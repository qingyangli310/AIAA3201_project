#!/usr/bin/env python3
"""Run official Depth Anything V2-Small on the fixed decoded frame set.

Unlike the official video demo, this script saves raw floating-point predictions
and does not normalize each frame independently.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from aiaa3201.video import frame_paths


MODEL_CONFIGS = {
    "vits": {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    }
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encoder", choices=["vits"], default="vits")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--warmup-frames", type=int, default=3)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail rather than silently benchmarking on CPU or MPS",
    )
    return parser.parse_args()


def synchronize(torch_module: object, device: str) -> None:
    if device == "cuda":
        torch_module.cuda.synchronize()
    elif device == "mps":
        torch_module.mps.synchronize()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    checkpoint = repo / "checkpoints" / f"depth_anything_v2_{args.encoder}.pth"
    if not (repo / "depth_anything_v2").is_dir():
        raise FileNotFoundError(f"Not a Depth Anything V2 checkout: {repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing official checkpoint: {checkpoint}")

    sys.path.insert(0, str(repo))
    try:
        import cv2
        import torch
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as exc:
        raise RuntimeError(
            "Install the official Depth Anything V2 requirements first"
        ) from exc

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    if args.require_cuda and device != "cuda":
        raise RuntimeError("CUDA was required but torch.cuda.is_available() is false")
    model = DepthAnythingV2(**MODEL_CONFIGS[args.encoder])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(device).eval()

    paths = frame_paths(args.frames, args.max_frames)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[np.ndarray] = []
    runtimes_ms: list[float] = []

    if args.warmup_frames > 0:
        for path in paths[: min(args.warmup_frames, len(paths))]:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Could not read warm-up frame: {path}")
            _ = model.infer_image(frame, args.input_size)
        synchronize(torch, device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for index, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not read frame: {path}")
        synchronize(torch, device)
        start = time.perf_counter()
        depth = model.infer_image(frame, args.input_size)
        synchronize(torch, device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        predictions.append(np.asarray(depth, dtype=np.float32))
        runtimes_ms.append(elapsed_ms)
        print(f"{index + 1:03d}/{len(paths):03d} {elapsed_ms:.2f} ms")

    clip = np.stack(predictions).astype(np.float32, copy=False)
    prediction_path = args.output_dir / "depths.npy"
    np.save(prediction_path, clip)

    runtime = {
        "model": "Depth Anything V2-Small",
        "encoder": args.encoder,
        "depth_type": "relative",
        "unit": "none",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if device == "cuda" else None,
        "precision": "fp32",
        "input_size": args.input_size,
        "frames": len(paths),
        "warmup_frames": min(args.warmup_frames, len(paths)),
        "mean_ms_per_frame": float(np.mean(runtimes_ms)),
        "median_ms_per_frame": float(np.median(runtimes_ms)),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated() / 1024**2)
            if device == "cuda"
            else None
        ),
        "prediction_shape": list(clip.shape),
        "prediction_dtype": str(clip.dtype),
        "prediction_file": str(prediction_path),
    }
    (args.output_dir / "runtime.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    print(f"Saved raw relative depth to {prediction_path}")


if __name__ == "__main__":
    main()

