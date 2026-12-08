#!/usr/bin/env python3
"""Compute bidirectional RAFT-Small flow pairs at depth resolution."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=70)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_rgb(path: Path, width: int, height: int) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    paths = sorted(args.frames.resolve().glob("*.png"))[: args.max_frames]
    if len(paths) != args.max_frames:
        raise FileNotFoundError(
            f"Expected {args.max_frames} PNG frames in {args.frames}, found {len(paths)}"
        )

    device = torch.device(args.device)
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights, progress=True).to(device).eval()
    transform = weights.transforms()
    frames = [load_rgb(path, args.width, args.height) for path in paths]
    current_to_previous: list[np.ndarray] = []
    previous_to_current: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for index in range(1, len(frames)):
            previous = frames[index - 1]
            current = frames[index]
            source = torch.stack([current, previous]).to(device)
            destination = torch.stack([previous, current]).to(device)
            pad_right = (-args.width) % 8
            pad_bottom = (-args.height) % 8
            if pad_right or pad_bottom:
                source = F.pad(source, (0, pad_right, 0, pad_bottom), mode="replicate")
                destination = F.pad(
                    destination, (0, pad_right, 0, pad_bottom), mode="replicate"
                )
            source, destination = transform(source, destination)
            predictions = model(source, destination)
            flow = predictions[-1][..., : args.height, : args.width]
            flow = flow.detach().cpu().permute(0, 2, 3, 1).numpy()
            current_to_previous.append(np.asarray(flow[0], dtype=np.float32))
            previous_to_current.append(np.asarray(flow[1], dtype=np.float32))
            if index % 10 == 0 or index == len(frames) - 1:
                print(f"processed {index}/{len(frames) - 1} transitions", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - started

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    flow_path = output_dir / "flows.npz"
    np.savez_compressed(
        flow_path,
        current_to_previous=np.stack(current_to_previous),
        previous_to_current=np.stack(previous_to_current),
    )
    record = {
        "model": "torchvision RAFT-Small",
        "weights": str(weights),
        "frames": args.max_frames,
        "transitions": args.max_frames - 1,
        "flow_shape": list(current_to_previous[0].shape),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "fp32",
        "inference_seconds": inference_seconds,
        "mean_ms_per_transition": inference_seconds * 1000.0 / (args.max_frames - 1),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else None
        ),
        "pytorch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "python_version": platform.python_version(),
        "flow_file": str(flow_path),
    }
    (output_dir / "runtime.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
