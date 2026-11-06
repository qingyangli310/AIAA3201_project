#!/usr/bin/env python3
"""Fail fast if the selected environment cannot run the B-track models."""

from __future__ import annotations

import importlib.util
import json
import platform
import sys


def main() -> None:
    required = [
        "torch",
        "torchvision",
        "cv2",
        "numpy",
        "matplotlib",
        "imageio",
        "decord",
        "einops",
        "easydict",
        "tqdm",
    ]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing packages: {', '.join(missing)}")

    import torch

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
    }
    print(json.dumps(report, indent=2))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")


if __name__ == "__main__":
    main()

