"""Video I/O and clip-level depth visualization utilities."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    source: str
    fps: float
    width: int
    height: int
    source_frame_count: int
    extracted_frame_count: int
    first_frame_index: int = 0


def extract_frames(
    video_path: Path,
    output_dir: Path,
    max_frames: int = 100,
    require_exact: bool = True,
    overwrite: bool = False,
) -> VideoMetadata:
    """Extract the first ``max_frames`` frames without resampling the frame rate."""
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("OpenCV is required: pip install -e .") from exc

    video_path = video_path.resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_pattern = re.compile(r"^\d{6}\.png$")
    existing = [
        path for path in output_dir.iterdir() if generated_pattern.match(path.name)
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"Frame directory already contains {len(existing)} generated frames: "
            f"{output_dir}. Pass --overwrite to replace only six-digit PNG frames."
        )
    if overwrite:
        for path in existing:
            path.unlink()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    count = 0
    try:
        while count < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            destination = output_dir / f"{count:06d}.png"
            if not cv2.imwrite(str(destination), frame):
                raise RuntimeError(f"Could not write frame: {destination}")
            count += 1
    finally:
        capture.release()

    metadata = VideoMetadata(
        source=str(video_path),
        fps=fps,
        width=width,
        height=height,
        source_frame_count=source_frame_count,
        extracted_frame_count=count,
    )
    metadata_path = output_dir.parent / "frames.json"
    metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
    if require_exact and count != max_frames:
        raise RuntimeError(
            f"Expected {max_frames} frames but extracted {count} from {video_path}. "
            "The metadata was saved; do not duplicate frames to hide a short source clip."
        )
    return metadata


def frame_paths(frames_dir: Path, max_frames: int = 100) -> list[Path]:
    """Return the exact ordered PNG frame set and reject incomplete inputs."""
    paths = [frames_dir / f"{index:06d}.png" for index in range(max_frames)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(f"Missing {len(missing)} expected frames: {preview}")
    return paths


def validate_depth_clip(depths: np.ndarray, expected_frames: int = 100) -> np.ndarray:
    """Validate and standardize a saved relative-depth clip."""
    array = np.asarray(depths, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"Expected T x H x W depth, got shape {array.shape}")
    if array.shape[0] != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} depth frames, got {array.shape[0]}"
        )
    if not np.isfinite(array).all():
        raise ValueError("Depth clip contains NaN or infinite values")
    return array


def clip_percentile_range(
    depth_frames: np.ndarray | Sequence[np.ndarray],
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> tuple[float, float]:
    """Compute one robust normalization range for a complete clip."""
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("Require 0 <= low_percentile < high_percentile <= 100")

    if isinstance(depth_frames, np.ndarray):
        values = np.asarray(depth_frames, dtype=np.float32)
    else:
        values = np.concatenate(
            [np.asarray(frame, dtype=np.float32).reshape(-1) for frame in depth_frames]
        )
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Cannot normalize a clip without finite depth values")

    low, high = np.percentile(finite, [low_percentile, high_percentile])
    if not high > low:
        raise ValueError(f"Degenerate normalization range: low={low}, high={high}")
    return float(low), float(high)


def normalize_depth(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    """Apply a previously frozen range and return an 8-bit image."""
    if not high > low:
        raise ValueError("high must be greater than low")
    normalized = (np.asarray(depth, dtype=np.float32) - low) / (high - low)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    return np.rint(np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8)


def load_depth_clip(path: Path) -> np.ndarray:
    """Load either a T x H x W NPY or an NPZ containing a ``depths`` array."""
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    if path.suffix == ".npz":
        with np.load(path) as archive:
            if "depths" not in archive:
                raise KeyError(f"NPZ does not contain a 'depths' array: {path}")
            return np.asarray(archive["depths"], dtype=np.float32)
    raise ValueError(f"Unsupported depth file: {path}")

