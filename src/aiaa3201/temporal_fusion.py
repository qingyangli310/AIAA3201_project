"""Optical-flow-guided post-processing for relative video depth."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class FusionConfig:
    """Parameters for the lightweight Farneback fusion baseline."""

    alpha: float = 0.25
    fb_threshold: float = 1.5
    photo_threshold: float = 0.08
    depth_threshold: float = 0.08
    pyr_scale: float = 0.5
    levels: int = 4
    winsize: int = 21
    iterations: int = 5
    poly_n: int = 7
    poly_sigma: float = 1.5

    def validate(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if min(
            self.fb_threshold, self.photo_threshold, self.depth_threshold
        ) <= 0.0:
            raise ValueError("reliability thresholds must be positive")
        if self.levels <= 0 or self.winsize <= 0 or self.iterations <= 0:
            raise ValueError("Farneback iteration parameters must be positive")


def resize_gray(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a BGR/RGB image and return uint8 grayscale."""
    array = np.asarray(image)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.ndim != 2:
        raise ValueError(f"Expected 2-D or 3-D image, got {array.shape}")
    if array.shape != (height, width):
        array = cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA)
    return np.asarray(array, dtype=np.uint8)


def farneback_flow(
    source_gray: np.ndarray, destination_gray: np.ndarray, config: FusionConfig
) -> np.ndarray:
    """Return flow mapping source-image pixels into the destination image."""
    return cv2.calcOpticalFlowFarneback(
        source_gray,
        destination_gray,
        None,
        config.pyr_scale,
        config.levels,
        config.winsize,
        config.iterations,
        config.poly_n,
        config.poly_sigma,
        0,
    ).astype(np.float32)


def remap_with_flow(
    source: np.ndarray,
    destination_to_source_flow: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``source`` at destination coordinates displaced by ``flow``."""
    height, width = destination_to_source_flow.shape[:2]
    if source.shape[:2] != (height, width):
        raise ValueError("source and flow must have the same spatial resolution")
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = grid_x + destination_to_source_flow[..., 0]
    map_y = grid_y + destination_to_source_flow[..., 1]
    valid = (
        (map_x >= 0.0)
        & (map_x <= width - 1.0)
        & (map_y >= 0.0)
        & (map_y <= height - 1.0)
    )
    warped = cv2.remap(
        source,
        map_x,
        map_y,
        interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.asarray(warped), valid


def forward_backward_error(
    current_to_previous: np.ndarray, previous_to_current: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Measure current->previous->current cycle error in pixels."""
    sampled_reverse, valid = remap_with_flow(
        previous_to_current, current_to_previous
    )
    error = np.linalg.norm(current_to_previous + sampled_reverse, axis=2)
    return error.astype(np.float32), valid


def reliability_weight(
    current_gray: np.ndarray,
    previous_gray: np.ndarray,
    current_depth: np.ndarray,
    previous_depth: np.ndarray,
    current_to_previous: np.ndarray,
    previous_to_current: np.ndarray,
    depth_scale: float,
    config: FusionConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute a motion/occlusion/depth-aware history weight."""
    warped_depth, valid_depth = remap_with_flow(
        previous_depth, current_to_previous
    )
    warped_gray, valid_gray = remap_with_flow(
        previous_gray, current_to_previous
    )
    fb_error, valid_cycle = forward_backward_error(
        current_to_previous, previous_to_current
    )
    photo_error = np.abs(
        current_gray.astype(np.float32) - warped_gray.astype(np.float32)
    ) / 255.0
    depth_error = np.abs(current_depth - warped_depth) / max(depth_scale, 1e-6)

    valid = valid_depth & valid_gray & valid_cycle
    reliable = (
        valid
        & (fb_error <= config.fb_threshold)
        & (photo_error <= config.photo_threshold)
        & (depth_error <= config.depth_threshold)
    )
    exponent = -0.5 * (
        np.square(fb_error / config.fb_threshold)
        + np.square(photo_error / config.photo_threshold)
        + np.square(depth_error / config.depth_threshold)
    )
    confidence = np.exp(np.clip(exponent, -30.0, 0.0)).astype(np.float32)
    confidence[~reliable] = 0.0
    weight = config.alpha * confidence
    diagnostics = {
        "warped_depth": warped_depth.astype(np.float32),
        "valid": valid,
        "reliable": reliable,
        "confidence": confidence,
        "fb_error": fb_error,
        "photo_error": photo_error.astype(np.float32),
        "depth_error": depth_error.astype(np.float32),
    }
    return weight.astype(np.float32), diagnostics


def aligned_change(
    current: np.ndarray,
    previous: np.ndarray,
    current_to_previous: np.ndarray,
    mask: np.ndarray,
    depth_scale: float,
) -> float:
    """Mean normalized adjacent difference after optical-flow alignment."""
    warped, valid = remap_with_flow(previous, current_to_previous)
    evaluation_mask = valid & mask
    if not np.any(evaluation_mask):
        return float("nan")
    difference = np.abs(current - warped) / max(depth_scale, 1e-6)
    return float(np.mean(difference[evaluation_mask]))


def fuse_depth_clip(
    depths: np.ndarray,
    gray_frames: Sequence[np.ndarray],
    config: FusionConfig,
    flow_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    recursive_history: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict[str, float]], dict[str, float]]:
    """Generate the three post-processed ablations for a complete clip."""
    config.validate()
    original = np.asarray(depths, dtype=np.float32)
    if original.ndim != 3:
        raise ValueError(f"Expected T x H x W depths, got {original.shape}")
    if len(gray_frames) != original.shape[0]:
        raise ValueError("gray frame count must match depth frame count")
    if flow_pairs is not None and len(flow_pairs) != original.shape[0] - 1:
        raise ValueError("flow pair count must equal depth frame count minus one")
    if not np.isfinite(original).all():
        raise ValueError("depth clip contains non-finite values")

    low, high = np.percentile(original, [1.0, 99.0])
    depth_scale = float(high - low)
    direct = original.copy()
    flow_unfiltered = original.copy()
    adaptive = original.copy()
    records: list[dict[str, float]] = []
    flow_seconds = 0.0
    fusion_seconds = 0.0

    for index in range(1, original.shape[0]):
        previous_gray = np.asarray(gray_frames[index - 1], dtype=np.uint8)
        current_gray = np.asarray(gray_frames[index], dtype=np.uint8)

        if flow_pairs is None:
            started = perf_counter()
            current_to_previous = farneback_flow(
                current_gray, previous_gray, config
            )
            previous_to_current = farneback_flow(
                previous_gray, current_gray, config
            )
            flow_seconds += perf_counter() - started
        else:
            current_to_previous, previous_to_current = flow_pairs[index - 1]
            current_to_previous = np.asarray(current_to_previous, dtype=np.float32)
            previous_to_current = np.asarray(previous_to_current, dtype=np.float32)
            expected_shape = (*original.shape[1:], 2)
            if current_to_previous.shape != expected_shape:
                raise ValueError(
                    f"current-to-previous flow has shape {current_to_previous.shape}; "
                    f"expected {expected_shape}"
                )
            if previous_to_current.shape != expected_shape:
                raise ValueError(
                    f"previous-to-current flow has shape {previous_to_current.shape}; "
                    f"expected {expected_shape}"
                )

        started = perf_counter()
        current = original[index]
        previous = original[index - 1]
        direct[index] = (1.0 - config.alpha) * current + config.alpha * previous
        warped_previous, valid = remap_with_flow(
            previous, current_to_previous
        )
        flow_unfiltered[index] = current
        flow_unfiltered[index][valid] = (
            (1.0 - config.alpha) * current[valid]
            + config.alpha * warped_previous[valid]
        )
        adaptive_history = adaptive[index - 1] if recursive_history else previous
        weight, diagnostics = reliability_weight(
            current_gray,
            previous_gray,
            current,
            adaptive_history,
            current_to_previous,
            previous_to_current,
            depth_scale,
            config,
        )
        warped_adaptive_history, _ = remap_with_flow(
            adaptive_history, current_to_previous
        )
        adaptive[index] = (
            (1.0 - weight) * current + weight * warped_adaptive_history
        )

        reliable = diagnostics["reliable"]
        valid_mask = diagnostics["valid"]
        record: dict[str, float] = {
            "from_frame": float(index - 1),
            "to_frame": float(index),
            "valid_fraction": float(np.mean(valid_mask)),
            "reliable_fraction": float(np.mean(reliable)),
            "mean_history_weight": float(np.mean(weight)),
            "mean_history_weight_reliable": (
                float(np.mean(weight[reliable])) if np.any(reliable) else 0.0
            ),
            "mean_fb_error_valid_px": float(
                np.mean(diagnostics["fb_error"][valid_mask])
            ),
            "mean_photo_error_valid": float(
                np.mean(diagnostics["photo_error"][valid_mask])
            ),
            "mean_depth_error_valid": float(
                np.mean(diagnostics["depth_error"][valid_mask])
            ),
        }
        for name, clip in (
            ("original_vda", original),
            ("direct_average", direct),
            ("flow_unfiltered", flow_unfiltered),
            ("adaptive_fusion", adaptive),
        ):
            record[f"{name}_aligned_change_valid"] = aligned_change(
                clip[index],
                clip[index - 1],
                current_to_previous,
                valid_mask,
                depth_scale,
            )
            record[f"{name}_aligned_change_reliable"] = aligned_change(
                clip[index],
                clip[index - 1],
                current_to_previous,
                reliable,
                depth_scale,
            )
        records.append(record)
        fusion_seconds += perf_counter() - started

    clips = {
        "original_vda": original,
        "direct_average": direct,
        "flow_unfiltered": flow_unfiltered,
        "adaptive_fusion": adaptive,
    }
    timing = {
        "farneback_bidirectional_seconds": flow_seconds,
        "fusion_and_metrics_seconds": fusion_seconds,
        "postprocess_total_seconds": flow_seconds + fusion_seconds,
        "mean_postprocess_ms_per_transition": (
            (flow_seconds + fusion_seconds) * 1000.0
            / max(original.shape[0] - 1, 1)
        ),
        "flow_precomputed": flow_pairs is not None,
        "recursive_history": recursive_history,
    }
    return clips, records, timing
