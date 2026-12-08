"""Training-free multi-frame extensions to the Part 3 temporal fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np

from .temporal_fusion import (
    FusionConfig,
    forward_backward_error,
    remap_with_flow,
)


@dataclass(frozen=True)
class AdvancedFusionConfig:
    """Parameters specific to the advanced, non-recursive ablation."""

    scale_shift: bool = True
    bidirectional: bool = True
    boundary_protection: bool = True
    radius: int = 1
    temporal_decay: float = 0.5
    huber_delta: float = 0.03
    huber_iterations: int = 6
    min_fit_pixels: int = 256
    scale_min: float = 0.5
    scale_max: float = 2.0
    shift_limit_fraction: float = 0.5
    boundary_dilation: int = 3
    rgb_boundary_threshold: float = 0.12
    depth_boundary_threshold: float = 0.08
    depth_ratio_boundary: float = 0.0
    flow_boundary_threshold: float = 1.0
    include_fb_boundary: bool = True
    boundary_weight_scale: float = 0.5
    motion_scale_pixels: float = 0.0

    def validate(self) -> None:
        if self.radius not in (1, 2):
            raise ValueError("radius must be 1 or 2")
        if not 0.0 < self.temporal_decay <= 1.0:
            raise ValueError("temporal_decay must be in (0, 1]")
        if self.huber_delta <= 0.0 or self.huber_iterations <= 0:
            raise ValueError("Huber parameters must be positive")
        if self.min_fit_pixels < 2:
            raise ValueError("min_fit_pixels must be at least 2")
        if not 0.0 < self.scale_min <= self.scale_max:
            raise ValueError("invalid scale bounds")
        if self.shift_limit_fraction < 0.0:
            raise ValueError("shift limit must be non-negative")
        if self.boundary_dilation < 0:
            raise ValueError("boundary dilation must be non-negative")
        if not 0.0 <= self.boundary_weight_scale <= 1.0:
            raise ValueError("boundary_weight_scale must be in [0, 1]")
        if self.motion_scale_pixels < 0.0:
            raise ValueError("motion_scale_pixels must be non-negative")
        if self.depth_ratio_boundary != 0.0 and self.depth_ratio_boundary <= 1.0:
            raise ValueError("depth_ratio_boundary must be zero or greater than one")


def robust_scale_shift(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    depth_scale: float,
    config: AdvancedFusionConfig,
) -> tuple[float, float, dict[str, float]]:
    """Fit ``target ~= scale * source + shift`` with Huber IRLS."""
    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(source)
        & np.isfinite(target)
    )
    count = int(np.count_nonzero(valid))
    if count < config.min_fit_pixels:
        return 1.0, 0.0, {"fit_pixels": float(count), "fit_fallback": 1.0}
    x = np.asarray(source[valid], dtype=np.float64)
    y = np.asarray(target[valid], dtype=np.float64)
    design = np.column_stack((x, np.ones_like(x)))
    try:
        scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return 1.0, 0.0, {"fit_pixels": float(count), "fit_fallback": 1.0}
    delta = config.huber_delta * max(float(depth_scale), 1e-6)
    for _ in range(config.huber_iterations):
        residual = y - (scale * x + shift)
        absolute = np.abs(residual)
        weights = np.ones_like(absolute)
        large = absolute > delta
        weights[large] = delta / np.maximum(absolute[large], 1e-12)
        root = np.sqrt(weights)
        try:
            updated = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(updated - (scale, shift))) < 1e-7:
            scale, shift = updated
            break
        scale, shift = updated
    scale = float(np.clip(scale, config.scale_min, config.scale_max))
    limit = config.shift_limit_fraction * max(float(depth_scale), 1e-6)
    shift = float(np.clip(shift, -limit, limit))
    residual = y - (scale * x + shift)
    return scale, shift, {
        "fit_pixels": float(count),
        "fit_fallback": 0.0,
        "fit_median_abs_residual": float(np.median(np.abs(residual))),
    }


def compose_flow(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose source->middle ``first`` and middle->target ``second`` flows."""
    sampled, valid = remap_with_flow(np.asarray(second, np.float32), first)
    return (np.asarray(first, np.float32) + sampled).astype(np.float32), valid


def boundary_mask(
    current_gray: np.ndarray,
    current_depth: np.ndarray,
    current_to_neighbor: np.ndarray,
    fb_error: np.ndarray,
    depth_scale: float,
    base: FusionConfig,
    advanced: AdvancedFusionConfig,
) -> np.ndarray:
    """Detect RGB/depth/flow/cycle boundaries and optionally dilate them."""
    gray = np.asarray(current_gray, dtype=np.float32) / 255.0
    depth = np.asarray(current_depth, dtype=np.float32) / max(depth_scale, 1e-6)

    def gradient(array: np.ndarray) -> np.ndarray:
        dx = cv2.Sobel(array, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        dy = cv2.Sobel(array, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        return np.hypot(dx, dy)

    flow_x = gradient(np.asarray(current_to_neighbor[..., 0], dtype=np.float32))
    flow_y = gradient(np.asarray(current_to_neighbor[..., 1], dtype=np.float32))
    mask = (
        (gradient(gray) >= advanced.rgb_boundary_threshold)
        | (gradient(depth) >= advanced.depth_boundary_threshold)
        | (np.hypot(flow_x, flow_y) >= advanced.flow_boundary_threshold)
    )
    if advanced.include_fb_boundary:
        mask |= fb_error >= 0.75 * base.fb_threshold
    if advanced.depth_ratio_boundary > 1.0:
        positive = np.isfinite(current_depth) & (current_depth > 1e-8)
        ratio_mask = np.zeros_like(mask)
        horizontal = positive[:, 1:] & positive[:, :-1]
        horizontal &= np.maximum(
            current_depth[:, 1:] / np.maximum(current_depth[:, :-1], 1e-8),
            current_depth[:, :-1] / np.maximum(current_depth[:, 1:], 1e-8),
        ) >= advanced.depth_ratio_boundary
        vertical = positive[1:, :] & positive[:-1, :]
        vertical &= np.maximum(
            current_depth[1:, :] / np.maximum(current_depth[:-1, :], 1e-8),
            current_depth[:-1, :] / np.maximum(current_depth[1:, :], 1e-8),
        ) >= advanced.depth_ratio_boundary
        ratio_mask[:, 1:] |= horizontal
        ratio_mask[:, :-1] |= horizontal
        ratio_mask[1:, :] |= vertical
        ratio_mask[:-1, :] |= vertical
        mask |= ratio_mask
    if advanced.boundary_dilation:
        size = 2 * advanced.boundary_dilation + 1
        kernel = np.ones((size, size), dtype=np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return mask


def neighbor_candidate(
    current_gray: np.ndarray,
    neighbor_gray: np.ndarray,
    current_depth: np.ndarray,
    neighbor_depth: np.ndarray,
    current_to_neighbor: np.ndarray,
    neighbor_to_current: np.ndarray,
    depth_scale: float,
    base: FusionConfig,
    advanced: AdvancedFusionConfig,
    distance: int,
    depth_sampler: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | np.ndarray]]:
    """Warp, optionally align, and confidence-gate one temporal neighbor."""
    if depth_sampler is None:
        warped_depth, valid_depth = remap_with_flow(neighbor_depth, current_to_neighbor)
    else:
        warped_depth, valid_depth = depth_sampler(neighbor_depth, current_to_neighbor, current_depth)
    warped_gray, valid_gray = remap_with_flow(neighbor_gray, current_to_neighbor)
    fb_error, valid_cycle = forward_backward_error(current_to_neighbor, neighbor_to_current)
    photo_error = np.abs(
        current_gray.astype(np.float32) - warped_gray.astype(np.float32)
    ) / 255.0
    valid = valid_depth & valid_gray & valid_cycle
    fit_mask = (
        valid
        & (fb_error <= base.fb_threshold * distance)
        & (photo_error <= base.photo_threshold)
    )
    scale, shift, fit = (1.0, 0.0, {"fit_pixels": float(np.count_nonzero(fit_mask))})
    if advanced.scale_shift:
        scale, shift, fit = robust_scale_shift(
            warped_depth, current_depth, fit_mask, depth_scale, advanced
        )
    aligned = scale * warped_depth + shift
    depth_error = np.abs(current_depth - aligned) / max(depth_scale, 1e-6)
    reliable = (
        fit_mask
        & (depth_error <= base.depth_threshold)
    )
    exponent = -0.5 * (
        np.square(fb_error / (base.fb_threshold * distance))
        + np.square(photo_error / base.photo_threshold)
        + np.square(depth_error / base.depth_threshold)
    )
    if advanced.motion_scale_pixels > 0.0:
        motion = np.linalg.norm(current_to_neighbor, axis=2)
        exponent -= 0.5 * np.square(motion / advanced.motion_scale_pixels)
    confidence = np.exp(np.clip(exponent, -30.0, 0.0)).astype(np.float32)
    confidence[~reliable] = 0.0
    if advanced.boundary_protection:
        protected = boundary_mask(
            current_gray,
            current_depth,
            current_to_neighbor,
            fb_error,
            depth_scale,
            base,
            advanced,
        )
        confidence[protected] *= advanced.boundary_weight_scale
    else:
        protected = np.zeros_like(reliable)
    ratio = base.alpha / max(1.0 - base.alpha, 1e-6)
    weight = ratio * (advanced.temporal_decay ** (distance - 1)) * confidence
    diagnostics: dict[str, float | np.ndarray] = {
        "valid": valid,
        "reliable": reliable,
        "protected": protected,
        "confidence": confidence,
        "scale": scale,
        "shift": shift,
        **fit,
    }
    return aligned.astype(np.float32), weight.astype(np.float32), diagnostics


def _flows_for_offset(
    index: int,
    offset: int,
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return current->neighbor, neighbor->current, and composition validity."""
    if offset == -1:
        backward, forward = pairs[index - 1]
        valid = np.ones(backward.shape[:2], dtype=bool)
        return backward, forward, valid
    if offset == 1:
        backward, forward = pairs[index]
        valid = np.ones(backward.shape[:2], dtype=bool)
        return forward, backward, valid
    if offset == -2:
        current_to_prev, prev_to_current = pairs[index - 1]
        prev_to_old, old_to_prev = pairs[index - 2]
        outward, valid_a = compose_flow(current_to_prev, prev_to_old)
        inward, valid_b = compose_flow(old_to_prev, prev_to_current)
        return outward, inward, valid_a & valid_b
    if offset == 2:
        next_to_current, current_to_next = pairs[index]
        far_to_next, next_to_far = pairs[index + 1]
        outward, valid_a = compose_flow(current_to_next, next_to_far)
        inward, valid_b = compose_flow(far_to_next, next_to_current)
        return outward, inward, valid_a & valid_b
    raise ValueError(f"unsupported offset {offset}")


def fuse_advanced_clip(
    depths: np.ndarray,
    gray_frames: Sequence[np.ndarray],
    flow_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    base: FusionConfig,
    advanced: AdvancedFusionConfig,
    *,
    depth_sampler: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Fuse a clip from raw, non-recursive neighbors at radius one or two."""
    base.validate()
    advanced.validate()
    original = np.asarray(depths, dtype=np.float32)
    if original.ndim != 3:
        raise ValueError(f"Expected T x H x W, got {original.shape}")
    if len(gray_frames) != len(original):
        raise ValueError("gray frame count must match depth frame count")
    if len(flow_pairs) != len(original) - 1:
        raise ValueError("flow pair count must be T - 1")
    low, high = np.percentile(original, [1.0, 99.0])
    depth_scale = float(high - low)
    fused = original.copy()
    records: list[dict[str, float]] = []
    for index in range(len(original)):
        offsets = []
        if index >= 1:
            offsets.append(-1)
        if advanced.bidirectional and index + 1 < len(original):
            offsets.append(1)
        if advanced.radius == 2 and index >= 2:
            offsets.append(-2)
        if advanced.radius == 2 and advanced.bidirectional and index + 2 < len(original):
            offsets.append(2)
        numerator = original[index].astype(np.float64)
        denominator = np.ones(original.shape[1:], dtype=np.float64)
        scales = []
        shifts = []
        reliable_pixels = 0
        protected_pixels = 0
        for offset in offsets:
            outward, inward, composed_valid = _flows_for_offset(index, offset, flow_pairs)
            neighbor = index + offset
            candidate, weight, diagnostics = neighbor_candidate(
                np.asarray(gray_frames[index], dtype=np.uint8),
                np.asarray(gray_frames[neighbor], dtype=np.uint8),
                original[index],
                original[neighbor],
                outward,
                inward,
                depth_scale,
                base,
                advanced,
                abs(offset),
                depth_sampler,
            )
            weight[~composed_valid] = 0.0
            numerator += weight * candidate
            denominator += weight
            scales.append(float(diagnostics["scale"]))
            shifts.append(float(diagnostics["shift"]))
            reliable_pixels += int(np.count_nonzero(diagnostics["reliable"]))
            protected_pixels += int(np.count_nonzero(diagnostics["protected"]))
        fused[index] = (numerator / denominator).astype(np.float32)
        records.append(
            {
                "frame": float(index),
                "neighbors": float(len(offsets)),
                "mean_scale": float(np.mean(scales)) if scales else 1.0,
                "mean_shift": float(np.mean(shifts)) if shifts else 0.0,
                "reliable_fraction_across_neighbors": (
                    reliable_pixels / (len(offsets) * original.shape[1] * original.shape[2])
                    if offsets
                    else 0.0
                ),
                "protected_fraction_across_neighbors": (
                    protected_pixels / (len(offsets) * original.shape[1] * original.shape[2])
                    if offsets
                    else 0.0
                ),
            }
        )
    return fused, records
