"""Depth-aware interpolation for non-recursive temporal fusion."""

import numpy as np


def warp_same_layer(neighbor, flow, current, *, remap, edge_ratio=1.15,
                    match_ratio=1.15, min_layer_weight=0.25, depth_floor=1e-5):
    """Use the usual interpolation except where its depth taps cross a step.

    At a depth discontinuity, keep only taps close to the current inverse
    depth and renormalize their bilinear weights. A weak or missing match
    marks that temporal sample invalid for the existing fusion gate.
    """
    warped, valid = remap(neighbor, flow)
    valid &= np.isfinite(warped)
    height, width = neighbor.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    x = np.clip(np.where(valid, grid_x + flow[..., 0], 0), 0, width - 1)
    y = np.clip(np.where(valid, grid_y + flow[..., 1], 0), 0, height - 1)
    left, top = x.astype(np.int32), y.astype(np.int32)
    right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
    dx, dy = (x - left).astype(np.float32), (y - top).astype(np.float32)

    lowest = np.full(neighbor.shape, np.inf, np.float32)
    highest = np.full(neighbor.shape, -np.inf, np.float32)
    selected_weight = np.zeros(neighbor.shape, np.float32)
    selected_depth = np.zeros(neighbor.shape, np.float32)
    reference = np.maximum(current, depth_floor)
    reference_valid = np.isfinite(current) & (current >= 0)
    for rows, cols, weight in (
        (top, left, (1 - dy) * (1 - dx)),
        (top, right, (1 - dy) * dx),
        (bottom, left, dy * (1 - dx)),
        (bottom, right, dy * dx),
    ):
        tap = neighbor[rows, cols]
        supports_edge = np.isfinite(tap) & (tap >= 0) & (weight >= 0.05)
        np.minimum(lowest, np.where(supports_edge, tap, np.inf), out=lowest)
        np.maximum(highest, np.where(supports_edge, tap, -np.inf), out=highest)
        value = np.maximum(tap, depth_floor)
        same_layer = supports_edge & reference_valid & (value >= reference / match_ratio)
        same_layer &= value <= reference * match_ratio
        selected_weight += np.where(same_layer, weight, 0.0)
        selected_depth += weight * np.where(same_layer, tap, 0.0)

    mixed = valid & (highest > edge_ratio * np.maximum(lowest, depth_floor))
    replaced = mixed & (selected_weight >= min_layer_weight)
    rejected = mixed & ~replaced
    warped[replaced] = selected_depth[replaced] / selected_weight[replaced]
    valid[rejected] = False
    warped[~valid] = np.where(np.isfinite(current[~valid]), current[~valid], 0.0)
    return warped, valid, {
        "mixed_samples": int(np.count_nonzero(mixed)),
        "same_layer_samples": int(np.count_nonzero(replaced)),
        "rejected_samples": int(np.count_nonzero(rejected)),
    }
