"""Ground-truth metrics for static and video depth evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from aiaa3201.temporal_fusion import remap_with_flow


Alignment = Literal["none", "scale", "scale_shift_inverse"]
PredictionDomain = Literal["depth", "inverse_depth"]


@dataclass(frozen=True)
class EvaluationConfig:
    """Shared depth-evaluation settings.

    ``none`` is the course protocol for metric NYU predictions. The two fitted
    modes are for relative-depth video benchmarks and fit one transform over
    the complete sequence, never one transform per frame.
    """

    alignment: Alignment = "none"
    prediction_domain: PredictionDomain = "depth"
    min_depth: float = 0.001
    max_depth: float = 10.0
    edge_percentile: float = 90.0

    def validate(self) -> None:
        if self.alignment not in {"none", "scale", "scale_shift_inverse"}:
            raise ValueError(f"unsupported alignment: {self.alignment}")
        if self.prediction_domain not in {"depth", "inverse_depth"}:
            raise ValueError(f"unsupported prediction domain: {self.prediction_domain}")
        if self.min_depth <= 0.0 or self.max_depth <= self.min_depth:
            raise ValueError("depth limits must satisfy 0 < min_depth < max_depth")
        if not 0.0 < self.edge_percentile < 100.0:
            raise ValueError("edge_percentile must lie strictly between 0 and 100")


def valid_depth_mask(
    ground_truth: np.ndarray,
    min_depth: float,
    max_depth: float,
    supplied_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return the finite in-range ground-truth mask."""
    gt = np.asarray(ground_truth)
    mask = np.isfinite(gt) & (gt >= min_depth) & (gt <= max_depth)
    if supplied_mask is not None:
        supplied = np.asarray(supplied_mask, dtype=bool)
        if supplied.shape != gt.shape:
            raise ValueError("supplied mask must match ground-truth shape")
        mask &= supplied
    return mask


def _fit_scale(prediction: np.ndarray, ground_truth: np.ndarray, mask: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64)[mask]
    gt = np.asarray(ground_truth, dtype=np.float64)[mask]
    denominator = float(np.dot(pred, pred))
    if denominator <= 1e-12:
        raise ValueError("cannot fit scale to an all-zero prediction")
    return float(np.dot(pred, gt) / denominator)


def _fit_inverse_scale_shift(
    prediction: np.ndarray, ground_truth: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    pred = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)
    safe = mask & np.isfinite(pred) & (pred > 0.0)
    if int(np.count_nonzero(safe)) < 2:
        raise ValueError("at least two positive valid predictions are required")
    x = 1.0 / pred[safe]
    y = 1.0 / gt[safe]
    count = float(x.size)
    sum_x = float(np.sum(x))
    sum_y = float(np.sum(y))
    sum_xx = float(np.dot(x, x))
    sum_xy = float(np.dot(x, y))
    determinant = count * sum_xx - sum_x * sum_x
    if abs(determinant) <= 1e-12:
        raise ValueError("inverse-depth prediction has insufficient variation")
    scale = (count * sum_xy - sum_x * sum_y) / determinant
    shift = (sum_y - scale * sum_x) / count
    return float(scale), float(shift)


def align_depth_sequence(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    config: EvaluationConfig,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Apply one alignment transform to the complete sequence."""
    config.validate()
    pred = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(pred) & (pred > 0.0)
    if pred.shape != gt.shape or valid.shape != gt.shape:
        raise ValueError("prediction, ground truth, and mask must have equal shapes")
    if not np.any(valid):
        raise ValueError("evaluation mask contains no valid positive predictions")

    parameters: dict[str, float | str] = {
        "mode": config.alignment,
        "prediction_domain": config.prediction_domain,
    }
    if config.prediction_domain == "depth":
        predicted_depth = pred
        predicted_inverse = 1.0 / np.maximum(pred, 1e-12)
    else:
        predicted_inverse = pred
        predicted_depth = 1.0 / np.maximum(pred, 1e-12)
    if config.alignment == "none":
        aligned = predicted_depth
    elif config.alignment == "scale":
        scale = _fit_scale(predicted_depth, gt, valid)
        aligned = predicted_depth * scale
        parameters["scale"] = scale
    else:
        if config.prediction_domain == "depth":
            scale, shift = _fit_inverse_scale_shift(pred, gt, valid)
        else:
            inverse_as_depth = 1.0 / np.maximum(predicted_inverse, 1e-12)
            scale, shift = _fit_inverse_scale_shift(inverse_as_depth, gt, valid)
        aligned_inverse = scale * predicted_inverse + shift
        aligned = 1.0 / np.maximum(aligned_inverse, 1.0 / config.max_depth)
        parameters.update({"inverse_scale": scale, "inverse_shift": shift})

    aligned = np.clip(aligned, config.min_depth, config.max_depth)
    return aligned.astype(np.float32), parameters


def depth_metrics(
    prediction: np.ndarray, ground_truth: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Compute AbsRel, RMSE, and delta1 on one frame or sequence."""
    pred = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(pred) & (pred > 0.0)
    if not np.any(valid):
        return {"abs_rel": float("nan"), "rmse": float("nan"), "delta1": float("nan")}
    pred_values = pred[valid]
    gt_values = gt[valid]
    difference = pred_values - gt_values
    ratio = np.maximum(pred_values / gt_values, gt_values / pred_values)
    return {
        "abs_rel": float(np.mean(np.abs(difference) / gt_values)),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def depth_edge_mask(
    ground_truth: np.ndarray, mask: np.ndarray, percentile: float
) -> np.ndarray:
    """Select strong ground-truth depth gradients inside the valid region."""
    gt = np.asarray(ground_truth, dtype=np.float32)
    valid = np.asarray(mask, dtype=bool)
    dx = cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(dx, dy)
    finite_values = magnitude[valid & np.isfinite(magnitude)]
    if finite_values.size == 0:
        return np.zeros_like(valid)
    threshold = float(np.percentile(finite_values, percentile))
    return valid & (magnitude >= threshold) & (magnitude > 0.0)


def evaluate_frames(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    edge_percentile: float,
) -> list[dict[str, float | int]]:
    """Compute equally weighted per-frame accuracy and edge metrics."""
    rows: list[dict[str, float | int]] = []
    for index in range(prediction.shape[0]):
        frame_mask = mask[index]
        metrics = depth_metrics(prediction[index], ground_truth[index], frame_mask)
        edge_mask = depth_edge_mask(ground_truth[index], frame_mask, edge_percentile)
        edge_metrics = depth_metrics(prediction[index], ground_truth[index], edge_mask)
        rows.append(
            {
                "frame": index,
                "valid_fraction": float(np.mean(frame_mask)),
                **metrics,
                "edge_fraction": float(np.mean(edge_mask)),
                "edge_abs_rel": edge_metrics["abs_rel"],
                "edge_rmse": edge_metrics["rmse"],
                "edge_delta1": edge_metrics["delta1"],
            }
        )
    return rows


def flow_temporal_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    current_to_previous_flow: np.ndarray,
    flow_valid_mask: np.ndarray | None = None,
) -> list[dict[str, float | int]]:
    """Measure motion-aligned temporal error relative to ground-truth change.

    This is intentionally named a temporal residual rather than official TAE:
    official TAE requires the benchmark's camera-pose reprojection protocol.
    """
    flows = np.asarray(current_to_previous_flow, dtype=np.float32)
    expected = (prediction.shape[0] - 1, *prediction.shape[1:], 2)
    if flows.shape != expected:
        raise ValueError(f"flow has shape {flows.shape}; expected {expected}")
    if flow_valid_mask is not None and np.asarray(flow_valid_mask).shape != expected[:-1]:
        raise ValueError("flow-valid mask must have shape T-1 x H x W")

    rows: list[dict[str, float | int]] = []
    for index in range(1, prediction.shape[0]):
        flow = flows[index - 1]
        warped_prediction, valid_prediction = remap_with_flow(prediction[index - 1], flow)
        warped_ground_truth, valid_ground_truth = remap_with_flow(ground_truth[index - 1], flow)
        warped_previous_mask, valid_mask_warp = remap_with_flow(
            mask[index - 1].astype(np.uint8), flow, interpolation=cv2.INTER_NEAREST
        )
        valid = (
            mask[index]
            & warped_previous_mask.astype(bool)
            & valid_prediction
            & valid_ground_truth
            & valid_mask_warp
        )
        if flow_valid_mask is not None:
            valid &= np.asarray(flow_valid_mask[index - 1], dtype=bool)
        if not np.any(valid):
            rows.append(
                {
                    "from_frame": index - 1,
                    "to_frame": index,
                    "valid_fraction": 0.0,
                    "prediction_opw_absrel": float("nan"),
                    "ground_truth_opw_absrel": float("nan"),
                    "flow_temporal_residual_absrel": float("nan"),
                }
            )
            continue
        denominator = np.maximum(ground_truth[index], 1e-6)
        prediction_change = prediction[index] - warped_prediction
        ground_truth_change = ground_truth[index] - warped_ground_truth
        rows.append(
            {
                "from_frame": index - 1,
                "to_frame": index,
                "valid_fraction": float(np.mean(valid)),
                "prediction_opw_absrel": float(
                    np.mean(np.abs(prediction_change[valid]) / denominator[valid])
                ),
                "ground_truth_opw_absrel": float(
                    np.mean(np.abs(ground_truth_change[valid]) / denominator[valid])
                ),
                "flow_temporal_residual_absrel": float(
                    np.mean(
                        np.abs(prediction_change[valid] - ground_truth_change[valid])
                        / denominator[valid]
                    )
                ),
            }
        )
    return rows


def mean_rows(rows: list[dict[str, float | int]], keys: list[str]) -> dict[str, float]:
    """Average requested per-frame or per-transition values equally."""
    summary: dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary[key] = float(np.nanmean(values))
    return summary
