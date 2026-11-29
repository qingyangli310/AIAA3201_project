#!/usr/bin/env python3
"""Evaluate one predicted depth sequence against ground-truth depth."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from aiaa3201.depth_metrics import (
    EvaluationConfig,
    align_depth_sequence,
    evaluate_frames,
    flow_temporal_metrics,
    mean_rows,
    valid_depth_mask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prediction-key", default=None)
    parser.add_argument("--ground-truth-key", default=None)
    parser.add_argument("--valid-mask", type=Path)
    parser.add_argument("--valid-mask-key", default=None)
    parser.add_argument("--flow-pairs", type=Path)
    parser.add_argument("--flow-key", default=None)
    parser.add_argument("--flow-valid-mask", type=Path)
    parser.add_argument("--flow-valid-mask-key", default=None)
    parser.add_argument(
        "--alignment",
        choices=("none", "scale", "scale_shift_inverse"),
        default="none",
    )
    parser.add_argument(
        "--prediction-domain",
        choices=("depth", "inverse_depth"),
        default="depth",
        help="Semantic domain stored in the prediction array",
    )
    parser.add_argument("--min-depth", type=float, default=0.001)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--edge-percentile", type=float, default=90.0)
    return parser.parse_args()


def load_array(path: Path, key: str | None = None) -> np.ndarray:
    resolved = path.resolve()
    if resolved.suffix == ".npy":
        if key is not None:
            raise ValueError(f"--*-key is not valid for NPY input: {resolved}")
        return np.asarray(np.load(resolved))
    if resolved.suffix == ".npz":
        with np.load(resolved) as archive:
            selected = key
            if selected is None:
                if len(archive.files) != 1:
                    raise ValueError(
                        f"NPZ contains {archive.files}; specify the required key"
                    )
                selected = archive.files[0]
            if selected not in archive:
                raise ValueError(f"key {selected!r} not found in {resolved}")
            return np.asarray(archive[selected])
    raise ValueError(f"expected .npy or .npz input, got {resolved}")


def resize_prediction(prediction: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if prediction.shape[0] != shape[0]:
        raise ValueError(
            f"frame count mismatch: prediction {prediction.shape[0]}, ground truth {shape[0]}"
        )
    if prediction.shape[1:] == shape[1:]:
        return np.asarray(prediction, dtype=np.float32)
    height, width = shape[1:]
    return np.stack(
        [cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR) for frame in prediction]
    ).astype(np.float32)


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config = EvaluationConfig(
        alignment=args.alignment,
        prediction_domain=args.prediction_domain,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        edge_percentile=args.edge_percentile,
    )
    config.validate()
    ground_truth = np.asarray(
        load_array(args.ground_truth, args.ground_truth_key), dtype=np.float32
    )
    if ground_truth.ndim != 3:
        raise ValueError(f"ground truth must have shape T x H x W, got {ground_truth.shape}")
    prediction = resize_prediction(
        np.asarray(load_array(args.prediction, args.prediction_key), dtype=np.float32),
        ground_truth.shape,
    )
    supplied_mask = None
    if args.valid_mask:
        supplied_mask = load_array(args.valid_mask, args.valid_mask_key).astype(bool)
    mask = valid_depth_mask(
        ground_truth, config.min_depth, config.max_depth, supplied_mask
    )
    aligned, alignment_parameters = align_depth_sequence(
        prediction, ground_truth, mask, config
    )
    frame_rows = evaluate_frames(
        aligned, ground_truth, mask, config.edge_percentile
    )
    accuracy = mean_rows(
        frame_rows,
        [
            "valid_fraction",
            "abs_rel",
            "rmse",
            "delta1",
            "edge_fraction",
            "edge_abs_rel",
            "edge_rmse",
            "edge_delta1",
        ],
    )

    transition_rows: list[dict[str, float | int]] = []
    temporal = None
    if args.flow_pairs:
        flow = load_array(args.flow_pairs, args.flow_key)
        flow_mask = None
        if args.flow_valid_mask:
            flow_mask = load_array(
                args.flow_valid_mask, args.flow_valid_mask_key
            ).astype(bool)
        transition_rows = flow_temporal_metrics(
            aligned, ground_truth, mask, flow, flow_mask
        )
        temporal = mean_rows(
            transition_rows,
            [
                "valid_fraction",
                "prediction_opw_absrel",
                "ground_truth_opw_absrel",
                "flow_temporal_residual_absrel",
            ],
        )

    result = {
        "prediction": str(args.prediction.resolve()),
        "ground_truth": str(args.ground_truth.resolve()),
        "shape": list(ground_truth.shape),
        "alignment": alignment_parameters,
        "depth_range_m": [config.min_depth, config.max_depth],
        "frame_weighting": "equal_per_frame",
        "edge_definition": f"top {100.0 - config.edge_percentile:.1f}% ground-truth Sobel magnitude",
        "accuracy": accuracy,
        "temporal": temporal,
        "temporal_metric_note": (
            "flow_temporal_residual_absrel compares predicted motion-aligned depth change "
            "with ground-truth change; it is not official pose-based TAE"
            if temporal is not None
            else "no flow supplied; temporal metrics not computed"
        ),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_csv(output.with_name(output.stem + "_frames.csv"), frame_rows)
    if transition_rows:
        write_csv(output.with_name(output.stem + "_transitions.csv"), transition_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
