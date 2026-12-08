#!/usr/bin/env python3
"""Compare the full-clip forecasts' AbsRel on identical valid Sintel pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_sintel_jitter import read_sintel_array, resize_nearest


def score(training, run, baseline, candidate):
    sequence = baseline["sequence"]
    if sequence != candidate["sequence"]:
        raise ValueError("Score reports must have matching sequence IDs")
    files = sorted((training / "depth" / sequence).glob("*.dpt"))[:baseline["frames"]]
    with np.load(run / "hplus" / sequence / "inverse_depths_metric.npz") as archive:
        original = archive["depths"]
    fused = np.load(run / "fused" / sequence / "depths.npy", mmap_mode="r")
    if not len(files) == len(original) == len(fused) == baseline["frames"] == candidate["frames"]:
        raise ValueError(f"Unequal frame counts for {sequence}")
    counts = dict(raw=0, aligned=0)
    totals = {key: np.zeros(2) for key in counts}
    for path, a, b in zip(files, original, fused, strict=True):
        depth = read_sintel_array(path, 1)
        valid = np.isfinite(depth) & (depth > 1e-3)
        invalid = training / "invalid" / sequence / (path.stem + ".png")
        if invalid.is_file():
            valid &= cv2.imread(str(invalid), cv2.IMREAD_GRAYSCALE) == 0
        a, b = [resize_nearest(p, depth.shape) for p in (a, b)]
        aligned = (baseline["scale"] * a + baseline["shift"], candidate["scale"] * b + candidate["shift"])
        for key, (x, y) in (("raw", (a, b)), ("aligned", aligned)):
            common = valid & np.isfinite(x) & np.isfinite(y) & (x > 1e-8) & (y > 1e-8)
            truth = depth[common].astype(np.float64)
            counts[key] += truth.size
            totals[key] += [np.abs(1.0 / p[common].astype(np.float64) / truth - 1).sum()
                            for p in (x, y)]
    return {"sequence": sequence, "counts": counts,
            **{key: (totals[key] / counts[key]).tolist() for key in counts}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads((args.run / f"{method}.json").read_text())["sequences"] for method in ("hplus", "fused")]
    rows = [score(args.training, args.run, a, b) for a, b in zip(*reports, strict=True)]
    result = {"columns": ["original", "fused"], "sequences": rows}
    for key in ("raw", "aligned"):
        result[f"{key}_mean_sequence_absrel"] = np.mean([r[key] for r in rows], axis=0).tolist()
        result[f"{key}_common_pixels"] = sum(r["counts"][key] for r in rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
