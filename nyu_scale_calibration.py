"""Part 3 Direction B: CPU-only global scale calibration of saved NYU depths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from nyu_data_eval import evaluate_depth, load_splits

METRICS = ("abs_rel", "rmse_m", "delta1")
PROTOCOL = "course_crop_45:471_41:601_gt_open_0.001_10_scale_then_clip_equal_image_v1"
# Predeclared method: never choose the grid or objective using validation/test GT.
SCALES = np.linspace(0.5, 2.0, 61)
MODEL_KEYS = ("model", "model_commit", "resolution_level", "precision")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_run(run_dir, splits, split):
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if config.get("status") != "complete" or config.get("split") != split:
        raise ValueError(f"Expected completed {split} run; calibration never accepts test runs")
    ids = config.get("image_ids", [])
    if (any(type(i) is not int for i in ids) or len(ids) != len(splits[split])
            or set(ids) != set(splits[split].tolist())):
        raise ValueError(f"Run must contain exactly the entire official {split} split")
    if config.get("completed_images") != len(ids):
        raise ValueError("completed_images does not match the full split")
    if any(key not in config for key in MODEL_KEYS):
        raise ValueError("Missing inference configuration for model compatibility check")
    for i in ids:
        if not (run_dir / f"{i:04d}" / "pred_depth_m.npy").is_file():
            raise FileNotFoundError(f"Missing saved prediction: image_id={i}")
    return config, sorted(ids)


def split_development(ids, seed=42, fraction=0.2):
    if len(ids) < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two images and 0 < validation fraction < 1")
    shuffled = np.random.default_rng(seed).permutation(sorted(ids)).tolist()
    n = max(1, min(len(ids) - 1, round(len(ids) * fraction)))
    return sorted(shuffled[n:]), sorted(shuffled[:n])


def read_prediction(dataset, run_dir, image_id):
    # Read only the explicitly selected GT slice; no RGB/model/GPU is needed.
    gt = dataset["depths"][image_id].T.astype(np.float32)
    pred = np.load(run_dir / f"{image_id:04d}" / "pred_depth_m.npy", allow_pickle=False)
    evaluate_depth(pred, gt)  # Same shape, finite-value and GT checks as baseline.
    return pred.astype(np.float64), gt


def search_curve(dataset, run_dir, ids, scales=SCALES):
    """Stream one image at a time; each image contributes one mean AbsRel."""
    total = np.zeros(len(scales), dtype=np.float64)
    if not ids:
        raise ValueError("Empty fitting set")
    for position, image_id in enumerate(ids):
        pred, gt = read_prediction(dataset, run_dir, image_id)
        total += [evaluate_depth(pred * float(s), gt)["abs_rel"] for s in scales]
        if (position + 1) % 25 == 0 or position + 1 == len(ids):
            print(f"Scale search: {position + 1}/{len(ids)} images", flush=True)
    return total / len(ids)


def select_scale(curve, scales=SCALES):
    index = min(range(len(scales)), key=lambda j: (curve[j], abs(scales[j] - 1)))
    return float(scales[index]), index in (0, len(scales) - 1)


def comparison(dataset, run_dir, ids, scale, subset):
    rows = []
    for image_id in ids:
        pred, gt = read_prediction(dataset, run_dir, image_id)
        before = evaluate_depth(pred, gt)
        after = evaluate_depth(pred * scale, gt)  # Scale RAW prediction before clipping.
        rows.append(dict(image_id=image_id, subset=subset, scale=scale,
                         valid_pixels=before["valid_pixels"],
                         **{f"baseline_{k}": before[k] for k in METRICS},
                         **{f"calibrated_{k}": after[k] for k in METRICS}))
    summary = {"count": len(rows), "scale": scale}
    for key in METRICS:
        baseline = float(np.mean([r[f"baseline_{key}"] for r in rows]))
        calibrated = float(np.mean([r[f"calibrated_{key}"] for r in rows]))
        summary[key] = dict(baseline=baseline, calibrated=calibrated,
                            delta_after_minus_before=calibrated - baseline)
    return rows, summary


def load_calibration(path, splits, config):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if (artifact.get("schema_version") != 1 or artifact.get("status") != "complete"
            or artifact.get("protocol") != PROTOCOL or artifact.get("fit_split") != "train"
            or artifact.get("stage") != "refit_all_development"):
        raise ValueError("Expected a completed final development calibration, not a holdout scale")
    ids = artifact.get("final_fit_ids", [])
    if len(ids) != len(splits["train"]) or set(ids) != set(splits["train"].tolist()):
        raise ValueError("Final scale must be fitted on exactly the official development split")
    scale = artifact["scale"]
    if isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fixed scale")
    if artifact.get("inference_config") != {k: config[k] for k in MODEL_KEYS}:
        raise ValueError("Test inference configuration differs from calibration source")
    return float(scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate-test"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nyu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if (args.mode == "evaluate-test") != (args.calibration is not None):
        parser.error("--calibration is required only for evaluate-test")
    splits = load_splits(args.data_dir)  # IDs only; no test GT read during fit.
    config, ids = validate_run(args.run_dir, splits,
                               "train" if args.mode == "fit" else "test")
    if args.mode == "fit":
        fit_ids, val_ids = split_development(ids, args.seed, args.validation_fraction)
    else:
        # Freeze and validate s before opening the GT file.
        scale = load_calibration(args.calibration, splits, config)
    out = args.output.resolve()
    for source in (args.run_dir.resolve(), args.data_dir.resolve()):
        if out == source or source in out.parents:
            parser.error("Output must be outside source prediction/data directories")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(status="running", mode=args.mode, source_run=str(args.run_dir.resolve()),
                    protocol=PROTOCOL, image_ids=ids,
                    source_run_sha256=hashlib.sha256((args.run_dir / "run.json").read_bytes()).hexdigest())
    write_json(out / "analysis_run.json", manifest)
    try:
        with h5py.File(args.data_dir / "nyu_depth_v2_labeled.mat", "r") as dataset:
            if args.mode == "fit":
                fit_curve = search_curve(dataset, args.run_dir, fit_ids)
                holdout_scale, holdout_boundary = select_scale(fit_curve)
                fit_rows, fit_summary = comparison(dataset, args.run_dir, fit_ids, holdout_scale, "fit")
                val_rows, val_summary = comparison(dataset, args.run_dir, val_ids, holdout_scale, "validation")
                validation = dict(scale=holdout_scale, boundary_optimum=holdout_boundary,
                                  fit=fit_summary, validation=val_summary)
                write_json(out / "validation_summary.json", validation)
                write_csv(out / "holdout_per_image.csv", fit_rows + val_rows)
                print(json.dumps(validation, indent=2), flush=True)
                # Method is fixed in advance. Only now include held-out development GT.
                val_curve = search_curve(dataset, args.run_dir, val_ids)
                all_curve = (fit_curve * len(fit_ids) + val_curve * len(val_ids)) / len(ids)
                final_scale, final_boundary = select_scale(all_curve)
                rows, summary = comparison(dataset, args.run_dir, ids, final_scale, "development_refit")
                write_csv(out / "development_refit_per_image.csv", rows)
                write_csv(out / "scale_search.csv", [dict(scale=float(s), fit_abs_rel=float(f),
                          all_development_abs_rel=float(a)) for s, f, a in zip(SCALES, fit_curve, all_curve)])
                write_json(out / "scale_calibration.json", dict(
                    schema_version=1, status="complete", stage="refit_all_development",
                    scale=final_scale, fit_split="train", final_fit_ids=ids,
                    protocol=PROTOCOL, inference_config={k: config[k] for k in MODEL_KEYS},
                    source_run=manifest["source_run"], source_run_sha256=manifest["source_run_sha256"],
                    id_convention="zero-based dataset index, as in nyu_infer.py",
                    method="Minimize equal-image mean course AbsRel over fixed 61-point grid [0.5,2.0]; ties prefer nearest 1. Grid optimum, not continuous optimum.",
                    scales=SCALES.tolist(), seed=args.seed, validation_fraction=args.validation_fraction,
                    fit_ids=fit_ids, validation_ids=val_ids, holdout=validation,
                    final_boundary_optimum=final_boundary, development_refit=summary,
                    note="Holdout uses fit-only scale. Refit scores are in-sample, not validation/test. No test GT used. Do not retune using test results."))
                print(f"Final scale={final_scale}; boundary optimum={final_boundary}", flush=True)
            else:
                rows, summary = comparison(dataset, args.run_dir, ids, scale, "test")
                write_csv(out / "test_per_image.csv", rows)
                summary.update(split="test", final_test_result=True, protocol=PROTOCOL,
                               calibration=str(args.calibration.resolve()),
                               calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest())
                write_json(out / "test_summary.json", summary)
                print(json.dumps(summary, indent=2), flush=True)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out / "analysis_run.json", manifest)


if __name__ == "__main__":
    main()
