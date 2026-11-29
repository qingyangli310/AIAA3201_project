"""CPU-only analysis of saved NYU predictions. Never changes source predictions."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from nyu_data_eval import load_splits, read_sample, evaluate_depth, save_preview

METRICS = ("abs_rel", "rmse_m", "delta1")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_run(run_dir, data_dir):
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if config.get("status") != "complete" or config.get("split") != "train":
        raise ValueError("Only completed train/development runs are accepted; test GT is forbidden")
    if config.get("resolution_level") != 3:
        raise ValueError("Expected resolution_level=3")
    ids = [int(i) for i in config["image_ids"]]
    train_ids = set(load_splits(data_dir)["train"].tolist())
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= train_ids:
        raise ValueError("Run IDs must be unique and belong to the official train split")
    for i in ids:
        if not (run_dir / f"{i:04d}" / "pred_depth_m.npy").is_file():
            raise FileNotFoundError(f"Missing prediction for image_id={i}")
    return ids


def split_development(ids, seed=42, validation_fraction=0.2):
    if len(ids) < 5 or not 0 < validation_fraction < 1:
        raise ValueError("Need at least 5 images and a validation fraction between 0 and 1")
    shuffled = np.random.default_rng(seed).permutation(sorted(ids)).tolist()
    count = max(1, min(len(ids) - 1, round(len(ids) * validation_fraction)))
    return sorted(shuffled[count:]), sorted(shuffled[:count])


def fit_scale(samples, scales=None):
    """Fixed grid minimizes equal-image mean AbsRel, using the unchanged evaluator.

    Only fitting samples are passed here. Scaling precedes evaluator clipping.
    This is a grid optimum, not a claim of a continuous global optimum.
    """
    if not samples:
        raise ValueError("Empty fitting set")
    scales = np.linspace(0.5, 2.0, 61) if scales is None else np.asarray(scales)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Scales must be finite and positive")
    curve = []
    for s in scales:
        score = np.mean([evaluate_depth(pred * float(s), gt)["abs_rel"]
                         for pred, gt in samples])
        curve.append(dict(scale=float(s), fit_abs_rel=float(score)))
    best = min(curve, key=lambda row: (row["fit_abs_rel"], abs(row["scale"] - 1)))
    return best["scale"], curve


def compare(samples, scale, subset):
    rows = []
    for image_id, (pred, gt) in samples.items():
        before, after = evaluate_depth(pred, gt), evaluate_depth(pred * scale, gt)
        rows.append(dict(image_id=image_id, subset=subset,
                         **{f"baseline_{k}": before[k] for k in METRICS},
                         **{f"calibrated_{k}": after[k] for k in METRICS}))
    summary = dict(count=len(rows))
    for k in METRICS:
        a = float(np.mean([r[f"baseline_{k}"] for r in rows]))
        b = float(np.mean([r[f"calibrated_{k}"] for r in rows]))
        summary[k] = dict(baseline=a, calibrated=b, delta_after_minus_before=b-a)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["failures", "calibrate"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nyu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priority", type=int, nargs="+", default=[96, 114, 91])
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    ids = validate_run(args.run_dir, args.data_dir)
    # Protect source data even if a user accidentally selects a source subdirectory.
    out = args.output.resolve()
    for source in (args.run_dir.resolve(), args.data_dir.resolve()):
        if out == source or source in out.parents:
            parser.error("Output must be outside the source run and data directories")
    if args.top < 1 or (out.exists() and any(out.iterdir())):
        parser.error("top must be positive and output must be new/empty")
    if args.mode == "calibrate":
        fit_ids, validation_ids = split_development(ids, args.seed, args.validation_fraction)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(status="running", source_run=str(args.run_dir.resolve()),
                    image_ids=ids, id_convention="zero-based, same as nyu_infer.py",
                    resolution_level=3, mode=args.mode)
    write_json(out / "analysis_run.json", manifest)
    try:
        with h5py.File(args.data_dir / "nyu_depth_v2_labeled.mat", "r") as dataset:
            def read(i):
                _, gt = read_sample(dataset, i)
                pred = np.load(args.run_dir / f"{i:04d}" / "pred_depth_m.npy", allow_pickle=False)
                evaluate_depth(pred, gt)  # Reject wrong shapes and NaN/Inf before fitting.
                return pred.astype(np.float64), gt

            if args.mode == "failures":
                rows = [dict(image_id=i, **evaluate_depth(*read(i))) for i in ids]
                ranked_abs = sorted(rows, key=lambda r: (-r["abs_rel"], r["image_id"]))
                ranked_rmse = sorted(rows, key=lambda r: (-r["rmse_m"], r["image_id"]))
                write_csv(out / "rank_abs_rel.csv", ranked_abs)
                write_csv(out / "rank_rmse.csv", ranked_rmse)
                selected = list(dict.fromkeys([i for i in args.priority if i in ids] +
                    [r["image_id"] for r in ranked_abs[:args.top] + ranked_rmse[:args.top]]))
                for i in selected:
                    rgb, gt = read_sample(dataset, i)
                    pred, _ = read(i)
                    save_preview(out / f"{i:04d}_preview.png", rgb, gt, pred)
                manifest.update(selected_ids=selected,
                                missing_priority_ids=[i for i in args.priority if i not in ids],
                                note="Rankings recomputed using the course evaluator; inspect images for causes")
            else:
                fitting = {i: read(i) for i in fit_ids}
                print(f"Fitting on {len(fit_ids)} train images; holding out {len(validation_ids)}", flush=True)
                scale, curve = fit_scale(list(fitting.values()))
                fit_rows, fit_summary = compare(fitting, scale, "fit")
                del fitting
                # Validation GT is read only after scale selection is finished.
                validation = {i: read(i) for i in validation_ids}
                val_rows, val_summary = compare(validation, scale, "validation")
                calibration = dict(scale=scale, seed=args.seed, fit_ids=fit_ids,
                    validation_ids=validation_ids, validation_fraction=args.validation_fraction,
                    source_run=str(args.run_dir.resolve()), resolution_level=3,
                    objective="Equal-image mean course AbsRel on fit subset only",
                    search="Fixed 61-point grid [0.5,2.0], step 0.025; ties prefer scale nearest 1",
                    boundary_optimum=scale in (0.5, 2.0),
                    protocol="scale raw prediction, then clip [0.001,10]; crop [45:471,41:601]; finite GT 0.001<z<10",
                    validation_note="Internal development holdout; these images were previously inspected. Not an independent test score. Do not tune on this validation result.",
                    fit=fit_summary, validation=val_summary)
                write_json(out / "scale_calibration.json", calibration)
                write_csv(out / "scale_search.csv", curve)
                write_csv(out / "comparison_per_image.csv", fit_rows + val_rows)
                print(json.dumps(calibration, indent=2), flush=True)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out / "analysis_run.json", manifest)


if __name__ == "__main__":
    main()
