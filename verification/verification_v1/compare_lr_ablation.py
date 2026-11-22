"""Compare final checkpoints on the same frozen Verification Dev50 records."""
import argparse
from collections import Counter
import json
from pathlib import Path

from common import file_hash, read_jsonl, score, write_json


FIELDS = ("valid", "first_error_step", "reason")


def correctness(row):
    prediction = row["parsed"]
    expected = row["expected_verification"]
    valid = bool(prediction["parse_success"] and prediction["valid"] == expected["valid"])
    joint = bool(valid and all(prediction[key] == expected[key] for key in FIELDS))
    return valid, joint


def summary(rows):
    metrics = score(rows)
    labels = Counter("valid" if row["parsed"]["valid"] else "invalid" if row["parsed"]["parse_success"]
                     else "parse_failure" for row in rows)
    by_reason = {}
    for reason in ("valid", "goal_not_reached", "obstacle_collision", "out_of_bounds", "invalid_action_token"):
        subset = [row for row in rows if (row["expected_verification"]["reason"] or "valid") == reason]
        by_reason[reason] = {"count": len(subset),
                             "validity_correct": sum(correctness(row)[0] for row in subset),
                             "joint_correct": sum(correctness(row)[1] for row in subset)}
    return {"metrics": metrics, "predicted_labels": dict(labels), "by_reason": by_reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-predictions", type=Path,
                        default=Path("baseline/dev_predictions_n1000_lr3e4_dev50.jsonl"))
    parser.add_argument("--baseline-report", type=Path,
                        default=Path("baseline/evaluation_report_n1000_lr3e4_dev50.json"))
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--dev", type=Path,
                        default=Path("data/processed/verification_dev50_quality/verification_dev.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing overwrite: {args.output}")
    base_report = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    new_report = json.loads((args.new_run / "run_report.json").read_text(encoding="utf-8"))
    if (base_report["status"] != "complete" or base_report["train_count"] != 1000 or
            new_report["status"] != "complete" or new_report["train_count"] != 1000 or
            new_report["dev_count"] != 50 or new_report["learning_rate"] != 1e-4 or
            new_report["final_predictions_checkpoint"] != "checkpoint-final"):
        raise ValueError("wrong experiment reports")
    baseline = read_jsonl(args.baseline_predictions)
    revised = read_jsonl(args.new_run / "dev_predictions.jsonl")
    dev = read_jsonl(args.dev)
    if not (len(baseline) == len(revised) == len(dev) == 50):
        raise ValueError("Dev lengths differ")
    if any(
        (a["verification_id"], a["target_text"]) !=
        (b["verification_id"], b["target_text"]) or
        (a["verification_id"], a["target_text"]) !=
        (c["verification_id"], c["target_text"])
        for a, b, c in zip(baseline, revised, dev)
    ):
        raise ValueError("predictions are not on the identical Dev50 rows")
    if abs(score(baseline)["validity_macro_f1"] - base_report["all50"]["validity_macro_f1"]) > 1e-12:
        raise ValueError("bundled baseline report and predictions differ")
    if abs(score(revised)["validity_macro_f1"] - new_report["final_metrics"]["dev"]["validity_macro_f1"]) > 1e-12:
        raise ValueError("new report and predictions differ")
    paired = {}
    for index, name in enumerate(("validity", "joint")):
        counts = Counter((correctness(a)[index], correctness(b)[index]) for a, b in zip(baseline, revised))
        paired[name] = {"both_correct": counts[(True, True)],
                        "old_only": counts[(True, False)], "new_only": counts[(False, True)],
                        "both_wrong": counts[(False, False)]}
    output = {"task": "verification_lr_ablation", "checkpoint_kind": "checkpoint-final",
              "baseline_learning_rate": 3e-4, "new_learning_rate": 1e-4,
              "dev_sha256": file_hash(args.dev),
              "baseline_predictions_sha256": file_hash(args.baseline_predictions),
              "new_predictions_sha256": file_hash(args.new_run / "dev_predictions.jsonl"),
              "baseline": summary(baseline), "new": summary(revised), "paired": paired}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    for name in ("baseline", "new"):
        metrics = output[name]["metrics"]
        print(f"{name}: Macro-F1={metrics['validity_macro_f1']:.3f}; "
              f"invalid joint={metrics['joint_error_accuracy_on_invalid']:.3f}; "
              f"predicted labels={output[name]['predicted_labels']}")
    print(f"paired: {paired}")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
