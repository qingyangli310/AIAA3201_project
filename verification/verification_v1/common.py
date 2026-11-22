"""Verification data utilities; labels retain the original executor contract."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.prompts import build_verification_prompt, validate_grid
from src.models.output_parser import parse_verification
from src.models.day13_contract import executor_to_verification

GRID_FIELDS = ("environment_id", "rows", "cols", "start", "goal", "obstacles")

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

def file_hash(path, normalize=False):
    data = Path(path).read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if normalize else data).hexdigest()

def validate_rows(train, dev, heldout):
    for split, rows in (("train", train), ("dev", dev)):
        seen = set()
        for row in rows:
            validate_grid(row["grid"])
            if row["task"] != "verification" or row["split"] != split:
                raise ValueError("wrong task/split")
            if row["environment_id"] != row["grid"]["environment_id"]:
                raise ValueError("grid/environment mismatch")
            if row["input_text"] in seen:
                raise ValueError("duplicate model input")
            seen.add(row["input_text"])
            if row["input_text"] != build_verification_prompt(row["grid"], row["candidate_plan"]):
                raise ValueError("prompt changed")
            target, expected = executor_to_verification(row["executor_label"], row["candidate_plan"])
            if target != row["target_text"] or expected != row["expected_verification"]:
                raise ValueError("label differs from supplied executor ground truth")
    a, b = ({r["environment_id"] for r in rows} for rows in (train, dev))
    if a & b or (a | b) & set(heldout):
        raise ValueError("environment leakage")

def score(predictions):
    n = len(predictions)
    if not n:
        raise ValueError("empty evaluation")
    parsed = [p["parsed"] for p in predictions]
    expected = [p["expected_verification"] for p in predictions]
    f1 = {}
    for cls in (True, False):
        tp = sum(p["parse_success"] and p["valid"] == cls and y["valid"] == cls for p, y in zip(parsed, expected))
        fp = sum(p["parse_success"] and p["valid"] == cls and y["valid"] != cls for p, y in zip(parsed, expected))
        fn = sum(y["valid"] == cls and (not p["parse_success"] or p["valid"] != cls) for p, y in zip(parsed, expected))
        f1["valid" if cls else "invalid"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    invalid = [(p, y) for p, y in zip(parsed, expected) if not y["valid"]]
    def accuracy(pairs, fields):
        return sum(p["parse_success"] and all(p[k] == y[k] for k in fields) for p, y in pairs) / len(pairs) if pairs else None
    pairs = list(zip(parsed, expected))
    return {"count": n, "parse_rate": sum(p["parse_success"] for p in parsed) / n,
            "validity_accuracy": accuracy(pairs, ("valid",)), "validity_macro_f1": sum(f1.values()) / 2,
            "class_f1": f1, "structured_exact_accuracy": accuracy(pairs, ("valid", "first_error_step", "reason")),
            "invalid_count": len(invalid),
            "first_error_accuracy_on_invalid": accuracy(invalid, ("valid", "first_error_step")),
            "reason_accuracy_on_invalid": accuracy(invalid, ("valid", "reason")),
            "joint_error_accuracy_on_invalid": accuracy(invalid, ("valid", "first_error_step", "reason")),
            "unique_predictions": len({p["raw_output"] for p in predictions}),
            "by_reason": {reason: {"count": len(subset), "joint_accuracy": accuracy(subset, ("valid", "first_error_step", "reason"))}
                          for reason in sorted({y["reason"] for _, y in invalid})
                          for subset in [[(p, y) for p, y in invalid if y["reason"] == reason]]},
            "metric_note": "Parse failures count as wrong; invalid metrics divide by ALL ground-truth invalid rows."}
