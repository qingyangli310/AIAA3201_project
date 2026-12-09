"""Extend frozen Verification Dev10 to 50 distinct Dev environments."""
from collections import Counter
import json
from pathlib import Path
import random
import time

from common import file_hash, read_jsonl, validate_rows, write_json, write_jsonl
from official_executor import execute_plan
from prepare_quality_scale import find_candidate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/nov14/dev.jsonl"
METADATA = ROOT / "data/frozen_metadata_20261116"
ORIGINAL = ROOT / "data/processed/verification_500/verification_dev.jsonl"
OUTPUT = ROOT / "data/processed/verification_dev50_quality"
SEED = 42
ADD = {"invalid_action_token": 6, "out_of_bounds": 5,
       "obstacle_collision": 5, "goal_not_reached": 4,
       "nonoptimal": 11, "shortest": 9}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"refusing overwrite: {OUTPUT}")
    started = time.perf_counter()
    freeze_path = METADATA / "frozen_dataset_20261116.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze["freeze_id"] != "project6-6x6-seed42-20261116":
        raise ValueError("unexpected freeze")
    if file_hash(SOURCE, True) != freeze["derived_file_sha256"]["data/processed/nov14/dev.jsonl"]:
        raise ValueError("frozen Dev pool changed")
    split_ids = {}
    for split in ("train", "dev", "heldout_test"):
        path = METADATA / f"{split}.json"
        if file_hash(path, True) != freeze["derived_file_sha256"][f"data/manifests/{split}.json"]:
            raise ValueError(f"frozen {split} manifest changed")
        split_ids[split] = set(json.loads(path.read_text(encoding="utf-8"))["environment_ids"])
    if any(split_ids[a] & split_ids[b] for a, b in
           (("train", "dev"), ("train", "heldout_test"), ("dev", "heldout_test"))):
        raise ValueError("frozen environment leakage")
    old = read_jsonl(ORIGINAL)
    pool = read_jsonl(SOURCE)
    if len(old) != 10 or len(pool) != freeze["splits"]["dev"]["sample_count"]:
        raise ValueError("unexpected source counts")
    if len({r["environment_id"] for r in old}) != 10:
        raise ValueError("old Dev10 does not have distinct environments")
    if any(r["environment_id"] not in split_ids["dev"] for r in old + pool):
        raise ValueError("non-Dev environment found")
    used_env = {r["environment_id"] for r in old}
    used_base = {r["base_sample_id"] for r in old}
    used_inputs = {r["input_text"] for r in old}
    available = list(pool)
    random.Random(SEED).shuffle(available)
    added = []
    for category, quota in ADD.items():
        found = 0
        for base in available:
            if found == quota:
                break
            if base["environment_id"] in used_env or base["base_sample_id"] in used_base:
                continue
            row = find_candidate(base, category, None, SEED)
            if row is None or row["input_text"] in used_inputs:
                continue
            row["split"] = "dev"
            if execute_plan(row["grid"], row["candidate_plan"]) != row["executor_label"]:
                raise ValueError("executor mismatch")
            added.append(row)
            used_env.add(row["environment_id"])
            used_base.add(row["base_sample_id"])
            used_inputs.add(row["input_text"])
            found += 1
        if found != quota:
            raise ValueError(f"insufficient unique Dev environments for {category}: {found}/{quota}")
    selected = old + added
    if len(selected) != 50 or len(used_env) != 50 or len(used_base) != 50:
        raise ValueError("Dev50 uniqueness check failed")
    validate_rows([], selected, split_ids["heldout_test"])
    if any(execute_plan(r["grid"], r["candidate_plan"]) != r["executor_label"] for r in selected):
        raise ValueError("Dev50 executor audit failed")
    if Counter("valid" if r["expected_verification"]["valid"] else "invalid" for r in selected) != {"valid": 25, "invalid": 25}:
        raise ValueError("unexpected label balance")
    OUTPUT.mkdir(parents=True)
    write_jsonl(OUTPUT / "verification_dev.jsonl", selected)
    write_json(OUTPUT / "dev_environment_ids.json", sorted(split_ids["dev"]))
    write_json(OUTPUT / "selected_ids.json", [{"verification_id": r["verification_id"],
               "base_sample_id": r["base_sample_id"], "environment_id": r["environment_id"],
               "category": r["category"], "reason": r["expected_verification"]["reason"],
               "cohort": "original10" if i < 10 else "added40"}
               for i, r in enumerate(selected)])
    summary = {"task": "verification", "seed": SEED, "freeze_id": freeze["freeze_id"],
        "count": 50, "original_count": 10, "added_count": 40,
        "environment_count": len(used_env), "construction":
        "Preserve original Dev10 in order; select 40 unused base IDs, one per previously unused frozen Dev environment; fixed seed42; controlled candidates; executor relabel; no model predictions used.",
        "added_category_quotas": ADD,
        "categories": dict(Counter(r["category"] for r in selected)),
        "reasons": dict(Counter(r["expected_verification"]["reason"] or "valid" for r in selected)),
        "source_sha256": {"frozen_dev_pool_normalized": file_hash(SOURCE, True),
            "original_dev10": file_hash(ORIGINAL), "frozen_metadata": file_hash(freeze_path)},
        "file_sha256": {name: file_hash(OUTPUT / name) for name in
            ("verification_dev.jsonl", "dev_environment_ids.json", "selected_ids.json")},
        "cpu_preparation_seconds": time.perf_counter() - started,
        "budget_note": "Formal use as Verification Dev50 requires Generation Dev100 and Repair Dev50, total 200; Repair reduction must be frozen separately."}
    write_json(OUTPUT / "summary.json", summary)
    print(json.dumps({"output": str(OUTPUT), "reasons": summary["reasons"],
                      "environments": summary["environment_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
