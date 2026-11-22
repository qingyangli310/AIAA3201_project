"""Build nested high-coverage Verification Train1000/1200 from unused Train bases."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from common import (file_hash, read_jsonl, validate_rows, write_json, write_jsonl)
from official_executor import execute_plan
from prepare_data_500 import plan_key
from prepare_unused_scale import make_candidate

QUOTAS = (
    {"shortest": 250, "nonoptimal": 250, "goal_not_reached": 100,
     "obstacle_collision": 175, "out_of_bounds": 175, "invalid_action_token": 50},
    {"shortest": 50, "nonoptimal": 50, "goal_not_reached": 20,
     "obstacle_collision": 35, "out_of_bounds": 35, "invalid_action_token": 10},
)
BINNED = ("obstacle_collision", "out_of_bounds", "invalid_action_token")


def step_bin(step):
    if step == 0:
        return "step0"
    if step <= 2:
        return "step1_2"
    return "step3plus"


def find_candidate(base, category, wanted_bin, seed):
    attempts = 12 if wanted_bin else 1
    for attempt in range(attempts):
        row = make_candidate(base, category, seed + attempt * 100003)
        if row is None:
            continue
        if category == "goal_not_reached":
            if row["mutation"]["operation"] != "action_substitution" or len(row["candidate_plan"]) < 3:
                continue
        if wanted_bin and step_bin(row["expected_verification"]["first_error_step"]) != wanted_bin:
            continue
        return row
    return None


def select_phase(available, quotas, used_bases, used_plans, used_inputs, seed):
    phase = []
    for category, count in quotas.items():
        bins = (None,) if category not in BINNED else ("step0", "step1_2", "step3plus")
        bin_quotas = ([count] if bins == (None,) else
                      [count // 3 + int(i < count % 3) for i in range(3)])
        for wanted_bin, quota in zip(bins, bin_quotas):
            found = 0
            for base in available:
                if found == quota:
                    break
                base_id = base["base_sample_id"]
                if base_id in used_bases:
                    continue
                row = find_candidate(base, category, wanted_bin, seed)
                if row is None:
                    continue
                key = plan_key(row["grid"], row["candidate_plan"])
                if key in used_plans or row["input_text"] in used_inputs:
                    continue
                phase.append(row)
                found += 1
                used_bases.add(base_id)
                used_plans.add(key)
                used_inputs.add(row["input_text"])
            if found != quota:
                raise ValueError(f"not enough unused {category} rows in {wanted_bin}: {found}/{quota}")
    random.Random(seed + len(used_bases)).shuffle(phase)
    return phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-train", type=Path, default=Path("data/processed/nov14/train.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/frozen_metadata_20261116"))
    parser.add_argument("--generation-train", type=Path, required=True)
    parser.add_argument("--repair-train", type=Path, required=True)
    parser.add_argument("--additional-repair-train", type=Path)
    parser.add_argument("--original-verification-train", type=Path,
                        default=Path("data/processed/verification_500/verification_train.jsonl"))
    parser.add_argument("--prior-scale-train", type=Path,
                        default=Path("data/processed/verification_unused_scale/n1500/verification_train.jsonl"))
    parser.add_argument("--dev", type=Path,
                        default=Path("data/processed/verification_500/verification_dev.jsonl"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("data/processed/verification_quality_scale"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"refusing overwrite: {args.output_root}")
    started = time.perf_counter()
    freeze = json.loads((args.metadata / "frozen_dataset_20261116.json").read_text(encoding="utf-8"))
    if freeze["freeze_id"] != "project6-6x6-seed42-20261116":
        raise ValueError("unexpected freeze")
    if file_hash(args.full_train, True) != freeze["derived_file_sha256"]["data/processed/nov14/train.jsonl"]:
        raise ValueError("frozen Train source changed")
    split_ids = {}
    for split in ("train", "dev", "heldout_test"):
        path = args.metadata / f"{split}.json"
        if file_hash(path, True) != freeze["derived_file_sha256"][f"data/manifests/{split}.json"]:
            raise ValueError(f"frozen {split} manifest changed")
        split_ids[split] = set(json.loads(path.read_text(encoding="utf-8"))["environment_ids"])
    source_paths = {"generation": args.generation_train, "repair": args.repair_train,
                    "original_verification": args.original_verification_train,
                    "prior_scale": args.prior_scale_train}
    if args.additional_repair_train:
        source_paths["additional_repair"] = args.additional_repair_train
    sources = {name: read_jsonl(path) for name, path in source_paths.items()}
    expected = {"generation": 2000, "repair": 1500, "original_verification": 500,
                "prior_scale": 1500}
    for name, count in expected.items():
        if len(sources[name]) != count:
            raise ValueError(f"unexpected {name} count")
    dev = read_jsonl(args.dev)
    if len(dev) != 10:
        raise ValueError("expected frozen Dev10")
    all_old = [row for rows in sources.values() for row in rows]
    old_bases = {r["base_sample_id"] for r in all_old}
    old_inputs = {r["input_text"] for r in all_old}
    old_plans = set()
    for name, rows in sources.items():
        plan_field = "reference_actions" if name == "generation" else "candidate_plan"
        old_plans.update(plan_key(r["grid"], r[plan_field]) for r in rows)
    available = [r for r in read_jsonl(args.full_train) if r["base_sample_id"] not in old_bases]
    if len(available) < 1200 or any(r["environment_id"] not in split_ids["train"] for r in available):
        raise ValueError("insufficient frozen Train bases")
    random.Random(args.seed).shuffle(available)
    selected, used_bases, used_plans, used_inputs = [], set(old_bases), set(old_plans), set(old_inputs)
    source_hashes = {name: file_hash(path) for name, path in source_paths.items()}
    source_hashes["full_train_normalized"] = file_hash(args.full_train, True)
    source_hashes["reused_dev"] = file_hash(args.dev)
    args.output_root.mkdir(parents=True)
    for size, quotas in zip((1000, 1200), QUOTAS):
        selected.extend(select_phase(available, quotas, used_bases, used_plans, used_inputs, args.seed))
        if len(selected) != size:
            raise ValueError(f"wrong Train count for {size}")
        validate_rows(selected, dev, split_ids["heldout_test"])
        if any(execute_plan(r["grid"], r["candidate_plan"]) != r["executor_label"] for r in selected):
            raise ValueError("executor label mismatch")
        if {r["base_sample_id"] for r in selected} & old_bases:
            raise ValueError("old base ID reused")
        output = args.output_root / f"n{size}"
        output.mkdir()
        write_jsonl(output / "verification_train.jsonl", selected)
        write_jsonl(output / "verification_dev.jsonl", dev)
        write_json(output / "heldout_environment_ids.json", sorted(split_ids["heldout_test"]))
        invalid = [r for r in selected if not r["expected_verification"]["valid"]]
        summary = {
            "seed": args.seed, "freeze_id": freeze["freeze_id"], "train_count": size,
            "dev_count": len(dev), "source_hashes": source_hashes,
            "experiment_note": "Exploratory extra training beyond the original 4000-record cap; Dev10 reused unchanged.",
            "nested_in": "n1200" if size == 1000 else None,
            "selection": "Distinct unused base IDs; 50% valid; hard collision and boundary errors emphasized; goal_not_reached uses same-length substitution; first error steps 0, 1-2, 3+ stratified for hard errors.",
            "categories": dict(Counter(r["category"] for r in selected)),
            "reasons": dict(Counter(r["expected_verification"]["reason"] or "valid" for r in selected)),
            "error_step_bins": {reason: dict(Counter(step_bin(r["expected_verification"]["first_error_step"])
                                                       for r in invalid if r["category"] == reason))
                                for reason in BINNED},
            "train_environments": len({r["environment_id"] for r in selected}),
            "overlap_audit": {"old_base_ids": 0, "old_full_grid_plans": 0, "old_model_inputs": 0},
            "file_sha256": {name: file_hash(output / name) for name in
                            ("verification_train.jsonl", "verification_dev.jsonl", "heldout_environment_ids.json")},
            "cpu_preparation_seconds_total": time.perf_counter() - started,
        }
        write_json(output / "summary.json", summary)
        print(json.dumps({"size": size, "reasons": summary["reasons"],
                          "step_bins": summary["error_step_bins"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
