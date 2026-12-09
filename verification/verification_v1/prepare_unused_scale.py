"""Build nested Verification 1000/1200/1500 Train sets from unused base samples.

These are exploratory sets outside the original 4000-record training allocation.
All three runs reuse the frozen Verification Dev10 for matched model selection.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from common import (GRID_FIELDS, build_verification_prompt, executor_to_verification,
                    file_hash, read_jsonl, validate_rows, write_json, write_jsonl)
from official_executor import ACTION_DELTAS, execute_plan
from prepare_data_500 import plan_key

SIZES = (1000, 1200, 1500)
PHASE_QUOTAS = (
    {"shortest": 250, "nonoptimal": 250, "goal_not_reached": 125,
     "obstacle_collision": 125, "out_of_bounds": 125, "invalid_action_token": 125},
    {"shortest": 50, "nonoptimal": 50, "goal_not_reached": 25,
     "obstacle_collision": 25, "out_of_bounds": 25, "invalid_action_token": 25},
    {"shortest": 75, "nonoptimal": 75, "goal_not_reached": 38,
     "obstacle_collision": 38, "out_of_bounds": 37, "invalid_action_token": 37},
)


def make_candidate(base, category, seed):
    grid = {key: base[key] for key in GRID_FIELDS}
    plan = list(base["shortest_plan"])
    rng = random.Random(f"{seed}:{base['base_sample_id']}:{category}")
    if category in ("shortest", "nonoptimal"):
        candidate = list(base[f"{category}_plan"])
        label = base[f"{category}_executor_label"]
        if not label["success"] or execute_plan(grid, candidate) != label:
            raise ValueError("invalid frozen positive label")
        mutation = None
    elif category == "goal_not_reached":
        if not plan:
            return None
        candidate = label = mutation = None
        actions = tuple(ACTION_DELTAS)
        options = [
            ("action_substitution", i, plan[:i] + [a] + plan[i+1:])
            for i in range(len(plan)) for a in actions if a != plan[i]
        ]
        rng.shuffle(options)
        for operation, position, altered in options:
            checked = execute_plan(grid, altered)
            if checked["reason"] == category:
                candidate, label = altered, checked
                mutation = {"operation": operation, "position": position}
                break
        if candidate is None:
            options = [("action_insertion", i, plan[:i] + [a] + plan[i:])
                       for i in range(len(plan)+1) for a in actions]
            rng.shuffle(options)
            for operation, position, altered in options:
                checked = execute_plan(grid, altered)
                if checked["reason"] == category:
                    candidate, label = altered, checked
                    mutation = {"operation": operation, "position": position}
                    break
        if candidate is None:
            cut = rng.randrange(len(plan))
            candidate = plan[:cut]
            label = execute_plan(grid, candidate)
            mutation = {"operation": "premature_stopping", "position": cut}
    elif category == "invalid_action_token":
        if not plan:
            return None
        position = rng.randrange(len(plan))
        candidate = plan[:position] + ["jump"] + plan[position+1:]
        label = execute_plan(grid, candidate)
        mutation = {"operation": "action_substitution", "position": position}
    else:
        trace = execute_plan(grid, plan)["trace"]
        options = []
        for position, (row, col) in enumerate(trace):
            for action, (dr, dc) in ACTION_DELTAS.items():
                nxt = (row + dr, col + dc)
                collision = nxt in {tuple(p) for p in grid["obstacles"]}
                boundary = not (0 <= nxt[0] < grid["rows"] and 0 <= nxt[1] < grid["cols"])
                if (category == "obstacle_collision" and collision or
                        category == "out_of_bounds" and boundary):
                    if position < len(plan) and action != plan[position]:
                        options.append(("action_substitution", position,
                                        plan[:position] + [action] + plan[position+1:]))
                    options.append(("action_insertion", position,
                                    plan[:position] + [action] + plan[position:]))
        if not options:
            return None
        rng.shuffle(options)
        operation, position, candidate = options[0]
        label = execute_plan(grid, candidate)
        mutation = {"operation": operation, "position": position}
    if category not in ("shortest", "nonoptimal") and label["reason"] != category:
        raise ValueError(f"executor reason mismatch: {category}")
    prompt = build_verification_prompt(grid, candidate)
    target, expected = executor_to_verification(label, candidate)
    return {"task": "verification", "split": "train", "base_sample_id": base["base_sample_id"],
            "verification_id": "verify_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "environment_id": grid["environment_id"], "grid": grid,
            "candidate_plan": candidate, "category": category, "mutation": mutation,
            "executor_label": label, "expected_verification": expected,
            "input_text": prompt, "target_text": target,
            "source_file": base["source_file"], "source_index": base["source_index"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-train", type=Path, default=Path("data/processed/nov14/train.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/frozen_metadata_20261116"))
    parser.add_argument("--generation-train", type=Path, required=True)
    parser.add_argument("--repair-train", type=Path, required=True)
    parser.add_argument("--original-verification-train", type=Path,
                        default=Path("data/processed/verification_500/verification_train.jsonl"))
    parser.add_argument("--original-verification-dev", type=Path,
                        default=Path("data/processed/verification_500/verification_dev.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/verification_unused_scale"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"refusing overwrite: {args.output_root}")
    start = time.perf_counter()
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
    if any(split_ids[a] & split_ids[b] for a, b in (("train", "dev"), ("train", "heldout_test"), ("dev", "heldout_test"))):
        raise ValueError("environment split leakage")
    generation = read_jsonl(args.generation_train)
    repair = read_jsonl(args.repair_train)
    old_verification = read_jsonl(args.original_verification_train)
    dev = read_jsonl(args.original_verification_dev)
    if (len(generation), len(repair), len(old_verification), len(dev)) != (2000, 1500, 500, 10):
        raise ValueError("unexpected original task record counts")
    used_base_ids = {r["base_sample_id"] for r in generation + repair + old_verification}
    used_plans = ({plan_key(r["grid"], r["reference_actions"]) for r in generation} |
                  {plan_key(r["grid"], r["candidate_plan"]) for r in repair + old_verification})
    used_inputs = {r["input_text"] for r in generation + repair + old_verification}
    full = read_jsonl(args.full_train)
    available = [r for r in full if r["base_sample_id"] not in used_base_ids]
    if len(available) < max(SIZES):
        raise ValueError("insufficient unused base samples")
    if any(r["environment_id"] not in split_ids["train"] for r in available):
        raise ValueError("non-Train source environment")
    rng = random.Random(args.seed)
    rng.shuffle(available)
    selected, selected_bases, selected_plans, selected_inputs = [], set(), set(), set()
    for size, quotas in zip(SIZES, PHASE_QUOTAS):
        phase = []
        for category, count in quotas.items():
            for base in available:
                if len([r for r in phase if r["category"] == category]) == count:
                    break
                if base["base_sample_id"] in selected_bases:
                    continue
                row = make_candidate(base, category, args.seed)
                if row is None:
                    continue
                key = plan_key(row["grid"], row["candidate_plan"])
                if key in used_plans or key in selected_plans or row["input_text"] in used_inputs or row["input_text"] in selected_inputs:
                    continue
                phase.append(row)
                selected_bases.add(row["base_sample_id"])
                selected_plans.add(key)
                selected_inputs.add(row["input_text"])
            if sum(r["category"] == category for r in phase) != count:
                raise ValueError(f"not enough unused samples for {category} at size {size}")
        rng.shuffle(phase)
        selected.extend(phase)
        if len(selected) != size:
            raise ValueError(f"wrong phase size: {size}")
    source_hashes = {"full_train": file_hash(args.full_train, True),
                     "generation_train": file_hash(args.generation_train),
                     "repair_train": file_hash(args.repair_train),
                     "original_verification_train": file_hash(args.original_verification_train),
                     "reused_verification_dev": file_hash(args.original_verification_dev)}
    args.output_root.mkdir(parents=True)
    for size in SIZES:
        rows = selected[:size]
        validate_rows(rows, dev, split_ids["heldout_test"])
        if len({r["base_sample_id"] for r in rows}) != size or {r["base_sample_id"] for r in rows} & used_base_ids:
            raise ValueError("base sample reuse")
        if any(execute_plan(r["grid"], r["candidate_plan"]) != r["executor_label"] for r in rows):
            raise ValueError("executor label mismatch")
        output = args.output_root / f"n{size}"
        output.mkdir()
        write_jsonl(output / "verification_train.jsonl", rows)
        write_jsonl(output / "verification_dev.jsonl", dev)
        write_json(output / "heldout_environment_ids.json", sorted(split_ids["heldout_test"]))
        summary = {"seed": args.seed, "freeze_id": freeze["freeze_id"], "train_count": size,
                   "dev_count": len(dev), "source_hashes": source_hashes,
                   "experiment_note": "Exploratory extra training outside the original 4000-record cap; all new Train base IDs are unused by the original three tasks; Dev10 is reused unchanged.",
                   "nested_in": f"n{SIZES[SIZES.index(size)+1]}" if size != SIZES[-1] else None,
                   "selection": "One record per unused base ID; 50% valid and 50% invalid; four invalid reasons approximately balanced; executor labels; seed 42.",
                   "categories": dict(Counter(r["category"] for r in rows)),
                   "reasons": dict(Counter(r["expected_verification"]["reason"] or "valid" for r in rows)),
                   "train_environments": len({r["environment_id"] for r in rows}),
                   "overlap_audit": {"old_base_ids": 0, "old_full_grid_plans": 0, "old_model_inputs": 0},
                   "file_sha256": {name: file_hash(output / name) for name in
                                   ("verification_train.jsonl", "verification_dev.jsonl", "heldout_environment_ids.json")},
                   "cpu_preparation_seconds_total": time.perf_counter() - start}
        write_json(output / "summary.json", summary)
        print(json.dumps({"size": size, "reasons": summary["reasons"],
                          "environments": summary["train_environments"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
