"""Prepare 500 Verification Train and 10 Dev records within the team budget."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from common import GRID_FIELDS, file_hash, read_jsonl, validate_rows, write_json, write_jsonl
from prepare_data import CORRUPTIONS, candidates, select
from official_executor import ACTION_DELTAS, execute_plan


def plan_key(grid, plan):
    return (json.dumps(grid, sort_keys=True, separators=(",", ":")), tuple(plan))


def make_errors(base, seed):
    """Introduce one controlled action edit and label it with A's executor semantics."""
    result = []
    actions = tuple(ACTION_DELTAS)
    for row in base:
        grid = {field: row[field] for field in GRID_FIELDS}
        plan = list(row["shortest_plan"])
        for kind in CORRUPTIONS:
            rng = random.Random(f"{seed}:{row['base_sample_id']}:{kind}")
            options = []
            if kind == "action_substitution":
                options = [(i, plan[:i] + [a] + plan[i+1:]) for i in range(len(plan)) for a in actions if a != plan[i]]
            elif kind == "action_deletion":
                options = [(i, plan[:i] + plan[i+1:]) for i in range(len(plan))]
            elif kind == "action_insertion":
                options = [(i, plan[:i] + [a] + plan[i:]) for i in range(len(plan)+1) for a in actions]
            else:
                options = [(i, plan[:i]) for i in range(len(plan))]
            rng.shuffle(options)
            for position, altered in options:
                label = execute_plan(grid, altered)
                if not label["success"]:
                    result.append({"base_sample_id": row["base_sample_id"], "grid": grid,
                                   "corrupted_plan": altered, "executor_label": label,
                                   "source_plan_id": row["base_sample_id"] + ":shortest",
                                   "corruption_type": kind, "corruption_position": position,
                                   "corruption_seed": seed})
                    break
    return result


def select_distinct_bases(rows, quotas, seed):
    rng = random.Random(seed)
    selected, bases, inputs, plans = [], set(), set(), set()
    env_counts, reason_counts = Counter(), Counter()
    for category, count in quotas.items():
        remaining = [r for r in rows if r["category"] == category]
        rng.shuffle(remaining)
        for _ in range(count):
            available = [r for r in remaining if r["base_sample_id"] not in bases and r["input_text"] not in inputs
                         and plan_key(r["grid"], r["candidate_plan"]) not in plans]
            if not available:
                raise ValueError(f"not enough distinct base samples for {category}")
            row = min(available, key=lambda r: (reason_counts[r["expected_verification"]["reason"]],
                                                env_counts[r["environment_id"]]))
            selected.append(row)
            bases.add(row["base_sample_id"])
            inputs.add(row["input_text"])
            plans.add(plan_key(row["grid"], row["candidate_plan"]))
            reason_counts[row["expected_verification"]["reason"]] += 1
            env_counts[row["environment_id"]] += 1
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-train", type=Path, default=Path("data/processed/nov14/train.jsonl"))
    parser.add_argument("--pilot", type=Path, default=Path("github_delivery/data/samples/nov14_pilot"))
    parser.add_argument("--metadata", type=Path, default=Path("data/frozen_metadata_20261116"))
    parser.add_argument("--generation-train", type=Path, required=True)
    parser.add_argument("--repair-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/verification_500"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing overwrite: {args.output}")
    started = time.perf_counter()
    freeze = json.loads((args.metadata / "frozen_dataset_20261116.json").read_text(encoding="utf-8"))
    if freeze["freeze_id"] != "project6-6x6-seed42-20261116":
        raise ValueError("unexpected freeze")
    split_ids = {}
    for split in ("train", "dev", "heldout_test"):
        path = args.metadata / f"{split}.json"
        if file_hash(path, True) != freeze["derived_file_sha256"][f"data/manifests/{split}.json"]:
            raise ValueError(f"frozen manifest changed: {split}")
        split_ids[split] = set(json.loads(path.read_text(encoding="utf-8"))["environment_ids"])
    if any(split_ids[a] & split_ids[b] for a, b in (("train", "dev"), ("train", "heldout_test"), ("dev", "heldout_test"))):
        raise ValueError("environment split leakage")
    if file_hash(args.full_train, True) != freeze["derived_file_sha256"]["data/processed/nov14/train.jsonl"]:
        raise ValueError("full Train source changed")
    source_hashes = {"full_train": file_hash(args.full_train, True),
                     "generation_train": file_hash(args.generation_train),
                     "repair_train": file_hash(args.repair_train)}
    generation = read_jsonl(args.generation_train)
    repair = read_jsonl(args.repair_train)
    if len(generation) != 2000 or len(repair) != 1500:
        raise ValueError("expected Generation2000 and Repair1500")
    if len({r["input_text"] for r in generation}) != 2000 or len({r["input_text"] for r in repair}) != 1500:
        raise ValueError("Generation or Repair contains duplicate model inputs")
    if any(r["environment_id"] not in split_ids["train"] for r in generation + repair):
        raise ValueError("Generation or Repair uses an environment outside frozen Train")
    generation_plans = {plan_key(r["grid"], r["reference_actions"]) for r in generation}
    repair_plans = {plan_key(r["grid"], r["candidate_plan"]) for r in repair}
    forbidden = generation_plans | repair_plans
    forbidden_base_ids = {r["base_sample_id"] for r in generation + repair}
    source_hashes["pilot"] = {}
    pilot = {}
    for split in ("train", "dev"):
        pilot[split] = []
        for name in (f"{split}.jsonl", f"single_error_{split}.jsonl"):
            path = args.pilot / name
            digest = file_hash(path, True)
            if digest != freeze["derived_file_sha256"][f"data/samples/nov14_pilot/{name}"]:
                raise ValueError(f"pilot source changed: {name}")
            source_hashes["pilot"][name] = digest
            pilot[split].append(read_jsonl(path))
    for row in pilot["train"][1]:
        if execute_plan(row["grid"], row["corrupted_plan"]) != row["executor_label"]:
            raise ValueError("executor does not reproduce frozen pilot label")
    eligible_base = [r for r in read_jsonl(args.full_train) if r["base_sample_id"] not in forbidden_base_ids]
    if len(eligible_base) < 500:
        raise ValueError("not enough unused Train base samples")
    rng = random.Random(42)
    rng.shuffle(eligible_base)
    eligible_base = eligible_base[:2000]
    train_pool = candidates(eligible_base, make_errors(eligible_base, 42), "train")
    train_pool = [r for r in train_pool if plan_key(r["grid"], r["candidate_plan"]) not in forbidden]
    if any(r["environment_id"] not in split_ids["train"] for r in train_pool):
        raise ValueError("Verification Train outside frozen Train")
    train_quotas = {"shortest": 125, "nonoptimal": 125,
                    **dict(zip(CORRUPTIONS, (63, 63, 62, 62)))}
    train = select_distinct_bases(train_pool, train_quotas, 42)
    dev_pool = candidates(*pilot["dev"], "dev")
    if any(r["environment_id"] not in split_ids["dev"] for r in dev_pool):
        raise ValueError("Verification Dev outside frozen Dev")
    dev_quotas = {"shortest": 3, "nonoptimal": 2,
                  **dict(zip(CORRUPTIONS, (2, 1, 1, 1)))}
    dev = select(dev_pool, dev_quotas, 42)
    if len(train) != 500 or len(dev) != 10:
        raise ValueError("unexpected Verification counts")
    for row in train + dev:
        if execute_plan(row["grid"], row["candidate_plan"]) != row["executor_label"]:
            raise ValueError(f"executor label mismatch: {row['verification_id']}")
    validate_rows(train, dev, split_ids["heldout_test"])
    selected_plans = [plan_key(r["grid"], r["candidate_plan"]) for r in train]
    if len(set(selected_plans)) != 500 or set(selected_plans) & forbidden:
        raise ValueError("duplicate or cross-task plan in Verification Train")
    if {r["base_sample_id"] for r in train} & forbidden_base_ids:
        raise ValueError("cross-task base sample overlap")
    if ({r["input_text"] for r in train} &
            ({r["input_text"] for r in generation} | {r["input_text"] for r in repair})):
        raise ValueError("cross-task model input duplicate")
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "verification_train.jsonl", train)
    write_jsonl(args.output / "verification_dev.jsonl", dev)
    write_json(args.output / "heldout_environment_ids.json", sorted(split_ids["heldout_test"]))
    summary = {
        "seed": 42, "freeze_id": freeze["freeze_id"], "source_hashes": source_hashes,
        "budget": {"generation_train": 2000, "repair_train": 1500, "verification_train": 500,
                   "generation_dev": 100, "repair_dev": 90, "verification_dev": 10},
        "selection": "Train: 125 shortest, 125 nonoptimal, 250 single-error from distinct base IDs unused by Generation and Repair; one controlled mutation per invalid candidate, executor relabeled; exclude full-grid+plan matches; seed 42. Dev: 5 valid and 5 invalid.",
        "cross_task_audit": {"generation_target_plan_overlap": len(set(selected_plans) & generation_plans),
                             "repair_candidate_plan_overlap": len(set(selected_plans) & repair_plans),
                             "base_sample_id_overlap": len({r["base_sample_id"] for r in train} & forbidden_base_ids),
                             "model_input_overlap": 0},
        "statistics": {split: {"count": len(rows),
                               "categories": dict(Counter(r["category"] for r in rows)),
                               "reasons": dict(Counter(r["expected_verification"]["reason"] or "valid" for r in rows)),
                               "environments": len({r["environment_id"] for r in rows})}
                       for split, rows in (("train", train), ("dev", dev))},
        "file_sha256": {name: file_hash(args.output / name) for name in
                        ("verification_train.jsonl", "verification_dev.jsonl", "heldout_environment_ids.json")},
        "cpu_preparation_seconds": time.perf_counter() - started,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
