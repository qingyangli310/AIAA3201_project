"""Build frozen 400 Train / 20 Dev Verification subset without using test examples."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from common import (GRID_FIELDS, build_verification_prompt, executor_to_verification, file_hash,
                    read_jsonl, validate_rows, write_json, write_jsonl)

CORRUPTIONS = ("action_substitution", "action_deletion", "action_insertion", "premature_stopping")

def candidates(base, errors, split):
    by_id = {r["base_sample_id"]: r for r in base}
    if len(by_id) != len(base):
        raise ValueError("duplicate base id")
    result = []
    def add(raw, grid, plan, label, category, extra):
        target, expected = executor_to_verification(label, plan)
        prompt = build_verification_prompt(grid, plan)
        result.append({"task": "verification", "split": split, "base_sample_id": raw["base_sample_id"],
                       "verification_id": "verify_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                       "environment_id": grid["environment_id"], "grid": grid, "candidate_plan": plan,
                       "category": category, "executor_label": label, "expected_verification": expected,
                       "input_text": prompt, "target_text": target, **extra})
    for row in base:
        grid = {key: row[key] for key in GRID_FIELDS}
        for kind in ("shortest", "nonoptimal"):
            if not row[f"{kind}_executor_label"]["success"]:
                raise ValueError("positive candidate is unsuccessful")
            add(row, grid, row[f"{kind}_plan"], row[f"{kind}_executor_label"], kind,
                {"source_file": row["source_file"], "source_index": row["source_index"]})
    for row in errors:
        original = by_id[row["base_sample_id"]]
        if row["grid"] != {key: original[key] for key in GRID_FIELDS} or row["executor_label"]["success"]:
            raise ValueError("error row does not match base or is successful")
        add(row, row["grid"], row["corrupted_plan"], row["executor_label"], row["corruption_type"],
            {key: row[key] for key in ("source_plan_id", "corruption_type", "corruption_position", "corruption_seed")})
    return result

def select(rows, quotas, seed):
    rng = random.Random(seed)
    picked, seen = [], set()
    env_counts, reason_counts = Counter(), Counter()
    for category, count in quotas.items():
        remaining = [r for r in rows if r["category"] == category]
        rng.shuffle(remaining)
        for _ in range(count):
            available = [r for r in remaining if r["input_text"] not in seen]
            if not available:
                raise ValueError(f"not enough distinct {category} examples")
            row = min(available, key=lambda r: (reason_counts[r["expected_verification"]["reason"]], env_counts[r["environment_id"]]))
            picked.append(row)
            seen.add(row["input_text"])
            reason_counts[row["expected_verification"]["reason"]] += 1
            env_counts[row["environment_id"]] += 1
    rng.shuffle(picked)
    return picked

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/samples/nov14_pilot"))
    parser.add_argument("--metadata", type=Path, default=Path("data/frozen_metadata_20261116"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/verification_400"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing overwrite: {args.output}")
    started = time.perf_counter()
    freeze = json.loads((args.metadata / "frozen_dataset_20261116.json").read_text(encoding="utf-8"))
    if freeze["freeze_id"] != "project6-6x6-seed42-20261116":
        raise ValueError("unexpected freeze")
    source_hashes, split_ids = {}, {}
    for split in ("train", "dev", "heldout_test"):
        path = args.metadata / f"{split}.json"
        digest = file_hash(path, True)
        if digest != freeze["derived_file_sha256"][f"data/manifests/{split}.json"]:
            raise ValueError(f"manifest changed: {split}")
        split_ids[split] = set(json.loads(path.read_text(encoding="utf-8"))["environment_ids"])
    if any(split_ids[a] & split_ids[b] for a,b in (("train","dev"),("train","heldout_test"),("dev","heldout_test"))):
        raise ValueError("frozen split leakage")
    selected = {}
    for split in ("train", "dev"):
        inputs = []
        for name in (f"{split}.jsonl", f"single_error_{split}.jsonl"):
            path = args.pilot / name
            digest = file_hash(path, True)
            if digest != freeze["derived_file_sha256"][f"data/samples/nov14_pilot/{name}"]:
                raise ValueError(f"pilot changed: {name}")
            source_hashes[name] = digest
            inputs.append(read_jsonl(path))
        pool = candidates(*inputs, split)
        if any(r["environment_id"] not in split_ids[split] for r in pool):
            raise ValueError("candidate environment outside frozen split")
        quotas = {"shortest": 100, "nonoptimal": 100, **dict.fromkeys(CORRUPTIONS, 50)} if split == "train" else {
            "shortest": 5, "nonoptimal": 5, **dict(zip(CORRUPTIONS, (3,3,2,2)))}
        selected[split] = select(pool, quotas, 42)
    validate_rows(selected["train"], selected["dev"], split_ids["heldout_test"])
    args.output.mkdir(parents=True)
    for split, rows in selected.items():
        write_jsonl(args.output / f"verification_{split}.jsonl", rows)
    write_json(args.output / "heldout_environment_ids.json", sorted(split_ids["heldout_test"]))
    summary = {"seed": 42, "freeze_id": freeze["freeze_id"], "source_hashes": source_hashes,
               "budget": {"generation_train": 2000, "verification_train": 400, "repair_train_reserved": 1600,
                          "generation_dev": 20, "verification_dev": 20, "repair_dev_reserved": 160},
               "selection": "Fixed category quotas; prioritize less represented actual reasons then environments; deduplicate inputs; seed42",
               "label_contract": "valid means successful completion; goal_not_reached is invalid at step=len(plan)",
               "statistics": {split: {"count": len(rows), "categories": dict(Counter(r["category"] for r in rows)),
                   "reasons": dict(Counter(r["expected_verification"]["reason"] or "valid" for r in rows)),
                   "environments": len({r["environment_id"] for r in rows})} for split,rows in selected.items()},
               "file_sha256": {name: file_hash(args.output/name) for name in ("verification_train.jsonl", "verification_dev.jsonl", "heldout_environment_ids.json")},
               "cpu_preparation_seconds": time.perf_counter()-started}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
