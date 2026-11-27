#!/usr/bin/env python3
"""Collect optical-flow fusion sweep summaries into one table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in sorted(args.root.resolve().glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        config = summary["configuration"]
        adaptive = summary["methods"]["adaptive_fusion"]
        rows.append(
            {
                "run": path.parent.name,
                "flow_backend": summary.get("flow_backend", "farneback"),
                "recursive_history": summary.get("recursive_history", False),
                "alpha": config["alpha"],
                "fb_threshold": config["fb_threshold"],
                "photo_threshold": config["photo_threshold"],
                "depth_threshold": config["depth_threshold"],
                "mean_reliable_fraction": summary["mean_reliable_fraction"],
                "mean_history_weight": summary["mean_history_weight"],
                "adaptive_change_valid": adaptive["mean_aligned_change_valid"],
                "adaptive_change_reliable": adaptive["mean_aligned_change_reliable"],
            }
        )
    if not rows:
        raise FileNotFoundError(f"No */summary.json files under {args.root}")
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    with args.output.resolve().open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.output.resolve().with_suffix(".json")
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
