#!/usr/bin/env python3
"""Bridge official VDA benchmark files and the project's clip-based fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--json-file", required=True, type=Path)
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--sequence", required=True)
    prepare.add_argument("--prediction-root", required=True, type=Path)
    prepare.add_argument("--output-dir", required=True, type=Path)

    export = subparsers.add_parser("export")
    export.add_argument("--json-file", required=True, type=Path)
    export.add_argument("--dataset", required=True)
    export.add_argument("--sequence", required=True)
    export.add_argument("--clip", required=True, type=Path)
    export.add_argument("--output-root", required=True, type=Path)
    return parser


def sequence_records(json_file: Path, dataset: str, sequence: str) -> list[dict]:
    document = json.loads(json_file.resolve().read_text(encoding="utf-8"))
    if dataset not in document:
        raise ValueError(f"dataset {dataset!r} not found in {json_file}")
    for entry in document[dataset]:
        if sequence in entry:
            records = entry[sequence]
            if not records:
                raise ValueError(f"sequence {sequence!r} contains no frames")
            return records
    raise ValueError(f"sequence {sequence!r} not found in dataset {dataset!r}")


def prediction_path(root: Path, dataset: str, image_relative: str) -> Path:
    relative = Path(image_relative).with_suffix(".npy")
    return root.resolve() / dataset / relative


def load_clip(path: Path) -> np.ndarray:
    resolved = path.resolve()
    if resolved.suffix == ".npy":
        return np.asarray(np.load(resolved), dtype=np.float32)
    if resolved.suffix == ".npz":
        with np.load(resolved) as archive:
            if "depths" in archive:
                return np.asarray(archive["depths"], dtype=np.float32)
            if len(archive.files) == 1:
                return np.asarray(archive[archive.files[0]], dtype=np.float32)
            raise ValueError(f"NPZ has ambiguous keys: {archive.files}")
    raise ValueError(f"expected NPY or NPZ clip, got {resolved}")


def prepare(args: argparse.Namespace) -> None:
    records = sequence_records(args.json_file, args.dataset, args.sequence)
    dataset_root = args.json_file.resolve().parent
    output = args.output_dir.resolve()
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    ground_truth = []
    mapping = []

    for index, record in enumerate(records):
        image_source = dataset_root / record["image"]
        depth_source = dataset_root / record["gt_depth"]
        prediction_source = prediction_path(
            args.prediction_root, args.dataset, record["image"]
        )
        if not image_source.is_file() or not depth_source.is_file():
            raise FileNotFoundError(f"missing benchmark frame or depth at index {index}")
        if not prediction_source.is_file():
            raise FileNotFoundError(prediction_source)
        image = cv2.imread(str(image_source), cv2.IMREAD_COLOR)
        depth_raw = cv2.imread(str(depth_source), cv2.IMREAD_UNCHANGED)
        if image is None or depth_raw is None:
            raise RuntimeError(f"failed to read benchmark data at index {index}")
        frame_destination = frames_dir / f"{index:06d}.png"
        if not cv2.imwrite(str(frame_destination), image):
            raise RuntimeError(f"failed to write {frame_destination}")
        prediction = np.asarray(np.load(prediction_source), dtype=np.float32)
        if prediction.ndim != 2:
            raise ValueError(f"prediction must be 2-D, got {prediction.shape}")
        predictions.append(prediction)
        ground_truth.append(depth_raw.astype(np.float32) / float(record["factor"]))
        mapping.append(
            {
                "index": index,
                "image": record["image"],
                "ground_truth": record["gt_depth"],
                "factor": float(record["factor"]),
                "prediction": str(prediction_source),
            }
        )

    prediction_clip = np.stack(predictions)
    ground_truth_clip = np.stack(ground_truth)
    np.save(output / "original_vda.npy", prediction_clip)
    np.save(output / "ground_truth_m.npy", ground_truth_clip)
    manifest = {
        "dataset": args.dataset,
        "sequence": args.sequence,
        "frames": len(records),
        "prediction_domain": "inverse_depth",
        "prediction_shape": list(prediction_clip.shape),
        "ground_truth_shape": list(ground_truth_clip.shape),
        "records": mapping,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "records"}, indent=2))


def export(args: argparse.Namespace) -> None:
    records = sequence_records(args.json_file, args.dataset, args.sequence)
    clip = load_clip(args.clip)
    if clip.ndim != 3 or clip.shape[0] != len(records):
        raise ValueError(
            f"clip shape {clip.shape} is incompatible with {len(records)} benchmark frames"
        )
    written = 0
    for index, record in enumerate(records):
        destination = prediction_path(
            args.output_root, args.dataset, record["image"]
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, clip[index].astype(np.float32))
        written += 1
    print(json.dumps({"output_root": str(args.output_root.resolve()), "frames": written}, indent=2))


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
