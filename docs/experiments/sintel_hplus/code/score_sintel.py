#!/usr/bin/env python3
"""Score Sintel prediction clips with the project's GT-flow evaluator."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def validate_frames(root, sequence, video, read_sintel_array):
    training = root / "training"
    rgb = sorted((root / "sintel" / sequence / "clean").glob("*.png"))[:50]
    depths = sorted((training / "depth" / sequence).glob("*.dpt"))[:50]
    expected = [f"frame_{index:04d}" for index in range(1, len(rgb) + 1)]
    if len(rgb) < 2 or [p.stem for p in rgb] != expected or [p.stem for p in depths] != expected:
        raise ValueError(f"RGB/depth frame IDs differ or are incomplete for {sequence}")
    capture = cv2.VideoCapture(str(video))
    try:
        for image in rgb:
            loaded, frame = capture.read()
            if not loaded or not np.array_equal(cv2.imread(str(image)), frame):
                raise ValueError(f"Video frame does not match the original clean PNG: {image}")
        if capture.read()[0]:
            raise ValueError(f"Video contains extra frames: {video}")
    finally:
        capture.release()
    shape = read_sintel_array(depths[0], 1).shape
    for stem in expected[:-1]:
        flow = read_sintel_array(training / "flow" / sequence / f"{stem}.flo", 2)
        if flow.shape != (*shape, 2):
            raise ValueError(f"GT flow has incorrect dimensions: {sequence}/{stem}")
        for kind in ("occlusions", "invalid"):
            path = training / kind / sequence / f"{stem}.png"
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != shape:
                raise ValueError(f"Missing or incorrectly sized mask: {path}")
    return depths


def evaluate_clip(args, sequence):
    import sys
    from evaluate_sintel_jitter import evaluate_sequence, read_sintel_array
    from evaluate_sintel_boundary import aligned_depth, load_clip

    sys.path.insert(0, str(args.boundary_repo / "src/depth_pro/eval"))
    from boundary_metrics import SI_boundary_F1

    cv2.setNumThreads(2)
    gt = args.dataset / "training"
    video = args.videos / f"{sequence}.mkv"
    depth_files = validate_frames(args.dataset, sequence, video, read_sintel_array)
    prediction_file = args.predictions / sequence / args.filename
    clip = load_clip(prediction_file, "depths")
    if clip.ndim != 3 or len(clip) != len(depth_files) or not np.isfinite(clip).all():
        raise ValueError(f"Incorrect prediction dimensions, frame count or values: {prediction_file}")
    runtime = prediction_file.parent / "runtime.json"
    if runtime.exists():
        expected_sha = json.loads(runtime.read_text()).get("source_video_sha256")
        digest = hashlib.sha256()
        with video.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if expected_sha and digest.hexdigest() != expected_sha:
            raise ValueError(f"Inference input hash differs for {sequence}")
    with np.errstate(divide="ignore", invalid="ignore"):
        score = evaluate_sequence(
            sequence, args.predictions, gt / "depth", gt / "flow", gt / "occlusions",
            len(clip), args.domain == "inverse", clip, gt / "invalid", True,
        )
        edges = []
        for frame, depth_file in zip(clip, depth_files):
            truth = read_sintel_array(depth_file, 1)
            depth = aligned_depth(frame, truth, args.domain == "inverse")
            edges.append(SI_boundary_F1(depth, truth))
    score["boundary_f1_x100"] = 100 * float(np.mean(edges))
    print(sequence, round(score["track_jitter_x100"], 6), flush=True)
    return score


def main():
    from itertools import repeat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--filename", default="depths.npz")
    parser.add_argument("--domain", choices=("depth", "inverse"), required=True)
    parser.add_argument("--boundary-repo", type=Path, required=True)
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sequences = args.sequence or sorted(p.name for p in (args.dataset / "training/depth").iterdir() if p.is_dir())
    if not sequences or args.jobs < 1:
        parser.error("Specify at least one available sequence and a positive job count")
    if len(sequences) == 1 or args.jobs == 1:
        results = [evaluate_clip(args, sequence) for sequence in sequences]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(sequences))) as workers:
            results = list(workers.map(evaluate_clip, repeat(args), sequences))

    def weighted(field, weight):
        return sum(row[field] * row[weight] for row in results) / sum(row[weight] for row in results)

    summary = dict(
        primary="Mean of per-track mean jitter, pooled over tracks seeded in frame 1",
        frame_ids="Sintel clean, contiguous frames 1 through min(50, sequence length)",
        frames=sum(row["frames"] for row in results),
        pooled_track_jitter_x100=weighted("track_jitter_x100", "track_count"),
        pooled_pairwise_diagnostic_x100=weighted("jitter_x100", "valid_track_steps"),
        mean_sequence_aligned_absrel=float(np.mean([row["absrel"] for row in results])),
        boundary_f1_x100=weighted("boundary_f1_x100", "frames"),
        sequences=results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
