# Part 3 benchmark protocol for research-level claims

## Claim boundary

The supplied `davis_rollercoaster.mp4` has no depth ground truth. It remains the
course qualitative demonstration and cannot support a state-of-the-art depth
accuracy claim. A research-level comparison must use public video sequences
with ground-truth depth and the same split, resolution, masks, alignment, and
metrics for every method.

The first defensible target is narrower than global SOTA:

> Improve temporal consistency over unchanged VDA-S at matched input and output
> resolution while preserving geometric accuracy, depth boundaries, and a
> small compute overhead.

## Required metrics

- Geometry: AbsRel, RMSE, and delta1, averaged equally over frames.
- Boundaries: the same metrics on the strongest 10% of ground-truth Sobel
  depth gradients.
- Temporal: official benchmark TAE/OPW/TGM when the benchmark implementation
  and required camera poses or flow are available.
- Supplemental temporal residual: compare motion-aligned predicted depth
  change with motion-aligned ground-truth depth change. This project labels the
  value `flow_temporal_residual_absrel`; it must not be renamed TAE.
- Efficiency: end-to-end milliseconds per frame and peak allocated GPU memory,
  including post-processing.

## Alignment rules

- Course NYU metric evaluation: `--alignment none`; never fit to test depth.
- Relative-depth video benchmarks: use the exact protocol of the paper or
  benchmark being compared. VDA's official evaluator treats its saved values
  as disparity/inverse depth and fits one scale and shift over the complete
  video. For equivalent supplemental checks use
  `--prediction-domain inverse_depth --alignment scale_shift_inverse`.
- Never fit a separate transform per frame because that can hide scale drift.

## Example

```bash
python scripts/evaluate_video_depth_benchmark.py \
  --prediction outputs/benchmark/vda_small_depths.npz \
  --prediction-key depths \
  --ground-truth data/benchmark/sequence_01/depth_m.npy \
  --flow-pairs data/benchmark/sequence_01/flow.npz \
  --flow-key current_to_previous \
  --prediction-domain inverse_depth \
  --alignment scale_shift_inverse \
  --min-depth 0.001 --max-depth 80 \
  --output outputs/benchmark/vda_small_sequence_01.json
```

Run the exact command for unchanged VDA, direct average, unfiltered flow,
Farneback adaptive fusion, and RAFT adaptive fusion. Do not select thresholds
on evaluation sequences. Choose them on a separate development split and
freeze them before running the test split.

The official evaluator stores one inverse-depth NPY per RGB frame, while this
project's fusion code consumes one `T x H x W` clip. Use the bridge without
renaming or reordering frames:

```bash
python scripts/benchmark_fusion_io.py prepare \
  --json-file data/benchmarks/vda_official/bonn/bonn_video.json \
  --dataset bonn --sequence rgbd_bonn_synchronous \
  --prediction-root outputs/benchmark_pilot/vda_small \
  --output-dir outputs/benchmark_pilot/bonn_synchronous_clip

python scripts/benchmark_fusion_io.py export \
  --json-file data/benchmarks/vda_official/bonn/bonn_video.json \
  --dataset bonn --sequence rgbd_bonn_synchronous \
  --clip outputs/benchmark_pilot/bonn_synchronous_fusion/adaptive_fusion.npy \
  --output-root outputs/benchmark_pilot/farneback_adaptive
```

For any reported comparison with the VDA paper, the repository's official
`external/Video-Depth-Anything/benchmark/eval/eval.py` and `eval_tae.py` are
the primary evaluators. This project evaluator is a transparent supplemental
check that adds edge-stratified accuracy and a flow-based temporal residual;
it must not silently replace the official benchmark numbers.

## Dataset gate

No ground-truth video benchmark is currently present on the CUDA host. Before
claiming any benchmark improvement, record dataset license, official split,
depth units, invalid-depth rule, camera intrinsics/poses or flow provenance,
and a checksum for the prepared manifest. Disk space is also constrained, so
start with one compact benchmark and add further datasets only after validating
the full protocol.

## Depth Pro 2-H+ on Sintel

See the [23-sequence H+ comparison](experiments/sintel_hplus/README.md) for the paired results, inference runtime metadata, and evaluation code.
