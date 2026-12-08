# Depth Pro 2-H+ on Sintel

## Same-layer sampling follow-up

We reran four variants on 23 Sintel Clean sequences (1,064 frames), with
shared H+ inverse-depth predictions and the same RAFT-Small flow for the
three fusion variants. Same-layer sampling handles depth discontinuities
during flow warping. It renormalizes the bilinear weights of taps that
match the current frame's inverse-depth layer. When matching support is
too weak, that neighbor is excluded from fusion at the pixel.

| Method | Project jitter ×100 ↓ | Project boundary F1 ↑ | Independent jitter ×100 ↓ | Independent exact F1 ↑ |
|---|---:|---:|---:|---:|
| Original H+ | 1.5655 | 45.06 | 1.5823 | 47.13 |
| Ordinary bidirectional fusion | 1.3169 | 44.89 | 1.3236 | 46.89 |
| Bidirectional fusion with boundary gating | 1.3250 | 45.01 | 1.3314 | 47.09 |
| **Bidirectional fusion with same-layer sampling** | **1.3133** | **45.71** | **1.3219** | **47.44** |

The project scorer measured **16.1% less trajectory jitter** and **+0.65
boundary F1** relative to the original H+ rerun. Same-layer sampling also
added **0.82 F1** over ordinary fusion. The independent scorer used fixed
original-H+ alignment and shared valid pixels (98.36% coverage). With a
one-pixel tolerance, original H+ scored 70.70 and same-layer sampling 70.61.
[Full per-sequence results and checkpoint fingerprints](results/same_layer_warp_sintel23.json)
record the precise protocol. These measurements use public Sintel ground
truth, and the course hidden evaluation has yet to be measured. The
comparison to Apple is based on the local H+ rerun. Reproducing the
paper evaluation protocol remains future work.

### Reproduce the same-layer run

Use the [H+ inference entry point](code/implementation/run_depth_pro_2.py)
to prepare BF16 inverse depth with `--model depthpro2-h --window 50 --overlap 0`
from the corresponding lossless clips. Prepare the paired native-resolution
flows with [RAFT-Small](code/implementation/compute_raft_small_flows.py) at
1024 × 436. The selected fusion uses `alpha=0.45`, an 80-pixel motion scale,
depth and layer ratios of 1.15, and a minimum matching weight of 0.25.
The command below leaves the separate boundary gate disabled.

From this experiment directory, set `SINTEL_DATASET`, `ORIGINAL_PREDICTIONS`,
`RAFT_PAIRS`, `SAME_LAYER_PREDICTIONS`, `SINTEL_VIDEOS` and
`DEPTH_PRO_REPO` to the corresponding local directories. The prediction
and flow roots contain one directory per sequence. Run:

```bash
export PYTHONPATH="$PWD/code/implementation/src"
for frames in "$SINTEL_DATASET"/sintel/*/clean; do
  seq=$(basename "$(dirname "$frames")")
  python code/implementation/run_bidirectional_fusion.py \
    --frames "$frames" \
    --depths "$ORIGINAL_PREDICTIONS/$seq/inverse_depths_metric.npz" \
    --flow-pairs "$RAFT_PAIRS/$seq/flows.npz" \
    --output "$SAME_LAYER_PREDICTIONS/$seq/depths.npy" \
    --max-frames 50 --alpha 0.45 --motion-scale-pixels 80 --same-layer-warp
done

python code/score_sintel.py --dataset "$SINTEL_DATASET" --videos "$SINTEL_VIDEOS" \
  --predictions "$SAME_LAYER_PREDICTIONS" --filename depths.npy \
  --domain inverse --boundary-repo "$DEPTH_PRO_REPO" --output same_layer_project.json

python -m unittest discover -s code/implementation -p test_same_layer_warp.py
```

Run the fusion command without `--same-layer-warp` to reproduce ordinary
fusion, or use `--boundary-protection` by itself for the boundary-gated
baseline. To reproduce the four-way shared-support check, pass every
variant to [the independent evaluator](code/independent_sintel.py) for
each sequence. For example:

```bash
seq=ambush_5
python code/independent_sintel.py --dataset "$SINTEL_DATASET" --sequence "$seq" \
  --reference original --pixel-stride 1 \
  --prediction original "$ORIGINAL_PREDICTIONS/$seq/inverse_depths_metric.npz" \
  --prediction fused "$FUSED_PREDICTIONS/$seq/depths.npy" \
  --prediction boundary_gate "$GATED_PREDICTIONS/$seq/depths.npy" \
  --prediction same_layer_warp "$SAME_LAYER_PREDICTIONS/$seq/depths.npy" \
  --output "same_layer_independent_$seq.json"
```

## Original bidirectional-fusion experiment

We compared the original Apple Depth Pro 2-H+ predictions against bidirectional optical-flow fusion applied to those same predictions. The evaluation covers all 23 Sintel Clean training sequences (1,064 frames). Both variants use the same project implementation of ground-truth trajectory scoring, with one affine inverse-depth alignment per sequence and method.

| Method | Trajectory jitter ×100 ↓ | Boundary F1 ×100 ↑ |
|---|---:|---:|
| Original Depth Pro 2-H+ | 1.5655 | 45.18 |
| H+ with bidirectional optical-flow fusion | 1.3168 | 44.85 |

Trajectory jitter fell by **15.9%** in this controlled comparison. The equivalent author evaluation has not been verified.

## Evidence

- [Original H+ scores](results/hplus.json) and [fused scores](results/fused.json) contain the per-sequence track jitter, Boundary F1, and fit parameters.
- [Per-sequence CSV](results/sintel_per_sequence.csv) lists the paired jitter and AbsRel results. [Inference runtime metadata](results/hplus_runtime.json) records the 23 source video checksums, model revision, frame counts and CUDA timings.
- [Trajectory scoring](code/evaluate_sintel_jitter.py), [boundary scoring](code/evaluate_sintel_boundary.py), and the [evaluation entry point](code/score_sintel.py) contain the scoring implementation.
- [Original CUDA run command](code/run_hplus_fullclip.sh) uses the H+ `depthpro2-h` BF16 checkpoint, a 50-frame window with zero overlap, and fusion with `alpha=0.45` and an 80-pixel motion scale. The experiment-specific inference, RAFT and fusion sources are in [code/implementation](code/implementation/). The shell scripts retain the original server paths for provenance.

## Score existing predictions

Install NumPy and OpenCV in the scoring environment and provide Sintel RGB, depth, forward optical flow, invalid and occlusion masks, the corresponding lossless MKV clips, and the original Apple Depth Pro checkout for its boundary F1 implementation. For each method, the predictions root contains a subdirectory per sequence. Run the following commands from this directory after setting the referenced paths.

```bash
python code/score_sintel.py --dataset "$SINTEL_DATASET" --videos "$SINTEL_VIDEOS" \
  --predictions "$ORIGINAL_PREDICTIONS" --filename inverse_depths_metric.npz \
  --domain inverse --boundary-repo "$DEPTH_PRO_REPO" --output original.json

python code/score_sintel.py --dataset "$SINTEL_DATASET" --videos "$SINTEL_VIDEOS" \
  --predictions "$FUSED_PREDICTIONS" --filename depths.npy \
  --domain inverse --boundary-repo "$DEPTH_PRO_REPO" --output fused.json
```

The model weights, original datasets, prediction arrays and full console logs are external to this evidence directory. The [original GitHub Release](https://github.com/qingyangli310/AIAA3201_project/releases/tag/project3-sintel-supplement-2026-12-06) also includes the course videos.
