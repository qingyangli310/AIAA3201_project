# Member B Part 3: Farneback temporal fusion

> Update: robust scale/shift, two-sided fusion, boundary protection, and the
> `t±1,t±2` window have now also been implemented and evaluated on this clip
> and a 110-frame Bonn RGB-D pilot. The selected extension is non-recursive
> two-sided fusion. See
> [`advanced_temporal_ablation.md`](advanced_temporal_ablation.md).

## Experiment record

- Git commit before the working-tree implementation: `2257cecd1b5c9f334aabd1a0de5f8bfe8e6dcf25`.
- Input: all 70 decoded frames, 960 x 540, 24 fps.
- Raw depth: Video Depth Anything-Small, relative depth, `70 x 360 x 640`
  `float32`, generated in FP16 on an NVIDIA RTX A6000.
- Post-processing: OpenCV 4.11.0 bidirectional Farneback flow at depth
  resolution.
- Fusion settings: history weight 0.25, forward-backward threshold 1.5 px,
  photometric threshold 0.08, normalized depth threshold 0.08.
- Output directory: `outputs/optical_flow_fusion_farneback`.

Exact command:

```bash
python scripts/run_optical_flow_fusion.py \
  --frames data/davis_rollercoaster/frames \
  --depths outputs/video_depth_anything_gpu/depths.npz \
  --output-dir outputs/optical_flow_fusion_farneback \
  --max-frames 70 --fps 24 \
  --alpha 0.25 --fb-threshold 1.5 \
  --photo-threshold 0.08 --depth-threshold 0.08
```

## Four-way comparison

1. Original VDA.
2. Direct adjacent-frame average without motion alignment.
3. Flow-warped average without reliability filtering.
4. Adaptive fusion using forward-backward consistency, photometric residual,
   and relative-depth residual.

The reliability mask accepted 89.18% of pixels on average. The mean effective
history weight was 0.2150 over the complete image and 0.2410 inside accepted
regions.

| Method | Aligned change, all valid flow | Aligned change, reliable region |
| --- | ---: | ---: |
| Original VDA | 0.010477 | 0.004428 |
| Direct average | 0.011517 | 0.006634 |
| Flow, no filtering | 0.008304 | 0.003926 |
| Adaptive fusion | 0.009765 | 0.003627 |

Relative to original VDA, adaptive fusion reduced the diagnostic by about
6.8% over all valid flow pixels and 18.1% in accepted regions. Direct averaging
increased the diagnostic and visibly creates double edges in the difficult
frame contact sheet. Unfiltered flow gives the lowest all-valid value, but this
metric alone cannot establish that occlusion boundaries are correct; the
adaptive result intentionally falls back toward the current VDA prediction in
rejected regions.

## Difficult transitions

For transitions ending at frames 30, 55, 56, 65, and 66, adaptive fusion
reduced the all-valid diagnostic relative to original VDA. The accepted-region
fractions were respectively 93.56%, 87.89%, 87.32%, 85.15%, and 85.41%, which
is consistent with the larger motion and occlusion near the end of the clip.
These cases still require video inspection at thin structures and newly exposed
regions; a lower diagnostic is not ground-truth accuracy.

Frame numbers in code and filenames are zero-based: for example, "frame 30"
means `000030.png`, and the transition ending at frame 55 is `000054 ->
000055`. Report figures must use the same convention or explicitly convert to
one-based numbering.

## Runtime and outputs

- Bidirectional Farneback flow: 8.78 seconds for 69 transitions.
- Fusion plus diagnostics: 2.73 seconds.
- Total post-processing: 11.50 seconds, or 166.7 ms per transition.
- The timing excludes the already completed VDA inference.

Generated files:

- `direct_average.npy`, `flow_unfiltered.npy`, `adaptive_fusion.npy`;
- `per_transition_metrics.csv` and `summary.json`;
- `ablation_comparison.mp4`;
- `diagnostic_frames_030_055_056_065_066.jpg`.

The depth arrays remain relative and must not be described as meters. All four
depth panels use the original VDA 1st-to-99th percentile clip range
`[0.0, 5.289299]`.

## Parameter sensitivity

The complete grid used history weights `0.15`, `0.20`, `0.25`, `0.30`, and
`0.35`, combined with three reliability settings:

| Setting | FB threshold | Photometric threshold | Depth threshold |
| --- | ---: | ---: | ---: |
| Strict | 1.0 px | 0.05 | 0.05 |
| Current | 1.5 px | 0.08 | 0.08 |
| Loose | 2.0 px | 0.12 | 0.12 |

Farneback accepted 84.24%, 89.18%, and 92.04% of pixels for the strict,
current, and loose settings. RAFT-Small accepted 76.07%, 85.08%, and 89.73%.
Increasing the history weight monotonically reduced the flow-aligned diagnostic
for every threshold setting. This is expected and is not, by itself, evidence
that `0.35` is visually best: larger weights also increase the risk of carrying
an incorrect historical value. The selected main result remains `alpha=0.25`
with the current thresholds, which lies inside the pre-declared 0.2--0.3 range.

Full tables and per-run media are stored in:

- `outputs/fusion_sweep/summary.csv` and `summary.json`;
- `outputs/raft_fusion_sweep/summary.csv` and `summary.json`.

## Recursive-history ablation

| Flow | History | All-valid reduction | Reliable-region reduction |
| --- | --- | ---: | ---: |
| Farneback | Raw previous VDA | 6.80% | 18.08% |
| Farneback | Previous fused result | 6.90% | 18.64% |
| RAFT-Small | Raw previous VDA | 3.97% | 17.98% |
| RAFT-Small | Previous fused result | 4.03% | 18.45% |

Recursive history gives only a small numerical gain on this short clip while
introducing a possible accumulation path. The non-recursive version is therefore
the default report method; the recursive videos remain as a documented ablation.

Absolute diagnostic values must not be compared directly between Farneback and
RAFT because each backend defines a different alignment and accepted mask. Each
percentage above compares a fused result with original VDA under the same flow.

## RAFT-Small runtime

Torchvision RAFT-Small (`Raft_Small_Weights.C_T_V2`) processed all 69
bidirectional pairs in 4.22 seconds on an otherwise idle NVIDIA RTX A6000:

- 61.1 ms per bidirectional transition;
- 430.2 MB peak allocated GPU memory;
- 26.2 ms per transition for non-recursive fusion and metrics after flow;
- approximately 87.3 ms per transition for RAFT flow plus post-processing.

Farneback required approximately 127.2 ms per transition for bidirectional flow
on CPU and 166.7 ms including fusion and diagnostics. RAFT is faster on this
hardware, but Farneback remains the lightweight no-training/no-learned-flow
mainline and avoids an additional checkpoint and CUDA dependency.

These are single-machine measurements with Farneback on CPU and RAFT on GPU.
They describe the tested A6000 server configuration and should not be presented
as a hardware-independent algorithm ranking.

## Reliability and application media

The difficult-frame reliability contact sheets contain RGB, flow magnitude,
forward-backward error, photometric residual, depth residual, applied history
weight, original VDA, adaptive result, and absolute output change. They are:

- `outputs/optical_flow_fusion_farneback/reliability_diagnostics.jpg`;
- `outputs/optical_flow_fusion_raft_small/reliability_diagnostics.jpg`.

Four 70-frame depth-aware blur videos were generated for Farneback/RAFT and
raw/recursive history. A six-panel final comparison video is stored at
`outputs/final_flow_backend_comparison.mp4`. The application uses a fixed
original-VDA clip range, a normalized focus threshold of 0.45, transition width
0.12, and a 31-pixel Gaussian blur kernel.

The background-blur output is an illustrative depth-driven application, not a
foreground segmentation result. It inherits local VDA depth mistakes, and the
visual difference between original and adaptive depth is intentionally subtle.
Under the shared Farneback alignment and reliability mask, the focus-mask
temporal diagnostic decreased by 13.34%.

## Independent cross-flow evaluation

The initial per-run summaries used each method's own optical flow for alignment.
That is useful for debugging one backend, but it is not a fair absolute
Farneback-versus-RAFT comparison. A second evaluation therefore fixes one flow
field and one reliability mask derived only from original VDA, then evaluates
every saved output under that identical protocol.

| Method | Reliable reduction, Farneback evaluator | Reliable reduction, RAFT evaluator | Original-edge gradient retained |
| --- | ---: | ---: | ---: |
| Direct average | -49.82% | -66.61% | 76.52% |
| Farneback, no filtering | 11.34% | 9.38% | 97.43% |
| Farneback adaptive | **18.08%** | 13.93% | 99.61% |
| Farneback adaptive, recursive | 18.28% | 14.15% | 99.55% |
| RAFT, no filtering | -5.61% | -5.84% | 95.97% |
| RAFT adaptive | 11.96% | **17.98%** | 99.71% |
| RAFT adaptive, recursive | 12.14% | 18.18% | 99.67% |

Both adaptive methods improve under the other flow backend's evaluator, so the
result is not solely an artifact of self-evaluation. Direct averaging reduces
spatial edge strength substantially and makes temporal consistency worse. The
adaptive variants retain over 99.5% of the original gradient magnitude on the
top 10% original-depth edges.

These checks are stored in `outputs/shared_evaluation_farneback.json` and
`outputs/shared_evaluation_raft.json`. They remain diagnostics rather than
ground-truth depth accuracy.

The Farneback history weight is confidence-gated rather than uniformly smooth:
10.8% of pixels receive zero history weight under the selected thresholds. Of
the accepted pixels, the median weight is 0.2493 and the 5th percentile is
0.1951. The main effect is therefore rejection/down-weighting near inconsistent
motion, occlusion, photometric change, and depth boundaries, not a continuously
varying weight across every stable surface.
