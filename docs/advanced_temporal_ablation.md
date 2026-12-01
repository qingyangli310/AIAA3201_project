# Advanced temporal-fusion ablation

## Question and fixed protocol

This experiment tests four training-free extensions to the existing Part 3
Farneback fusion without changing VDA-S or its saved predictions:

1. robust Huber scale-and-shift alignment before fusion;
2. non-recursive two-sided fusion from frames `t-1` and `t+1`;
3. explicit RGB/depth/flow/cycle boundary protection with 3-pixel dilation;
4. a non-recursive temporal window using `t-2`, `t-1`, `t+1`, and `t+2`.

All methods use the same 70 frames, raw VDA array, 640 x 360 depth resolution,
cached bidirectional Farneback flows, base history weight 0.25, and the original
reliability thresholds. Boundary pixels retain half of the otherwise applicable
history weight; setting it to zero or 0.25 was too conservative after dilation.
Distance-two neighbors use a 0.5 temporal decay. No fused output is fed into a
later frame.

The generation command is:

```bash
python scripts/compute_farneback_flows.py \
  --frames data/davis_rollercoaster/frames \
  --output-dir outputs/farneback_flows --max-frames 70

python scripts/run_advanced_temporal_ablation.py \
  --frames data/davis_rollercoaster/frames \
  --depths outputs/video_depth_anything_gpu/depths.npz \
  --flow-pairs outputs/farneback_flows/flows.npz \
  --output-dir outputs/advanced_temporal_ablation \
  --max-frames 70 --alpha 0.25 --boundary-dilation 3 \
  --temporal-decay 0.5
```

## Rollercoaster clip: independent cross-flow evaluation

Every saved output was evaluated under one fixed mask and flow field derived
from the original VDA result. The test was repeated using Farneback and
RAFT-Small evaluators. The percentage is reduction of motion-aligned change in
the reliable region relative to original VDA; it is a temporal diagnostic, not
ground-truth depth error. Edge retention is the gradient magnitude retained on
the strongest 10% of original-VDA depth edges.

| Method | Farneback reduction | RAFT reduction | Edge retained |
| --- | ---: | ---: | ---: |
| Existing adaptive fusion | 18.08% | 13.93% | 99.61% |
| + robust scale/shift | 17.45% | 13.10% | 99.62% |
| Two-sided `t-1,t+1` | **26.01%** | **21.60%** | 99.26% |
| Full, radius 1 | 15.81% | 13.38% | 99.60% |
| Full, radius 2 | 18.73% | 16.18% | 99.46% |

Two-sided fusion is the strongest result under both independent evaluators.
The full radius-two version improves over the existing method under both flows,
but is weaker than the simpler two-sided version. The scale/shift fit averaged
`a=1.002197`, `b=-0.001600`; its near-identity values and lower temporal score
show that global scale drift is not an important failure mode in this clip.

The 3-pixel boundary dilation marks about 51.45% of rollercoaster pixels after
combining RGB, depth, flow, and cycle boundaries. Halving rather than removing
history weight prevents the full method from becoming almost identical to raw
VDA. This sensitivity is a limitation of hand-designed boundary thresholds.

The fixed-range contact sheet for frames 30, 55, 56, 65, and 66 was inspected
at the thin steel structure, rapid viewpoint change, and newly revealed image
regions. No obvious new double edge or trailing artifact appears in the
two-sided or radius-two outputs. Differences are subtle, so the report should
show the synchronized video and must not claim a large visual improvement from
the still images alone.

## Bonn RGB-D pilot with ground truth

The same methods were run on all 110 prepared frames of
`rgbd_bonn_synchronous`. Evaluation uses one sequence-level scale-and-shift fit
in inverse depth, metric ground truth, ground-truth depth-edge masks, and an
independent RAFT-Small temporal evaluator.

| Method | AbsRel down | delta1 up | Edge AbsRel down | RAFT OPW down | Temporal residual down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing adaptive | 0.047558 | 0.982651 | 0.094244 | 0.010542 | 0.017007 |
| + robust scale/shift | 0.047555 | 0.982652 | 0.094231 | 0.010587 | 0.017040 |
| Two-sided `t-1,t+1` | 0.047507 | 0.982678 | 0.094139 | **0.010358** | **0.016874** |
| Full, radius 1 | 0.047529 | 0.982658 | 0.094197 | 0.010486 | 0.016969 |
| Full, radius 2 | **0.047504** | **0.982683** | **0.094147** | 0.010403 | 0.016910 |

The Bonn pilot confirms that the two-sided gain is not only stronger smoothing:
it also slightly improves aligned metric accuracy and depth-edge accuracy. The
absolute changes remain small. Relative to the existing method, two-sided
fusion reduces OPW by about 1.74% and temporal residual by about 0.79%; radius
two reduces temporal residual by about 0.58% and AbsRel by about 0.11%.
Scale/shift is again nearly neutral (`a=0.999525`, `b=-0.000739`) and slightly
worsens both temporal measures.

## Decision

Use non-recursive two-sided `t-1,t+1` fusion as the advanced Part 3 result. It
is simpler and consistently strongest for temporal stability. Keep radius-two
as a documented ablation rather than the default. Do not include robust
scale/shift in the final method for these data; its fitted parameters are almost
identity and it does not improve the target metrics. Boundary protection is
implemented and tested, but its current hand-designed mask is too broad to beat
the simpler two-sided variant.

These two sequences support a course-project claim of a low-cost,
training-free, plug-in improvement over the unchanged VDA output. They do not
support a state-of-the-art claim or a claim of generalization across public
video-depth benchmarks.

