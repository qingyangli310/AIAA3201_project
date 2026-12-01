# Depth Pro 2-S external baseline

## Purpose and claim boundary

Depth Pro 2-S is an external 2026 baseline, not the method being improved in
Part 3. The Part 3 controlled comparison remains original VDA-S versus the
training-free temporal-fusion module. Depth Pro 2-S answers a separate question:
how the lightweight project method compares with a newer jointly processed,
metric video-depth model.

The implementation is the official
`apple-aiml-research/ml-depth-pro-2` repository. The frozen protocol uses model
`depthpro2-s`, buffered video mode, a 16-frame window, 4-frame overlap, BF16,
and the same decoded frames used by VDA. Model loading and output encoding are
excluded from inference time; peak allocated CUDA memory is recorded during
video inference.

## Experiments

1. Run the complete 70-frame rollercoaster clip at 960 x 540 and 24 fps.
2. Save metric depth, metric inverse depth, a fixed-range preview, focal length,
   throughput, and peak CUDA memory.
3. Compare original VDA, selected Farneback fusion, and Depth Pro 2-S with one
   fixed flow field. Since their depth semantics differ, each complete clip is
   converted to proximity and normalized once by global 1st--99th percentiles;
   no per-frame scale fitting is allowed. This is a temporal diagnostic only.
4. Run Depth Pro 2-S on the 110-frame Bonn synchronous pilot and evaluate its
   metric output without scale alignment. Also report a scale-aligned result as
   a diagnostic so focal-length/scale error can be separated from relative
   geometry. Bonn is a development pilot and does not support a SOTA claim.

Run both clips and the fixed-protocol comparisons with:

```bash
CUDA_DEVICE=2 bash scripts/run_depth_pro_2_experiments.sh
```

The run used official commit `aa389cbb0b74341664ed663a0966c859905cd6c0`
and the published `depthpro2-s` plus FOV checkpoints on an NVIDIA RTX A6000.

## Runtime

| Clip | Shape | Frames | Throughput | Peak allocated CUDA memory |
| --- | --- | ---: | ---: | ---: |
| Rollercoaster | 540 x 960 | 70 | 12.21 FPS | 1148.5 MB |
| Bonn synchronous | 480 x 640 | 110 | 20.00 FPS | 776.7 MB |

Times exclude model loading and output encoding. The two FPS values must not be
compared without noting the different image sizes. The model returned one focal
length for each complete video: 666.28 px for rollercoaster and 645.17 px for
Bonn.

## Rollercoaster temporal diagnostic

Each complete prediction was converted to proximity and normalized once by its
own global 1st--99th percentiles. The reliability mask and RAFT flow are fixed
from original VDA; no per-frame scale fitting is used.

| Method | Change, all valid down | Change, reference-reliable down |
| --- | ---: | ---: |
| Original VDA | 0.015540 | 0.003963 |
| Existing adaptive fusion | 0.014983 | 0.003422 |
| Two-sided Part 3 fusion | **0.014636** | **0.003127** |
| Depth Pro 2-S | 0.018673 | 0.009261 |

Depth Pro 2-S is visibly sharp at frames 30, 55--56, and 65--66, but it is less
stable under this particular cross-model diagnostic. This does not establish a
general ranking: the methods have different depth semantics, and the clip has
no depth ground truth. It does show that the newer model is not automatically
better on every target of this project.

## Bonn metric-depth pilot

| Alignment | AbsRel down | RMSE down | delta1 up | Edge AbsRel down | OPW down | Temporal residual down |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None (metric output) | 0.279104 | 0.780371 | 0.426454 | 0.330856 | 0.017489 | 0.022089 |
| One global scale | 0.061946 | 0.187749 | 0.985159 | 0.094778 | 0.013418 | 0.018430 |

The fitted scale is 0.767228, so raw Depth Pro 2-S depth is systematically too
large on this clip. The model predicted a 645.17 px focal length; determining
how much focal estimation contributes to the scale error requires a separate
calibrated-intrinsics audit. After allowing one global scale, Depth Pro 2-S has
strong relative geometry but still trails the scale-and-shift-aligned VDA pilot
result (AbsRel about 0.0475) and the Part 3 two-sided temporal residual
(0.016874). These alignments are not identical, so that last comparison is
diagnostic rather than an official model leaderboard.

## Problems found

- The official loader resolves local weights relative to `./checkpoints`; the
  runner now enters the official checkout before model creation so it does not
  silently re-download weights or use an unintended file.
- Raw metric scale is inaccurate on the Bonn pilot, despite sharp boundaries.
- Depth Pro 2-S has higher temporal change on the 70-frame clip under the fixed
  RAFT/VDA reliability protocol.
- The official repository does not ship the same benchmark evaluator used by
  VDA, so public-claim comparisons need more sequences and a shared protocol.

## Interpretation rules

- Do not compare raw numeric values between VDA relative depth and Depth Pro 2
  metric depth.
- Do not call the rollercoaster temporal diagnostic an accuracy metric.
- Do not describe Depth Pro 2-S as an ablation of the VDA fusion module.
- A newer external model outperforming the project does not invalidate Part 3;
  the project contribution is a lightweight, training-free VDA plug-in.
- The official repository does not include its evaluation code, so our Bonn
  numbers use the same inspectable evaluator already used for the project pilot.
