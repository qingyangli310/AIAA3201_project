# Bonn ground-truth benchmark pilot

## Scope and claim boundary

This is an end-to-end development pilot on one 110-frame sequence,
`rgbd_bonn_synchronous`. It validates the official VDA inference/evaluation
path and the project fusion bridge. It is not the complete Bonn benchmark, was
not compared with every published method, and cannot support a SOTA claim.

The official archive was downloaded from the Bonn RGB-D Dynamic Dataset page:

- archive: `rgbd_bonn_synchronous.zip`;
- published size: 182.8 MB;
- SHA-256: `80fc209a7b2905cf3a6dbdafd563b6d3ffb59e23baed8c988c526a629ce53534`;
- prepared frames: official VDA protocol indices 30 through 139, 110 frames;
- RGB/depth resolution: 640 x 480;
- depth factor: 5000, producing meters.

The upstream VDA Bonn extractor at commit
`4f5ae23172ba60fd7bc11ef671cca678842c7072` calls `get_sorted_files(root=...)`
although the helper accepts `root_path`. Data preparation used a runtime
compatibility wrapper without modifying the upstream checkout.

## Baseline and methods

VDA-S official benchmark inference used input size 518 and the repository's
FP32 benchmark path on an NVIDIA RTX A6000. All fusion variants operate on the
same saved inverse-depth predictions, frame order, and resolution.

Official VDA benchmark evaluation fits one scale and shift to inverse depth
over the complete sequence before computing the metrics.

| Method | AbsRel down | RMSE down | delta1 up |
| --- | ---: | ---: | ---: |
| Original VDA-S | 0.047586 | 0.191825 | 0.982606 |
| Direct adjacent average | **0.040778** | **0.151121** | 0.981224 |
| Flow warp, no filtering | 0.045730 | 0.182723 | 0.982375 |
| Adaptive Farneback fusion | 0.047558 | 0.191596 | **0.982650** |

The adaptive result preserves baseline geometry and gives a very small gain,
but it does not materially improve AbsRel on this sequence. Direct averaging
improves AbsRel and RMSE but lowers delta1, so the effect is not uniformly
better across metrics.

## Supplemental checks

The project evaluator uses the same sequence-level inverse-depth alignment.
Depth-edge accuracy is measured on the strongest 10% of ground-truth Sobel
depth gradients. Temporal values use an independently computed RAFT-Small
flow field; `flow temporal residual` compares predicted motion-aligned depth
change with ground-truth change and is not official pose-based TAE.

| Method | Edge AbsRel down | Edge delta1 up | RAFT OPW down | Flow temporal residual down |
| --- | ---: | ---: | ---: | ---: |
| Original VDA-S | 0.094324 | 0.940311 | 0.010834 | 0.017228 |
| Direct adjacent average | **0.081880** | 0.932683 | **0.009000** | **0.014063** |
| Flow warp, no filtering | 0.092101 | 0.939115 | 0.010245 | 0.016328 |
| Adaptive Farneback fusion | 0.094244 | **0.940573** | 0.010542 | 0.017007 |

Adaptive fusion reduces the independent RAFT-aligned temporal residual by
about 1.28% and OPW by about 2.70% while slightly improving edge delta1. This
is much smaller than the diagnostic gain on the qualitative rollercoaster
clip. The selected reliability rule accepts 94.13% of pixels on this Bonn
sequence, suggesting that the hand-designed confidence gate is conservative
and close to the unchanged VDA output in this mostly smooth pilot.

Direct averaging performs best on several pilot metrics but decreases edge
delta1 by about 0.76 percentage points. A full benchmark must determine
whether its gains persist on fast motion and occlusion sequences or reflect
the smooth motion and global sequence alignment in this one clip.

## Efficiency record

- Farneback bidirectional flow: 25.66 seconds for 109 transitions.
- Fusion and diagnostics: 5.97 seconds.
- Total post-processing: 31.63 seconds, or 290.2 ms per transition.
- Independent RAFT-Small evaluator flow: 22.55 seconds, 206.9 ms per
  bidirectional transition, 681.6 MB peak allocated GPU memory.

The RAFT evaluator time is not part of inference and must not be added to the
method runtime. The official VDA benchmark script was used for the accuracy
table; the project evaluator produced the supplemental table.

## Decision

The pilot rejects a SOTA claim for the current hand-designed fusion. The next
research step is to treat this sequence as development evidence, freeze any
new design before test evaluation, and run multiple official Bonn/ScanNet or
Sintel sequences. A learned confidence/residual refiner is justified only if
it improves ground-truth temporal residual while maintaining AbsRel, delta1,
and edge metrics on held-out sequences.

## Advanced non-recursive extensions

The follow-up experiment also evaluated robust scale/shift, two-sided
`t-1,t+1` fusion, explicit 3-pixel boundary protection, and a `t±1,t±2`
window on the same 110 frames. Two-sided fusion reduced the independent RAFT
temporal residual from 0.017007 to 0.016874 while slightly improving AbsRel,
delta1, and edge AbsRel. Radius two produced the best AbsRel (0.047504), while
scale/shift was effectively neutral. The full protocol and table are in
[`advanced_temporal_ablation.md`](advanced_temporal_ablation.md).
