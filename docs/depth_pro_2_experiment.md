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

Exact commands and measured results are added below after the CUDA runs finish.

## Interpretation rules

- Do not compare raw numeric values between VDA relative depth and Depth Pro 2
  metric depth.
- Do not call the rollercoaster temporal diagnostic an accuracy metric.
- Do not describe Depth Pro 2-S as an ablation of the VDA fusion module.
- A newer external model outperforming the project does not invalidate Part 3;
  the project contribution is a lightweight, training-free VDA plug-in.
- The official repository does not include its evaluation code, so our Bonn
  numbers use the same inspectable evaluator already used for the project pilot.
