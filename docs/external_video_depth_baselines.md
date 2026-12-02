# External video-depth baselines (2026-12-02)

This record distinguishes experiments that were actually executed from methods
that are only described in the survey. VDA remains the controlled Part 3 base
method; external models are context, not ablations of the proposed plug-in.

## Reproducibility status

| Method | Public implementation | Weights | CUDA experiment status |
| --- | --- | --- | --- |
| Depth Pro 2-S | Official code | Public | Complete: 70-frame clip and Bonn 110-frame pilot |
| VeloDepth | Official code | Public, 1.6 GB | Complete: 70-frame clip and Bonn 110-frame pilot |
| GemDepth | Official code | Public, 2.84 GB | Complete: 70 frames and Bonn 110 frames, reduced input size 280 and 8-frame window |
| ICDepth | Official code | Actual endpoint currently publicly redirects | Download and environment preparation in progress; inference not complete |
| StableDPT | Paper only found | Not released | Not executable from public artifacts found on the check date |
| DepthSync | Paper/project page only found | Not released | Not executable from public artifacts found on the check date |

StableDPT and DepthSync must not be listed as locally reproduced methods.
Although the ICDepth README describes gated access, the actual checkpoint URL
returned a public HTTP 302 redirect on 2026-12-02 and its download was started.
The earlier access-blocked classification was premature; successful full weight
download and model inference still need verification.

## VeloDepth execution record

- official repository: `lpiccinelli-eth/velodepth`;
- upstream commit: `fcb9a899ba6fdb960f8ff5fb3ad81d0ac22f49b2`;
- checkpoint revision: `2b2ee9fe44d0b261e736653042cecd7693f99c8c`;
- model parameters: 389,751,295;
- environment: Python 3.11.14, PyTorch 2.5.1+cu121;
- model setting: official `resolution_level=0`, no supplied camera calibration;
- GPU: NVIDIA RTX A6000.

The project runner saves raw metric depth, a fixed-range preview, runtime,
source hash, upstream commit, and peak allocated CUDA memory:

```bash
CUDA_VISIBLE_DEVICES=1 \
HF_HOME=/data/liqingyang/hf-cache \
TORCH_HOME=/data/liqingyang/torch-cache \
/data/liqingyang/velodepth/.venv/bin/python scripts/run_velodepth.py \
  --repo /data/liqingyang/velodepth \
  --video data/davis_rollercoaster/rollercoaster_70f.mp4 \
  --output-dir outputs/velodepth_rollercoaster \
  --expected-frames 70 --resolution-level 0 --device cuda
```

### Runtime

| Clip | Shape | Frames | Throughput | Peak allocated CUDA memory |
| --- | --- | ---: | ---: | ---: |
| Rollercoaster | 540 x 960 | 70 | 7.28 FPS | 4607.9 MB |
| Bonn synchronous | 480 x 640 | 110 | 4.87 FPS | 5220.1 MB |

Model loading took about 51--58 seconds and is excluded from throughput. The
smaller Bonn frames are not faster because sequence length and propagation
behavior also affect runtime; these are single-run engineering measurements.

### Rollercoaster fixed-RAFT temporal diagnostic

Every complete clip is converted to proximity and normalized once using global
1st--99th percentiles. The RAFT flow and reliability mask are fixed from
original VDA, with no per-frame alignment.

| Method | All-valid change down | Reference-reliable change down |
| --- | ---: | ---: |
| Original VDA | 0.015540 | 0.003963 |
| Existing adaptive Part 3 | 0.014983 | 0.003422 |
| Two-sided Part 3 | 0.014636 | **0.003127** |
| Depth Pro 2-S | 0.018673 | 0.009261 |
| VeloDepth | **0.011659** | 0.009165 |

VeloDepth gives the lowest change over all valid flow pixels, but not inside
the VDA-derived reliable mask. Its normalized proximity range is also much
narrower than the other methods. This cross-model number is diagnostic and
cannot replace metric ground-truth evaluation.

### Bonn metric-depth pilot

| Method/alignment | AbsRel down | delta1 up | Edge AbsRel down | OPW down | Temporal residual down |
| --- | ---: | ---: | ---: | ---: | ---: |
| VeloDepth, no alignment | 0.118794 | 0.938743 | 0.145588 | 0.009184 | 0.015386 |
| VeloDepth, one global scale | 0.084528 | 0.967876 | 0.116998 | **0.008613** | **0.014903** |
| Two-sided Part 3, sequence scale/shift | **0.047507** | **0.982678** | **0.094139** | 0.010358 | 0.016874 |
| Depth Pro 2-S, one global scale | 0.061946 | 0.985159 | 0.094778 | 0.013418 | 0.018430 |

The VeloDepth scale fit is 0.937901, substantially closer to metric scale than
Depth Pro 2-S on this clip. VeloDepth is temporally strongest in this table but
less spatially accurate than both VDA and Depth Pro 2-S after alignment. This
is direct evidence of the accuracy/temporal-consistency trade-off and does not
support one universal SOTA ranking.

## Remaining execution conditions

- GemDepth: completed with a reduced 280-pixel input and official 8-frame window;
  larger/default resolution remains a separate experiment.
- ICDepth: finish the multi-component weight downloads and dependency setup,
  then verify inference before reporting results.
- StableDPT and DepthSync: require an official code/weight release or a new
  implementation effort; the papers alone are insufficient for a fair run.

## GemDepth reduced-resolution experiment

Official commit: `652865b0ed20e727784a6b77314da1dca2f14e36`.
The official checkpoint loaded strictly without missing/unexpected keys. The
runner uses `INFER_LEN=8`, `OVERLAP=4`, `KEYFRAMES=[0,3,6,7]`, `INTERP_LEN=2`
and input size 280, with PyTorch 2.5.1+cu121. The window follows the authors'
lowest-memory option; the reduced input resolution differs from default 518.
The optional compiled RoPE extension is absent, so PyTorch RoPE is used.

| Clip | Frames | FPS | Peak allocated memory |
| --- | ---: | ---: | ---: |
| Rollercoaster | 70 | 5.06 | 5236.7 MB |
| Bonn synchronous | 110 | 4.20 | 4796.7 MB |

Bonn uses the same sequence-level inverse-depth scale/shift and independent
RAFT evaluator as VDA:

| Method | AbsRel down | delta1 up | Edge AbsRel down | OPW down | Temporal residual down |
| --- | ---: | ---: | ---: | ---: | ---: |
| VDA two-sided Part 3 | 0.047507 | 0.982678 | 0.094139 | 0.010358 | 0.016874 |
| GemDepth, input 280/window 8 | **0.033566** | **0.990900** | **0.068960** | **0.008145** | **0.012801** |

GemDepth improves both accuracy and temporal residual on this pilot despite the
reduced input resolution. This is one development sequence, not a full public
benchmark result. Larger-resolution testing and additional sequences are needed
before generalizing the ranking. Use `scripts/run_gemdepth.py` to reproduce
the exact recorded configuration.

