# External video-depth baselines (2026-12-02)

This record distinguishes experiments that were actually executed from methods
that are only described in the survey. VDA remains the controlled Part 3 base
method; external models are context, not ablations of the proposed plug-in.

## Reproducibility status

| Method | Public implementation | Weights | CUDA experiment status |
| --- | --- | --- | --- |
| Depth Pro 2-S | Official code | Public | Complete: 70-frame clip and Bonn 110-frame pilot |
| VeloDepth | Official code | Public, 1.6 GB | Complete: 70-frame clip and Bonn 110-frame pilot |
| GemDepth | Official code | Public, 2.84 GB | Repository and weight prepared; full run requires at least about 15 GB free VRAM even with the authors' lowest documented configuration |
| ICDepth | Official code | Gated | Repository cloned; blocked because `Alexhe101/WanxDepth` requires accepting access terms and the CUDA account has no Hugging Face token |
| StableDPT | Paper only found | Not released | Not executable from public artifacts found on the check date |
| DepthSync | Paper/project page only found | Not released | Not executable from public artifacts found on the check date |

StableDPT and DepthSync must not be listed as locally reproduced methods.
ICDepth can only continue after the user accepts the model license and provides
an authenticated Hugging Face session. These are artifact/access constraints,
not CUDA implementation failures.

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

- GemDepth: wait for at least 15 GB free VRAM for its documented 8-frame
  configuration, or label any smaller emergency configuration as nonstandard.
- ICDepth: accept the model access conditions at
  `https://huggingface.co/Alexhe101/WanxDepth`, then authenticate on CUDA.
- StableDPT and DepthSync: require an official code/weight release or a new
  implementation effort; the papers alone are insufficient for a fair run.

