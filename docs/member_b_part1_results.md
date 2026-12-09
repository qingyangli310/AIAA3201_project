# Member B Part 1: frame-wise relative-depth baseline

## Scope completed

Depth Anything V2-Small was run independently on every available frame of the
linked `davis_rollercoaster.mp4`. The linked official clip contains 70 frames,
not the 100 stated in the course instruction. The run uses frames `000000`
through `000069` without duplication, interpolation, looping, or resampling.

This is a relative-depth baseline. Its values are not meters and were not
aligned to ground truth.

## Reproducibility record

| Item | Value |
|---|---|
| Project implementation commit | `c26a8e385eb234bed29f5fd961ef213d344bbf49` |
| Official model repository | `DepthAnything/Depth-Anything-V2` |
| Official repository commit | `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf` |
| Model | Depth Anything V2-Small (`vits`) |
| Checkpoint | `depth_anything_v2_vits.pth` |
| Checkpoint SHA-256 | `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` |
| Source video SHA-256 | `7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8` |
| Source video | 70 frames, 960 x 540, 24 fps, 2.916667 seconds |
| Inference input size | 518 |
| Saved prediction | `70 x 540 x 960`, `float32` |
| Prediction type | relative depth, unit none |
| Saved value range | 0.0 to 3.8249297142 |
| Finite-value check | passed |

## Local runtime measurement

The verified local execution used Python 3.12.14, PyTorch 2.15.0, OpenCV
5.0.0, macOS arm64, CPU, and FP32. Three warm-up frames were excluded from
the timed run.

| Metric | Result |
|---|---:|
| Mean inference time per frame | 1199.211 ms |
| Median inference time per frame | 1121.761 ms |
| Peak GPU memory | not applicable |

This CPU timing is a reproducibility check, not the final course efficiency
number. The final report should add a CUDA run with GPU model, precision, mean
time per frame, and peak allocated memory.

## CUDA runtime measurement

The complete 70-frame baseline was also reproduced on the team's CUDA host on
2026-11-10. The run used Python 3.10.12, PyTorch 2.1.2+cu118, OpenCV 4.11.0,
an NVIDIA RTX A6000, and FP32. Three warm-up frames were excluded from the
timed run.

| Metric | Result |
|---|---:|
| Mean inference time per frame | 92.650 ms |
| Median inference time per frame | 92.962 ms |
| Peak allocated GPU memory | 446.260 MB |
| Saved prediction | `70 x 540 x 960`, `float32`, all finite |
| Output video | 70 frames, 24 fps |

The CUDA run used GPU 0 on a shared eight-A6000 host. Other users' workloads
were active during measurement, so this timing is a valid reproducibility
record but may be slower than an isolated benchmark. Use the same host and
comparable load when timing Video Depth Anything for the Part 2 efficiency
comparison.

## Visualization protocol

- One normalization range was computed over all 70 raw predictions.
- Range estimator: 1st and 99th clip percentiles.
- Frozen values: 0.0 and 2.6958961511.
- Color map: OpenCV Inferno.
- No frame was normalized independently.
- The raw `float32` predictions were saved before visualization.

## Local output inventory

```text
outputs/depth_anything_v2/
├── depths.npy                     # raw 70 x 540 x 960 float32 prediction
├── runtime.json                   # environment, provenance, shape, timing
├── per_frame_runtime.csv          # one timing row per frame
├── run.log                        # concise run summary
├── visualizations/                # 70 fixed-range color PNGs
├── rgb_depth_comparison.mp4       # RGB and relative depth, 70 frames, 24 fps
├── rgb_depth_comparison.json      # frozen normalization metadata
├── adjacent_frame_change.csv      # diagnostic transition shortlist data
└── temporal_diagnostic.json       # diagnostic summary and warning
```

Large predictions and videos remain ignored by Git. A compressed
representative result is committed under `assets/results/` for README review.

The CUDA outputs are stored separately under
`outputs/depth_anything_v2_gpu/` on the team's CUDA host. This directory
contains the same artifact types as the local inventory above, plus the A6000
runtime and peak-memory record.

## Qualitative observations

The frame-wise model recovers the roller-coaster structure and thin support
edges clearly in the inspected frame. The sky is consistently assigned low
relative response, while foreground rails and supports are separated. Because
each frame is inferred independently, adjacent raw predictions change across
the clip. The diagnostic identifies transitions 65-to-66, 55-to-56, 64-to-65,
58-to-59, and 54-to-55 for focused visual inspection.

These changes are not automatically classified as flicker: camera motion and
object motion are also present. The required conclusion about temporal
consistency must come from same-frame and same-transition comparison with
Video Depth Anything in Part 2.
