# AIAA 3201 Project 3

Monocular metric depth estimation and video consistency.

This repository contains the team implementation for:

- Middlebury stereo geometry baselines;
- NYU Depth V2 metric-depth evaluation;
- frame-wise Depth Anything V2-Small inference;
- Video Depth Anything-Small inference;
- one lightweight improvement and a depth-aware application.

See the [H+ same-layer sampling experiment](docs/experiments/sintel_hplus/README.md#same-layer-sampling-follow-up)
for the implementation, reproduction commands, and 23-sequence Sintel results.

## Team workflow

Read [TEAM_STANDARD.md](TEAM_STANDARD.md) before adding code. The two main work
streams are:

- `feat/static-depth`: stereo and single-image metric depth;
- `feat/video-depth`: frame-wise and temporally consistent video depth.

Do not commit datasets, checkpoints, full predictions, or generated videos.

## Repository layout

```text
configs/       Reproducible experiment configurations
docs/          Protocols, experiment records, and setup notes
scripts/       User-facing command-line entry points
src/           Shared Python package
tests/         Small deterministic tests
assets/        Small figures suitable for the public repository
data/          Local datasets (ignored)
checkpoints/   Local pretrained weights (ignored)
outputs/       Local experiment outputs (ignored)
external/      Local official repositories (ignored)
```

## Member B: video quick start

Create a lightweight environment for the project utilities:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Clone the two official model repositories locally:

```bash
mkdir -p external
git clone https://github.com/DepthAnything/Depth-Anything-V2.git external/Depth-Anything-V2
git clone https://github.com/DepthAnything/Video-Depth-Anything.git external/Video-Depth-Anything
```

Install each official repository according to its own README and place the
Small checkpoints in its `checkpoints/` directory. The project uses official
preprocessing; the local scripts only standardize frames, raw outputs, timing,
and visualization.

The course target is 100 frames. The linked upstream clip currently contains
only 70, so the current reproducible run extracts every available frame at the
original frame rate and records the short source without duplicating frames:

```bash
python scripts/extract_video_frames.py \
  --video external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output-dir data/davis_rollercoaster/frames \
  --max-frames 100 --allow-short-clip --overwrite
```

The extracted metadata reports 70 frames, 960 x 540, 24 fps, and 2.916667
seconds. See [`docs/open_questions.md`](docs/open_questions.md).

Run frame-wise Depth Anything V2-Small while preserving raw floating-point
predictions:

```bash
python scripts/run_depth_anything_v2.py \
  --repo external/Depth-Anything-V2 \
  --frames data/davis_rollercoaster/frames \
  --output-dir outputs/depth_anything_v2 \
  --encoder vits --input-size 518 --max-frames 70 --warmup-frames 3
```

Create fixed-range color frames and the RGB/depth comparison video. The 1st
and 99th percentiles are computed once over the complete 70-frame prediction,
then frozen for every frame:

```bash
python scripts/make_video_comparison.py \
  --frames data/davis_rollercoaster/frames \
  --depths outputs/depth_anything_v2/depths.npy \
  --output outputs/depth_anything_v2/rgb_depth_comparison.mp4 \
  --visualization-dir outputs/depth_anything_v2/visualizations \
  --label "Depth Anything V2-Small" --fps 24 --max-frames 70
```

Generate a diagnostic shortlist for visual flicker inspection. This is not a
temporal-accuracy metric because it does not separate camera/object motion:

```bash
python scripts/analyze_framewise_temporal.py \
  --depths outputs/depth_anything_v2/depths.npy \
  --output-dir outputs/depth_anything_v2 \
  --max-frames 70 --top-k 5
```

### Part 1 frame-wise baseline status

The 70 available frames have been processed with the official
Depth Anything V2-Small checkpoint. The output is relative depth, not meters.
The reproducibility record and measured CPU/A6000 CUDA results are in
[`docs/member_b_part1_results.md`](docs/member_b_part1_results.md).

![Depth Anything V2-Small representative result](assets/results/depth_anything_v2_frame030.jpg)

Run offline Video Depth Anything-Small with the course-required settings:

```bash
python scripts/run_video_depth_anything.py \
  --repo external/Video-Depth-Anything \
  --video external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output-dir outputs/video_depth_anything_gpu \
  --encoder vits --input-size 518 --max-len 100 --max-res 640 \
  --require-cuda --allow-short-clip
```

The official frame-wise video demo normalizes every frame independently. Do
not use that visualization for the report. Generate report videos with
`scripts/make_video_comparison.py`, which freezes one normalization range over
the full clip.

Create the synchronized three-panel comparison and the adjacent-change
diagnostic:

```bash
python scripts/make_three_panel_comparison.py \
  --frames data/davis_rollercoaster/frames \
  --framewise-depths outputs/depth_anything_v2_gpu/depths.npy \
  --video-depths outputs/video_depth_anything_gpu/depths.npz \
  --output outputs/comparison_gpu/da_v2_vs_vda.mp4 \
  --fps 24 --max-frames 70

python scripts/compare_temporal_diagnostics.py \
  --framewise-depths outputs/depth_anything_v2_gpu/depths.npy \
  --video-depths outputs/video_depth_anything_gpu/depths.npz \
  --output-dir outputs/comparison_gpu --max-frames 70
```

### Part 2 video-model status

Video Depth Anything-Small has processed the same 70 available frames on an
NVIDIA RTX A6000 using FP16, input size 518, and `max_res=640`. Raw `float32`
relative-depth predictions, a 70-frame three-panel video, validation metadata,
and a diagnostic transition table were generated. See
[`docs/member_b_part2_results.md`](docs/member_b_part2_results.md).

![Frame-wise and video-depth comparison](assets/results/video_depth_comparison_frame030.jpg)

### Part 3 Farneback temporal-fusion ablation

Run the four-way 70-frame post-processing comparison from the saved raw VDA
prediction. The command uses bidirectional Farneback flow and saves direct
averaging, unfiltered flow warping, and motion/occlusion/depth-aware adaptive
fusion. All visualizations reuse the frozen original-VDA clip range.

```bash
python scripts/run_optical_flow_fusion.py \
  --frames data/davis_rollercoaster/frames \
  --depths outputs/video_depth_anything_gpu/depths.npz \
  --output-dir outputs/optical_flow_fusion_farneback \
  --max-frames 70 --fps 24 \
  --alpha 0.25 --fb-threshold 1.5 \
  --photo-threshold 0.08 --depth-threshold 0.08
```

This produces raw floating-point ablations, per-transition diagnostics, a
five-panel video, and a difficult-frame contact sheet for frames 30, 55, 56,
65, and 66. Flow-aligned change is a diagnostic rather than a ground-truth
accuracy metric. See [`docs/member_b_part3_results.md`](docs/member_b_part3_results.md).

Ground-truth benchmark evaluation is intentionally separate from the supplied
qualitative clip. The reusable evaluator reports AbsRel, RMSE, delta1,
ground-truth depth-edge metrics, and an explicitly labelled flow-aligned
temporal residual. Alignment rules and example commands are documented in
[`docs/sota_evaluation_protocol.md`](docs/sota_evaluation_protocol.md).
The first single-sequence end-to-end validation and its claim limitations are
recorded in [`docs/benchmark_pilot_bonn.md`](docs/benchmark_pilot_bonn.md).

Optional extended experiments use the same saved VDA prediction:

```bash
# Cache bidirectional RAFT-Small flow on one CUDA device.
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=checkpoints/torch-cache \
python scripts/compute_raft_small_flows.py \
  --frames data/davis_rollercoaster/frames \
  --output-dir outputs/raft_small_flows \
  --max-frames 70 --width 640 --height 360 --device cuda

# Re-run the fusion with cached RAFT flow.
python scripts/run_optical_flow_fusion.py \
  --frames data/davis_rollercoaster/frames \
  --depths outputs/video_depth_anything_gpu/depths.npz \
  --flow-pairs outputs/raft_small_flows/flows.npz \
  --flow-backend raft-small \
  --output-dir outputs/optical_flow_fusion_raft_small \
  --max-frames 70 --fps 24 --alpha 0.25 \
  --fb-threshold 1.5 --photo-threshold 0.08 --depth-threshold 0.08

# Generate the application video from the selected Farneback result.
python scripts/make_depth_blur_application.py \
  --frames data/davis_rollercoaster/frames \
  --original-depths outputs/video_depth_anything_gpu/depths.npz \
  --improved-depths outputs/optical_flow_fusion_farneback/adaptive_fusion.npy \
  --output outputs/depth_blur_farneback.mp4 \
  --max-frames 70 --fps 24
```

The advanced ablation adds robust scale/shift, two-sided `t-1,t+1` fusion,
3-pixel boundary protection, and a non-recursive `t±1,t±2` window. Run all
generation steps with:

```bash
bash scripts/run_advanced_temporal_experiments.sh
```

On both the 70-frame clip and the 110-frame Bonn ground-truth pilot, the simple
two-sided method gives the strongest temporal result. Scale/shift is nearly
identity and does not help these sequences; the radius-two version gives a
smaller but consistent improvement over the existing adaptive method. Exact
cross-flow and ground-truth results, visual checks, limitations, and the final
method decision are in
[`docs/advanced_temporal_ablation.md`](docs/advanced_temporal_ablation.md).

### CUDA one-command run

Inside the CUDA-enabled `aiaa3201` environment, install the dependencies from
`environments/cuda.txt`, place both Small checkpoints in their official
repositories, then run:

```bash
bash scripts/run_member_b_cuda.sh
```

This command verifies CUDA, extracts the common frames, profiles both models,
saves raw floating-point predictions, and creates the final three-panel video.
It is strict about 100 frames by default. Until the instructor resolves the
70-frame upstream clip discrepancy, a development-only run can be made with:

```bash
ALLOW_SHORT_CLIP=1 bash scripts/run_member_b_cuda.sh
```

The optional current external baseline is documented in
`docs/depth_pro_2_experiment.md`. It uses the official Depth Pro 2-S video API;
`scripts/run_depth_pro_2.py` records metric predictions, throughput, focal
length, and peak CUDA memory, while `scripts/compare_video_depth_baselines.py`
provides a fixed-protocol temporal diagnostic across VDA, fusion, and Depth Pro
2-S without per-frame scale fitting. The completed A6000 results show sharp
boundaries but worse temporal change on the 70-frame clip and a substantial
raw metric-scale error on the Bonn pilot; see the linked experiment document
for the measured tables and limitations.

VeloDepth was also reproduced from its official checkpoint on the same 70-frame
clip and the Bonn pilot. It is temporally stronger on Bonn but less spatially
accurate than the selected VDA result. GemDepth, ICDepth, StableDPT, and
DepthSync have different public-artifact or hardware constraints; the exact
executed/blocked status is recorded in
[`docs/external_video_depth_baselines.md`](docs/external_video_depth_baselines.md).

## Completed video milestone

The Member B Part 1 and Part 2 pipeline now:

1. processes all available linked frames with both Small models;
2. saves raw relative-depth arrays;
3. uses fixed clip-level normalization and the same color map;
4. reports hardware, precision, input size, runtime, and peak GPU memory;
5. provides synchronized visual comparisons and diagnostic transitions.

The adjacent-change values are not accuracy scores and do not compensate for
camera motion, object motion, or occlusion. Conclusions about flicker and
remaining artifacts must combine the synchronized video with those warnings.
