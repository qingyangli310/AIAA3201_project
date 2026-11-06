# AIAA 3201 Project 3

Monocular metric depth estimation and video consistency.

This repository contains the team implementation for:

- Middlebury stereo geometry baselines;
- NYU Depth V2 metric-depth evaluation;
- frame-wise Depth Anything V2-Small inference;
- Video Depth Anything-Small inference;
- one lightweight improvement and a depth-aware application.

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

Extract exactly the first 100 frames at the original frame rate:

```bash
python scripts/extract_video_frames.py \
  --video external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output-dir data/davis_rollercoaster/frames \
  --max-frames 100
```

The upstream clip currently contains only 70 frames. The strict command above
therefore fails deliberately and records metadata rather than fabricating 30
frames. For pipeline smoke tests only, append `--allow-short-clip`. Resolve the
course-data discrepancy before producing report results; see
[`docs/open_questions.md`](docs/open_questions.md).

Run frame-wise Depth Anything V2-Small while preserving raw floating-point
predictions:

```bash
python scripts/run_depth_anything_v2.py \
  --repo external/Depth-Anything-V2 \
  --frames data/davis_rollercoaster/frames \
  --output-dir outputs/depth_anything_v2 \
  --encoder vits --input-size 518
```

Run offline Video Depth Anything-Small with the course-required settings:

```bash
python scripts/run_video_depth_anything.py \
  --repo external/Video-Depth-Anything \
  --video external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output-dir outputs/video_depth_anything \
  --encoder vits --max-len 100 --max-res 640 --save-npz
```

The official frame-wise video demo normalizes every frame independently. Do
not use that visualization for the report. Generate report videos with
`scripts/make_video_comparison.py`, which freezes one normalization range over
the full clip.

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

## Current milestone

Before the November 18 presentation:

1. process the same 100 frames with both Small models;
2. save raw relative-depth arrays;
3. use fixed clip-level normalization and the same color map;
4. report hardware, precision, input size, runtime, and peak GPU memory;
5. show representative flicker, edge-instability, and motion-artifact cases.
