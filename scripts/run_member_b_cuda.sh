#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root inside the CUDA-enabled aiaa3201 environment.
VIDEO_PATH="${VIDEO_PATH:-external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4}"
FRAME_COUNT="${FRAME_COUNT:-100}"
ALLOW_SHORT_CLIP="${ALLOW_SHORT_CLIP:-0}"
FPS="${FPS:-24}"

python scripts/check_cuda_environment.py

SHORT_ARGS=()
if [[ "${ALLOW_SHORT_CLIP}" == "1" ]]; then
  SHORT_ARGS+=(--allow-short-clip)
fi

python scripts/extract_video_frames.py \
  --video "${VIDEO_PATH}" \
  --output-dir data/davis_rollercoaster/frames \
  --max-frames "${FRAME_COUNT}" \
  --overwrite \
  "${SHORT_ARGS[@]}"

ACTUAL_FRAMES="$(find data/davis_rollercoaster/frames -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')"

python scripts/run_depth_anything_v2.py \
  --repo external/Depth-Anything-V2 \
  --frames data/davis_rollercoaster/frames \
  --output-dir outputs/depth_anything_v2 \
  --encoder vits \
  --input-size 518 \
  --max-frames "${ACTUAL_FRAMES}" \
  --require-cuda

python scripts/run_video_depth_anything.py \
  --repo external/Video-Depth-Anything \
  --video "${VIDEO_PATH}" \
  --output-dir outputs/video_depth_anything \
  --encoder vits \
  --input-size 518 \
  --max-len "${FRAME_COUNT}" \
  --max-res 640 \
  --require-cuda \
  "${SHORT_ARGS[@]}"

python scripts/make_three_panel_comparison.py \
  --frames data/davis_rollercoaster/frames \
  --framewise-depths outputs/depth_anything_v2/depths.npy \
  --video-depths outputs/video_depth_anything/depths.npz \
  --output outputs/comparison/da_v2_vs_vda.mp4 \
  --fps "${FPS}" \
  --max-frames "${ACTUAL_FRAMES}"

echo "Member B outputs are ready under outputs/."
