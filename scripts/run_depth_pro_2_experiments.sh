#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEPTH_PRO_2_REPO="${DEPTH_PRO_2_REPO:-/data/liqingyang/ml-depth-pro-2}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
DP2_PYTHON="${DEPTH_PRO_2_REPO}/.venv/bin/python"
PROJECT_PYTHON="${PROJECT_ROOT}/.venv/bin/python"

cd "${PROJECT_ROOT}"
test -x "${DP2_PYTHON}"
test -x "${PROJECT_PYTHON}"

ROLLER_VIDEO="data/davis_rollercoaster/rollercoaster_70f.mp4"
BONN_ROOT="outputs/benchmark_pilot/bonn_synchronous_clip"
BONN_VIDEO="${BONN_ROOT}/bonn_synchronous_110f.mp4"

if [[ ! -f "${ROLLER_VIDEO}" ]]; then
  ffmpeg -y -framerate 24 -i data/davis_rollercoaster/frames/%06d.png \
    -frames:v 70 -c:v libx264 -pix_fmt yuv420p "${ROLLER_VIDEO}"
fi
if [[ ! -f "${BONN_VIDEO}" ]]; then
  ffmpeg -y -framerate 30 -i "${BONN_ROOT}/frames/%06d.png" \
    -frames:v 110 -c:v libx264 -crf 12 -pix_fmt yuv420p "${BONN_VIDEO}"
fi

CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${DP2_PYTHON}" scripts/run_depth_pro_2.py \
  --repo "${DEPTH_PRO_2_REPO}" \
  --video "${ROLLER_VIDEO}" \
  --output-dir outputs/depth_pro_2_s_rollercoaster \
  --model depthpro2-s --mode buffered --window 16 --overlap 4 \
  --precision bf16 --expected-frames 70 --device cuda

PYTHONPATH=src "${PROJECT_PYTHON}" scripts/compare_video_depth_baselines.py \
  --frames data/davis_rollercoaster/frames \
  --reference-vda outputs/video_depth_anything_gpu/depths.npz \
  --method current_adaptive=outputs/advanced_temporal_ablation/current_adaptive.npy=proximity \
  --method bidirectional=outputs/advanced_temporal_ablation/bidirectional.npy=proximity \
  --method depth_pro_2_s=outputs/depth_pro_2_s_rollercoaster/depths_metric.npz=metric_depth \
  --flow-pairs outputs/raft_small_flows/flows.npz \
  --max-frames 70 --output outputs/depth_pro_2_s_rollercoaster/comparison.json

CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${DP2_PYTHON}" scripts/run_depth_pro_2.py \
  --repo "${DEPTH_PRO_2_REPO}" \
  --video "${BONN_VIDEO}" \
  --output-dir outputs/benchmark_pilot/depth_pro_2_s \
  --model depthpro2-s --mode buffered --window 16 --overlap 4 \
  --precision bf16 --expected-frames 110 --device cuda

for alignment in none scale; do
  PYTHONPATH=src "${PROJECT_PYTHON}" scripts/evaluate_video_depth_benchmark.py \
    --prediction outputs/benchmark_pilot/depth_pro_2_s/depths_metric.npz \
    --prediction-key depths \
    --ground-truth "${BONN_ROOT}/ground_truth_m.npy" \
    --flow-pairs outputs/benchmark_pilot/bonn_synchronous_raft_flows/flows.npz \
    --flow-key current_to_previous \
    --prediction-domain depth --alignment "${alignment}" \
    --min-depth 0.001 --max-depth 10 \
    --output "outputs/benchmark_pilot/depth_pro_2_s/evaluation_${alignment}.json"
done
