#!/usr/bin/env bash
set -euo pipefail

FRAMES=${FRAMES:-data/davis_rollercoaster/frames}
DEPTHS=${DEPTHS:-outputs/video_depth_anything_gpu/depths.npz}
FLOW_DIR=${FLOW_DIR:-outputs/farneback_flows}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/advanced_temporal_ablation}
MAX_FRAMES=${MAX_FRAMES:-70}

python scripts/compute_farneback_flows.py \
  --frames "$FRAMES" \
  --output-dir "$FLOW_DIR" \
  --max-frames "$MAX_FRAMES"

python scripts/run_advanced_temporal_ablation.py \
  --frames "$FRAMES" \
  --depths "$DEPTHS" \
  --flow-pairs "$FLOW_DIR/flows.npz" \
  --output-dir "$OUTPUT_DIR" \
  --max-frames "$MAX_FRAMES" \
  --alpha 0.25 \
  --fb-threshold 1.5 \
  --photo-threshold 0.08 \
  --depth-threshold 0.08 \
  --boundary-dilation 3 \
  --temporal-decay 0.5

python scripts/make_advanced_ablation_media.py \
  --frames "$FRAMES" \
  --original "$DEPTHS" \
  --current "$OUTPUT_DIR/current_adaptive.npy" \
  --scale-shift "$OUTPUT_DIR/scale_shift.npy" \
  --bidirectional "$OUTPUT_DIR/bidirectional.npy" \
  --full "$OUTPUT_DIR/full_radius2.npy" \
  --output-dir "$OUTPUT_DIR" \
  --max-frames "$MAX_FRAMES" \
  --fps 24

