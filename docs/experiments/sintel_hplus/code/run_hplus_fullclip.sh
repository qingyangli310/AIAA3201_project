#!/usr/bin/env bash
set -euo pipefail
cd /data/liqingyang/AIAA3201
run=outputs/sintel_hplus_fullclip_20261205
old=outputs/sintel_sota_full
dataset=data/benchmarks/sota_sintel_full
score=outputs/sintel_gt_jitter_20261205
model=/data/liqingyang/ml-depth-pro-2
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=scripts:src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ ${1:-} == score ]]; then
    pids=()
    for method in hplus fused; do
        filename=depths.npy
        [[ $method != hplus ]] || filename=inverse_depths_metric.npz
        .venv/bin/python "$score/score_sintel.py" --dataset "$dataset" --videos "$old/videos" \
            --predictions "$run/$method" --filename "$filename" --domain inverse \
            --boundary-repo /data/liqingyang/ml-depth-pro --jobs 6 --output "$run/$method.json" &
        pids+=("$!")
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    [[ $fail == 0 && -s "$run/hplus.json" && -s "$run/fused.json" ]]
    exit
fi

shard=${1:-0}
parts=${2:-1}
index=0
for video in "$old"/videos/*.mkv; do
    seq=${video##*/}
    seq=${seq%.mkv}
    index=$((index + 1))
    (( (index - 1) % parts == shard )) || continue
    out="$run/hplus/$seq"
    mkdir -p "$out" "$run/fused/$seq"
    count=$(find "$old/frames/$seq" -maxdepth 1 -name '*.png' | wc -l)
    if [[ ! -s "$out/runtime.json" ]]; then
        "$model/.venv/bin/python" scripts/run_depth_pro_2.py --repo "$model" --video "$video" \
            --output-dir "$out" --model depthpro2-h --window 50 --overlap 0 --expected-frames "$count" \
            > "$out/inference.log" 2>&1
    fi
    if [[ ! -s "$run/fused/$seq/depths.json" ]]; then
        .venv/bin/python scripts/run_bidirectional_fusion.py --frames "$old/frames/$seq" \
            --depths "$out/inverse_depths_metric.npz" --flow-pairs "$old/raft/$seq/flows.npz" \
            --output "$run/fused/$seq/depths.npy" --max-frames "$count" \
            --alpha 0.45 --motion-scale-pixels 80 > "$run/fused/$seq/fusion.log" 2>&1
    fi
    printf '%s %s\n' "$seq" "$count"
done
