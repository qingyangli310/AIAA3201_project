#!/usr/bin/env bash
set -euo pipefail
cd /data/liqingyang/AIAA3201
r=outputs/sintel_hplus_fullclip_20261205
old=outputs/sintel_sota_full
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=scripts:src
run() {
 for base in "$r"/hplus/*; do
 seq=${base##*/}
 out="$r/ablation/$1/$seq"
 mkdir -p "$out"
 if test ! -s "$out/depths.json"; then
 .venv/bin/python scripts/run_bidirectional_fusion.py --frames "$old/frames/$seq" --depths "$base/inverse_depths_metric.npz" --flow-pairs "$old/raft/$seq/flows.npz" --output "$out/depths.npy" --alpha .45 $2 > "$out/run.log" 2>&1 || return
 fi
 printf '%s %s\n' "$1" "$seq"
 done
 .venv/bin/python outputs/sintel_gt_jitter_20261205/score_sintel.py --dataset data/benchmarks/sota_sintel_full --videos "$old/videos" --predictions "$r/ablation/$1" --filename depths.npy --domain inverse --boundary-repo /data/liqingyang/ml-depth-pro --jobs 5 --output "$r/ablation/$1.json"
}
mkdir -p "$r/ablation"
run flow_only "" > "$r/ablation/flow_only.log" 2>&1 & a=$!
run boundary_gate "--motion-scale-pixels 80 --boundary-protection" > "$r/ablation/boundary_gate.log" 2>&1 & b=$!
fail=0
wait "$a" || fail=1
wait "$b" || fail=1
exit "$fail"
