# Depth Pro 2-H+ on Sintel

We compared the original Apple Depth Pro 2-H+ predictions against bidirectional optical-flow fusion applied to those same predictions. The evaluation covers all 23 Sintel Clean training sequences (1,064 frames). Both variants use the same project implementation of ground-truth trajectory scoring, with one affine inverse-depth alignment per sequence and method.

| Method | Trajectory jitter ×100 ↓ | Boundary F1 ×100 ↑ |
|---|---:|---:|
| Original Depth Pro 2-H+ | 1.5655 | 45.18 |
| H+ with bidirectional optical-flow fusion | 1.3168 | 44.85 |

Trajectory jitter fell by **15.9%** in this controlled comparison. The equivalent author evaluation has not been verified.

## Evidence

- [Original H+ scores](results/hplus.json) and [fused scores](results/fused.json) contain the per-sequence track jitter, Boundary F1, and fit parameters.
- [Per-sequence CSV](results/sintel_per_sequence.csv) lists the paired jitter and AbsRel results. [Inference runtime metadata](results/hplus_runtime.json) records the 23 source video checksums, model revision, frame counts and CUDA timings.
- [Trajectory scoring](code/evaluate_sintel_jitter.py), [boundary scoring](code/evaluate_sintel_boundary.py), and the [evaluation entry point](code/score_sintel.py) contain the scoring implementation.
- [Original CUDA run command](code/run_hplus_fullclip.sh) uses the H+ `depthpro2-h` BF16 checkpoint, a 50-frame window with zero overlap, and fusion with `alpha=0.45` and an 80-pixel motion scale. The experiment-specific inference, RAFT and fusion sources are in [code/implementation](code/implementation/). The shell scripts retain the original server paths for provenance.

## Score existing predictions

Install NumPy and OpenCV in the scoring environment and provide Sintel RGB, depth, forward optical flow, invalid and occlusion masks, the corresponding lossless MKV clips, and the original Apple Depth Pro checkout for its boundary F1 implementation. For each method, the predictions root contains a subdirectory per sequence. Run the following commands from this directory after setting the referenced paths.

```bash
python code/score_sintel.py --dataset "$SINTEL_DATASET" --videos "$SINTEL_VIDEOS" \
  --predictions "$ORIGINAL_PREDICTIONS" --filename inverse_depths_metric.npz \
  --domain inverse --boundary-repo "$DEPTH_PRO_REPO" --output original.json

python code/score_sintel.py --dataset "$SINTEL_DATASET" --videos "$SINTEL_VIDEOS" \
  --predictions "$FUSED_PREDICTIONS" --filename depths.npy \
  --domain inverse --boundary-repo "$DEPTH_PRO_REPO" --output fused.json
```

The model weights, original datasets, prediction arrays and full console logs are external to this evidence directory. The [original GitHub Release](https://github.com/qingyangli310/AIAA3201_project/releases/tag/project3-sintel-supplement-2026-12-06) also includes the course videos.
