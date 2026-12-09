# Member B Part 2: temporally consistent relative depth

## Scope completed

Video Depth Anything-Small was run in offline mode on the same decoded frames
used by the Part 1 Depth Anything V2-Small baseline. The linked official
`davis_rollercoaster.mp4` contains 70 frames rather than the 100 stated in the
course instruction, so frames `000000` through `000069` were used without
duplication, interpolation, looping, or frame-rate resampling.

Both methods produce relative depth. Their values have no metric unit, and the
two color ranges must not be interpreted as a shared distance scale.

## Reproducibility record

| Item | Value |
|---|---|
| Project implementation commit | `1cf04138c4cc16d56abb813b26a08c05eb8ab5a6` |
| Official model repository | `DepthAnything/Video-Depth-Anything` |
| Official repository commit | `4f5ae23172ba60fd7bc11ef671cca678842c7072` |
| Model | Video Depth Anything-Small (`vits`) |
| Checkpoint | `video_depth_anything_vits.pth` |
| Checkpoint SHA-256 | `13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609` |
| Source video SHA-256 | `7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8` |
| Source video | 70 frames, 960 x 540, 24 fps, 2.916667 seconds |
| Model input size | 518 |
| Maximum inference resolution | 640 |
| Saved prediction | `70 x 360 x 640`, `float32` |
| Saved value range | 0.0 to 7.4576458931 |
| Prediction type | relative depth, unit none |
| Finite-value check | passed |

## CUDA runtime measurement

The verified run used Python 3.10.12, PyTorch 2.1.2+cu118, OpenCV 4.11.0, an
NVIDIA RTX A6000, and the official default FP16 inference path. xFormers was
not installed; the official implementation used its PyTorch attention
fallback. Timing excludes model loading and video I/O.

| Metric | Result |
|---|---:|
| Inference time for 70 frames | 6.454 s |
| Mean inference time per frame | 92.199 ms |
| Peak allocated GPU memory | 8014.219 MB |
| Saved prediction | `70 x 360 x 640`, `float32`, all finite |
| Three-panel output | 70 frames, 24 fps, 2880 x 540 |

The same host and GPU family were used for the Part 1 CUDA record. The Part 1
frame-wise run measured 92.650 ms/frame and 446.260 MB peak allocated memory.
The near-equal per-frame timings should be treated as measurements of these
specific implementations and settings, not a general model-speed claim.
Video Depth Anything required substantially more peak memory because it
processes temporal windows rather than independent frames.

## Visualization protocol

- RGB, frame-wise depth, and video depth use exactly the same 70 frames.
- Output frame rate is the original 24 fps.
- Both methods use OpenCV Inferno.
- Each method receives one fixed 1st-to-99th percentile range over its entire
  clip; no frame is normalized independently.
- Frame-wise fixed range: 0.0 to 2.6952295351.
- Video-model fixed range: 0.0 to 5.2892985535.
- The separate ranges are required because both outputs are relative depth;
  equal colors across columns do not mean equal physical distance.

## Diagnostic comparison

The clip-normalized mean absolute adjacent-frame change was 0.095857 for the
frame-wise baseline and 0.096554 for Video Depth Anything, giving a ratio of
1.007. The largest transitions for both methods occur mainly near frames
55--56 and 64--66, where the camera motion and moving roller-coaster train
produce large visible changes.

These values are deliberately labelled diagnostic rather than accuracy or a
pure flicker metric. They do not motion-compensate the frames, so legitimate
camera motion, object motion, and occlusion contribute to the result. The
near-equal values therefore do not establish that either method is more
temporally accurate. A flow-warped or static-region evaluation would be needed
for a stronger numerical claim.

## Qualitative observations

1. Both models recover the main rail and support geometry consistently in the
   inspected synchronized frames.
2. Video Depth Anything produces smoother large regions and more temporally
   coherent-looking support surfaces, while preserving the primary thin rail
   structure.
3. Fast camera motion and the moving train around frames 55--56 and 65--66
   remain difficult. Boundaries around the train and thin supports still
   change substantially, and the video model can smooth fine detail.
4. The supplied clip has no depth ground truth, so these observations concern
   temporal appearance only and do not establish metric accuracy.

## Three report case studies

Run `scripts/export_video_case_studies.py` on the saved CUDA predictions to
export three figures with the experiment's frozen clip-level normalization:

1. frame 30: thin rails and support edges;
2. frames 55--56: fast motion around the roller-coaster train;
3. frames 65--66: large camera motion and occlusion.

Each figure shows synchronized RGB, Depth Anything V2-Small, and Video Depth
Anything-Small panels. The two transition cases stack consecutive frames so
that flicker, edge movement, temporal smoothing, and remaining artifacts can
be inspected without interpreting the diagnostic adjacent-change value as an
accuracy metric.

## Output inventory

```text
outputs/video_depth_anything_gpu/
├── depths.npz                     # raw 70 x 360 x 640 float32 prediction
└── runtime.json                   # provenance, environment, timing, memory

outputs/comparison_gpu/
├── da_v2_vs_vda.mp4               # RGB | DA-V2-S | VDA-S, 70 frames, 24 fps
├── da_v2_vs_vda.json              # frozen normalization metadata
├── representative_frame_030.png   # synchronized visual check
├── temporal_comparison.csv         # per-transition normalized diagnostics
├── temporal_comparison.json        # summary, top transitions, warning
└── validation.json                 # shape, dtype, finiteness, video checks
```

Large predictions, checkpoints, and generated videos remain ignored by Git.
Only code, text records, compact JSON evidence, and a compressed representative
image are committed.
