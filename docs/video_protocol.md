# Video experiment protocol

## Required comparison

- Clip: `assets/example_videos/davis_rollercoaster.mp4` from the official Video
  Depth Anything repository.
- Frames: first 100 frames at the original frame rate.
- Frame-wise baseline: Depth Anything V2-Small (`vits`).
- Temporal model: Video Depth Anything-Small (`vits`), offline inference,
  default FP16, `max_len=100`, `max_res=640`, raw NPZ enabled.
- Output type: relative depth for both methods.

## Visualization

Raw predictions are saved before visualization. Each method receives one fixed
normalization range computed over its complete 100-frame prediction. The two
methods share the same color map, but not a metric scale. Per-frame
normalization is prohibited because it can conceal flicker.

## Report record

For both methods record:

- official repository commit;
- checkpoint filename;
- actual input size and output size;
- device and precision;
- average inference time per frame;
- peak GPU memory when running on CUDA;
- three representative difficult cases from the supplied clip.

