# Team implementation standard

This file is the contract for both team members and for any AI assistant that
changes this repository.

## Ownership

- Member A owns stereo geometry, NYU loading, UniDepthV2, and static metrics.
- Member B owns the common 100-frame video input, Depth Anything V2-Small,
  Video Depth Anything-Small, clip-level visualization, and presentation media.
- Shared files require review by the other member before merge.

## Git workflow

1. Never develop directly on `main`.
2. Use `feat/static-depth` and `feat/video-depth` for the two main streams.
3. Keep each pull request focused and include an exact reproduction command.
4. The other member must run the command before approving a merge.
5. Never commit datasets, checkpoints, secrets, full predictions, or videos.

## Data contract

- Dataset-facing RGB arrays are `H x W x 3`.
- A saved single-frame depth prediction is `H x W` `float32`.
- A saved video prediction is `T x H x W` `float32`.
- Metric depth uses meters and records `depth_type=metric`, `unit=meter`.
- Relative depth records `depth_type=relative`, `unit=none` and must never be
  described as meters.
- Model-internal layouts and precision may follow the official implementation.
  Convert to the shared contract only when saving or evaluating results.
- Test ground truth must never be used for scale fitting. A Part 3 calibration
  may fit once on NYU train/development data and must then remain frozen.

## Video protocol

- The course target is the first 100 decoded frames of
  `davis_rollercoaster.mp4` at the original frame rate. The linked upstream
  file currently contains only 70 frames; until a replacement is provided,
  use all available frames `000000` through `000069`, record the discrepancy,
  and never duplicate or interpolate frames to reach 100.
- Both methods use the same decoded frames.
- Use the relative-depth Small checkpoints and offline Video Depth Anything.
- Video Depth Anything defaults to FP16; record any change to precision,
  input size, or maximum resolution.
- Save raw floating-point predictions before making color images.
- Never normalize frames independently. Compute one range per method over the
  entire available clip, then keep it fixed for all frames.
- Use the same color map for both methods. Colors do not imply a shared metric
  scale because each method has its own fixed clip-level range.

## Experiment record

Every reportable result must identify:

- Git commit;
- configuration and command;
- model and checkpoint;
- input frame IDs and size;
- device and precision;
- inference-time definition;
- peak GPU memory where available;
- output directory;
- known warnings or failures.

## Definition of done

A task is complete only when:

- it has no personal absolute paths or secrets;
- its parameters come from CLI arguments or a committed config;
- it produces the documented raw output format;
- it has an exact command in the README or pull request;
- a deterministic unit test or a one-sample smoke test passes;
- the other member can run it from a clean checkout.

## AI handoff prompt

When asking an AI assistant to modify this project, include:

```text
Read README.md and TEAM_STANDARD.md first.
Current branch: <branch>
Task: <one precise task>
Do not modify files owned by the other work stream without explaining why.
Do not add absolute paths, datasets, checkpoints, predictions, or secrets.
Preserve the shared data contract and provide the exact verification command.
```

