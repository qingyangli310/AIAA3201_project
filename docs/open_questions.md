# Open questions requiring course clarification

## Required clip length

The project instruction requires the first 100 frames of
`davis_rollercoaster.mp4`. On November 3, 2026, the file linked directly by the
instruction and stored in the official Video Depth Anything repository had:

- 70 frames;
- 960 x 540 resolution;
- 24 fps;
- 2.916667 seconds duration.

The official Git history shows the clip was added in commit `0c0f21c2` and no
later version of that path. The team must ask the instructor whether to:

1. use all 70 available frames; or
2. use a separate supplied 100-frame version.

Do not duplicate, interpolate, or loop 30 frames without explicit approval.

## Checkpoint download

The official Small checkpoint URLs are hosted on Hugging Face. If the local
network resets these downloads, obtain them on the TA compute environment and
verify the filenames:

- `depth_anything_v2_vits.pth`;
- `video_depth_anything_vits.pth`.

