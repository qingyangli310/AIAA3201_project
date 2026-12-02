#!/usr/bin/env python3
"""Profile official GemDepth with an explicitly recorded small-window setup."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from run_velodepth import read_video, git_commit, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-size', type=int, default=280)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import model.gemdepth as module
    module.INFER_LEN = 8
    module.OVERLAP = 4
    module.KEYFRAMES = [0, 3, 6, 7]
    module.INTERP_LEN = 2
    frames, fps = read_video(args.video)
    model = module.GemDepth(encoder='vitl', features=256,
                            out_channels=[256, 512, 1024, 1024])
    checkpoint = torch.load(args.repo / 'checkpoint/gemdepth.pth',
                            map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    depths, _ = model.infer_video_depth(frames, fps, input_size=args.input_size,
                                        device='cuda', fp32=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / 'depths.npz', depths=depths)
    record = dict(upstream_commit=git_commit(args.repo),
                  source_video_sha256=sha256(args.video),
                  frames=len(depths), prediction_shape=list(depths.shape),
                  input_size=args.input_size, window=8, overlap=4,
                  depth_domain='relative_inverse_depth',
                  inference_seconds=elapsed, throughput_fps=len(depths)/elapsed,
                  peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                  pytorch_version=torch.__version__)
    (args.output_dir / 'runtime.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
