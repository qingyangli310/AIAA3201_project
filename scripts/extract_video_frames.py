#!/usr/bin/env python3
"""Extract the common 100-frame input used by both video methods."""

from __future__ import annotations

import argparse
from pathlib import Path

from aiaa3201.video import extract_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated six-digit PNG frames",
    )
    parser.add_argument(
        "--allow-short-clip",
        action="store_true",
        help="Development only: save all available frames instead of failing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = extract_frames(
        args.video,
        args.output_dir,
        args.max_frames,
        require_exact=not args.allow_short_clip,
        overwrite=args.overwrite,
    )
    print(
        f"Extracted {metadata.extracted_frame_count} frames at "
        f"{metadata.fps:.3f} fps to {args.output_dir}"
    )


if __name__ == "__main__":
    main()

