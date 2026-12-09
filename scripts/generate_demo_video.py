"""Generate a reproducible multi-lane traffic & crosswalk simulation video."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from sentinel_vision.config import PROJECT_ROOT
from sentinel_vision.pipeline import _draw_synthetic_frame


def generate_video(output_path: Path, num_frames: int = 300, fps: int = 30) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_path}")

    try:
        for idx in range(num_frames):
            frame = _draw_synthetic_frame(idx, width=width, height=height)
            writer.write(frame)
    finally:
        writer.release()

    print(f"Generated demo video at {output_path} ({num_frames} frames @ {fps} FPS)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic traffic demo video.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "demo_traffic.mp4")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    generate_video(args.out, num_frames=args.frames, fps=args.fps)


if __name__ == "__main__":
    main()
