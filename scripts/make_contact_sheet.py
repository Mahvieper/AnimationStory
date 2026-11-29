"""Build a contact sheet from a finished video.

Usage:
    python scripts/make_contact_sheet.py output/demo_story.mp4
    python scripts/make_contact_sheet.py output/demo_story.mp4 --frames 8 --columns 2
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw  # noqa: E402

from src import config  # noqa: E402
from src.utils import media_info  # noqa: E402


def grab_frame(video: Path, time_s: float, destination: Path) -> Image.Image | None:
    proc = subprocess.run(
        [
            config.FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{time_s:.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(destination),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not destination.exists():
        return None
    return Image.open(destination).convert("RGB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample frames into a contact sheet")
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=6, help="number of samples")
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--width", type=int, default=960, help="width of each tile")
    args = parser.parse_args(argv)

    video = args.video.resolve()
    if not video.exists():
        parser.error(f"video not found: {video}")

    info = media_info(video)
    duration = float(info["duration"])
    out = args.out or video.with_name(f"{video.stem}_contact_sheet.jpg")

    frames = args.frames
    columns = max(1, min(args.columns, frames))
    rows = (frames + columns - 1) // columns

    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for index in range(frames):
            # Spread samples evenly but stay off the very first/last frame.
            t = duration * (index + 0.5) / frames
            path = Path(tmp) / f"frame_{index:02d}.png"
            frame = grab_frame(video, t, path)
            if frame is not None:
                images.append((t, frame))
        if not images:
            print("no frames could be extracted", file=sys.stderr)
            return 1

        tile_w = args.width
        tile_h = int(tile_w * images[0][1].height / images[0][1].width)
        sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "#101010")
        draw = ImageDraw.Draw(sheet)
        for index, (t, frame) in enumerate(images):
            col, row = index % columns, index // columns
            sheet.paste(
                frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS),
                (col * tile_w, row * tile_h),
            )
            draw.rectangle(
                [col * tile_w + 10, row * tile_h + 10, col * tile_w + 118, row * tile_h + 40],
                fill="#000000",
            )
            draw.text((col * tile_w + 20, row * tile_h + 18), f"{t:6.2f}s", fill="#FFFFFF")

    sheet.save(out, quality=92)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
