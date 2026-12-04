"""Render a smooth asset-review movie from the exact exported game assets."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from export_embercourt_assets import TIMING, fox_frame
from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/embercourt"
ART = OUT / "assets"
PLUM, CREAM = "#2b061c", "#f6dca2"


def read_frames(path: Path) -> list[Image.Image]:
    with Image.open(path) as im:
        return [frame.convert("RGBA").copy() for frame in ImageSequence.Iterator(im)]


def main() -> None:
    captures = {team: read_frames(ART / f"capture-{team}.webp") for team in ["sun", "moon"]}
    tokens = {team: Image.open(ART / f"bead-{team}.png").convert("RGBA") for team in ["sun", "moon"]}
    atlas = Image.open(OUT / "Embercourt-Asset-Sheet.png").convert("RGBA")
    font = ImageFont.truetype(str(ROOT / "src/barahai/serve/static/embercourt/CourtSerif-Regular.otf"), 24)
    draw = ImageDraw.Draw(atlas)
    draw.rectangle((40, 170, 1005, 752), fill=PLUM)
    draw.rectangle((1095, 175, 1595, 440), fill=PLUM)
    draw.text((1110, 735), "Move / selection", font=font, fill=CREAM)
    draw.line((1140, 835, 1480, 835), fill=CREAM, width=3)
    for x in (1140, 1480):
        draw.ellipse((x - 7, 828, x + 7, 842), fill=CREAM)
    fps, seconds = 24, 12
    output = OUT / "Embercourt-Motion-Preview.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x880", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i in range(fps * seconds):
            t = i / fps
            frame = atlas.copy()
            for side, x in [("left", 50), ("right", 550)]:
                fox = fox_frame(side, t, capture_at=5 if side == "left" else 2)
                frame.alpha_composite(fox, (x, 175))
            for team, x, start in [("sun", 1110, 2), ("moon", 1350, 5)]:
                phase = t - start - TIMING["impact"] / 1000
                duration = TIMING["eliminate"] / 1000
                if 0 <= phase < duration:
                    f = captures[team][min(31, int(phase / duration * 32))]
                    frame.alpha_composite(f, (x - 48, 137))
                elif not (duration <= phase < .95):
                    frame.alpha_composite(tokens[team], (x, 210))
            move_t = (t % 4 - 1) / .28
            move_t = min(1, max(0, move_t))
            ease = 1 - (1 - move_t) ** 3
            x = 1140 + 340 * ease
            y = 835 - 12 * math.sin(math.pi * move_t)
            bead = tokens["sun"].resize((100, 100), Image.Resampling.LANCZOS)
            frame.alpha_composite(bead, (round(x) - 50, round(y) - 50))
            if move_t == 0:
                alpha = int(180 + 70 * math.sin(t * math.pi))
                d = ImageDraw.Draw(frame)
                d.ellipse((x - 42, y - 42, x + 42, y + 42), outline=(246, 220, 162, alpha), width=2)
            rendered = frame.convert("RGB").resize((1280, 880), Image.Resampling.LANCZOS)
            if i == fps * 3:
                rendered.save(OUT / "Embercourt-Motion-Frame.png")
            proc.stdin.write(rendered.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("Motion preview encoding failed")
    print(f"Rendered 12-second, 24 fps motion study: {output}")


if __name__ == "__main__":
    main()
