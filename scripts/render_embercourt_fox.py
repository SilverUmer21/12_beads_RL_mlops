"""Render the current fox rig with eye details for a mobile motion review."""

from __future__ import annotations

import subprocess

from export_embercourt_assets import ART, CREAM, FOX_FPS, FOX_SECONDS, PLUM, ROOT, TIMING, fox_frame
from PIL import Image, ImageDraw, ImageFont, ImageSequence


def main() -> None:
    out = ROOT / "artifacts/embercourt"
    out.mkdir(parents=True, exist_ok=True)
    output = out / "Embercourt-Capture-Sync.mp4"
    font = ImageFont.truetype(str(ART / "CourtSerif-Regular.otf"), 28)
    small = ImageFont.truetype(str(ART / "CourtSerif-Regular.otf"), 22)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1176x880", "-r", str(FOX_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    beads = {team: Image.open(out / "assets" / f"bead-{team}.png").convert("RGBA").resize((100, 100))
             for team in ["sun", "moon"]}
    captures = {}
    for team in ["sun", "moon"]:
        with Image.open(out / "assets" / f"capture-{team}.webp") as source:
            captures[team] = [frame.convert("RGBA").resize((140, 140)) for frame in ImageSequence.Iterator(source)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i in range(FOX_FPS * FOX_SECONDS):
            frame = Image.new("RGBA", (1176, 880), PLUM)
            draw = ImageDraw.Draw(frame)
            draw.text((36, 22), "EMBERCOURT / CAPTURE REACTIONS", font=font, fill=CREAM)
            draw.text((36, 58), "The capturing fox blinks as the opposing bead disappears · animation render", font=small, fill="#d1a58c")
            for side, x in [("left", 36), ("right", 692)]:
                fox = fox_frame(side, i / FOX_FPS, capture_at=2 if side == "left" else 6)
                frame.alpha_composite(fox, (x, 98))
                crop = (150, 285, 260, 360) if side == "left" else (188, 285, 298, 360)
                detail = fox.crop(crop).resize((242, 165), Image.Resampling.LANCZOS)
                frame.alpha_composite(detail, (x + 97, 707))
                draw.text((x + 97, 677), side.title() + " eye / detail", font=small, fill=CREAM)
            for team, y, start in [("moon", 230, 2), ("sun", 450, 6)]:
                phase = (i / FOX_FPS - start) * 1000 - TIMING["impact"]
                if phase < 0:
                    frame.alpha_composite(beads[team], (538, y))
                elif phase < TIMING["eliminate"]:
                    index = min(31, int(phase / TIMING["eliminate"] * 32))
                    frame.alpha_composite(captures[team][index], (518, y - 31))
                draw.text((530, y + 105), team.title() + " bead", font=small, fill=CREAM)
            if i in [0, 30, 65, 80, 161, 176]:
                frame.convert("RGB").save(out / f"capture-sync-review-{i:03d}.png")
            process.stdin.write(frame.convert("RGB").tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("Fox motion encoding failed")
    print(f"Rendered {FOX_SECONDS}s at {FOX_FPS} fps: {output}")


if __name__ == "__main__":
    main()
