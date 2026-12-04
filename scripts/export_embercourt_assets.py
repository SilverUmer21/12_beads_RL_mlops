"""Export the approved artwork, native SVG components and deterministic motion."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import cairosvg
from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/barahai/serve/static"
ART = STATIC / "embercourt"
OUT = ROOT / "artifacts/embercourt/assets"
CREAM, PLUM = "#f6dca2", "#2b061c"
FOX_FPS, FOX_SECONDS = 24, 12
EAR_KEYS = [(0, 0), (.08, 0), (.105, -6), (.135, 2.3), (.16, -.8), (.19, 0),
            (.62, 0), (.645, -4), (.675, 1.5), (.70, 0), (1, 0)]
EYE_KEYS = [(0, 0), (.16, 1), (.30, 1), (.50, 0), (.65, .8), (.78, .8), (1, 0)]
EYE_ALPHA = [(0, 0), (.16, 1), (.30, 1), (.50, 0), (.65, .85), (.78, .85), (1, 0)]
TIMING = {name: int(value) for name, value in re.findall(
    r"(slide|impact|eliminate|reaction|blink):\s*(\d+)", (STATIC / "embercourt.js").read_text())}
assert len(TIMING) == 5, "Runtime motion timings could not be read"


def svg_file(name: str, content: str, box: str = "-36 -36 72 72") -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">{content}</svg>'
    (OUT / name).write_text(svg)
    return svg


def css_ease(t: float, x1: float = .42, x2: float = .58) -> float:
    """The browser's ease-in-out cubic Bezier, sampled at a given time."""
    lo, hi = 0.0, 1.0
    for _ in range(20):
        s = (lo + hi) / 2
        x = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s ** 2 * x2 + s ** 3
        if x < t:
            lo = s
        else:
            hi = s
    return 3 * (1 - s) * s ** 2 + s ** 3


def key_value(keys: list[tuple[float, float]], p: float, ease: bool = False) -> float:
    for (a, av), (b, bv) in zip(keys, keys[1:], strict=False):
        if a <= p <= b:
            f = (p - a) / (b - a)
            if ease:
                f = css_ease(f)
            return av + (bv - av) * f
    return 0


def sample_keys(keys: list[tuple[float, float]], t: float) -> float:
    return key_value(keys, (t % FOX_SECONDS) / FOX_SECONDS, ease=True)


@lru_cache(maxsize=2)
def fox_layers(side: str) -> tuple[Image.Image, Image.Image, Image.Image]:
    body = Image.open(ART / f"fox-{side}.png").convert("RGBA")
    ear = body.copy()
    # Native vector masks preserve every original body/tail pixel. The ear
    # overlaps a feathered hinge behind the body, avoiding holes or doubled ears.
    body_mask = Image.open(io.BytesIO(cairosvg.svg2png(url=str(ART / f"fox-{side}-body-mask.svg"))))
    body.putalpha(ImageChops.multiply(body.getchannel("A"), body_mask.getchannel("A")))
    points = ([(88, 19), (112, 42), (135, 73), (158, 108), (173, 142), (180, 177),
               (51, 177), (45, 143), (44, 112), (49, 81), (64, 49)]
              if side == "left" else
              [(327, 21), (347, 47), (361, 78), (369, 110), (370, 138), (365, 177),
               (242, 177), (243, 145), (251, 118), (267, 91), (292, 61)])
    mask = Image.new("L", ear.size)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    ear.putalpha(ImageChops.multiply(ear.getchannel("A"), mask))
    eye = Image.open(io.BytesIO(cairosvg.svg2png(url=str(ART / f"fox-{side}-eye.svg")))).convert("RGBA")
    return body, ear, eye


def fox_frame(side: str, t: float, capture_at: float | None = None) -> Image.Image:
    """The runtime CSS rig, rendered from its unmodified artwork and vector eye."""
    body, ear, eye = fox_layers(side)
    w, h = body.size
    phase = (t + (3.1 if side == "right" else 0)) % 6 / 3
    breathe = css_ease(phase if phase <= 1 else 2 - phase)
    sx, sy = 1 + .004 * breathe, 1 + .009 * breathe
    local = t + (5.3 if side == "right" else 0)
    angle = sample_keys(EAR_KEYS, local)
    hinge = ((.73 if side == "right" else .29) * w, (.33 if side == "right" else .32) * h)
    moving_ear = ear.rotate(-angle, Image.Resampling.BICUBIC, center=hinge)
    composed = Image.alpha_composite(moving_ear, body)
    elapsed = -1 if capture_at is None else (t - capture_at) * 1000 - TIMING["impact"]
    progress = css_ease(elapsed / TIMING["blink"]) if 0 <= elapsed <= TIMING["blink"] else -1
    openness = key_value(EYE_KEYS, progress)
    opacity = key_value(EYE_ALPHA, progress)
    if openness > .0001:
        # CSS scales and fades the extra vector layer; closed frames retain the
        # exact approved expression, including its original dark eyelid.
        anchor = h * .586
        moving_eye = eye.transform(eye.size, Image.Transform.AFFINE,
                                  (1, 0, 0, 0, 1 / openness, anchor * (1 - 1 / openness)),
                                  Image.Resampling.BICUBIC)
        moving_eye.putalpha(moving_eye.getchannel("A").point([round(a * opacity) for a in range(256)]))
        composed = Image.alpha_composite(composed, moving_eye)
    tx, ty = 15 + w * .5 * (1 - sx), 15 + h * .92 * (1 - sy)
    if 0 <= elapsed <= TIMING["reaction"]:
        ty += key_value([(0, 0), (.35, -2), (1, 0)], css_ease(elapsed / TIMING["reaction"], 0, .58))
    return composed.transform((448, 576), Image.Transform.AFFINE,
                              (1 / sx, 0, -tx / sx, 0, 1 / sy, -ty / sy), Image.Resampling.BICUBIC)


def fox_frames(side: str) -> list[Image.Image]:
    return [fox_frame(side, i / FOX_FPS) for i in range(FOX_FPS * FOX_SECONDS)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    html = (STATIC / "index.html").read_text()
    symbols = {name: re.search(r'<symbol id="' + name + r'"[^>]*>(.*?)</symbol>', html).group(1)
               for name in ["sun-mark", "moon-mark", "book-mark", "gear-mark"]}
    tokens = {}
    for team, fill, shade, ink, mark in [("sun", "#de673c", "#8e3a2c", CREAM, "sun-mark"),
                                        ("moon", "#f4daa0", "#d0a26d", PLUM, "moon-mark")]:
        emblem = symbols[mark].replace("currentColor", ink)
        content = (f'<circle cy="2.2" r="25.1" fill="{shade}"/>'
                   f'<circle cy="-1.2" r="25.2" fill="{fill}" stroke="{CREAM}" stroke-width=".8"/>'
                   f'<g transform="translate(0 -2) scale(.75)" fill="{ink}" color="{ink}">{emblem}</g>')
        svg = svg_file(f"bead-{team}.svg", content)
        base = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=224, output_height=224))).convert("RGBA")
        tokens[team] = base
        base.save(OUT / f"bead-{team}.png")
        frames = []
        for i in range(32):
            t = i / 31
            ease = css_ease(t, 0, .58)
            scale = key_value([(0, 1), (.22, 1.06), (1, .3)], ease)
            size = max(1, round(224 * scale))
            token = base.resize((size, size), Image.Resampling.BICUBIC)
            token = token.rotate(-key_value([(0, 0), (.22, -4), (1, 15)], ease), Image.Resampling.BICUBIC, expand=True)
            alpha = key_value([(0, 1), (.22, .9), (1, 0)], ease)
            token.putalpha(token.getchannel("A").point([round(a * alpha) for a in range(256)]))
            frame = Image.new("RGBA", (320, 320))
            frame.alpha_composite(token, (160 - token.width // 2, round(185 - 62 * ease) - token.height // 2))
            draw = ImageDraw.Draw(frame)
            for n in range(5):
                angle = n / 5 * math.tau
                x = 160 + math.cos(angle) * 76 * ease
                y = 185 + (math.sin(angle) * 54 - 36) * ease
                opacity = int(210 * math.sin(math.pi * t))
                draw.polygon([(x - 3, y - 6), (x + 5, y), (x - 3, y + 6)], fill=(246, 220, 162, opacity))
            frames.append(frame)
        frames[0].save(OUT / f"capture-{team}.webp", save_all=True, append_images=frames[1:],
                       duration=[round((i + 1) * TIMING["eliminate"] / 32) - round(i * TIMING["eliminate"] / 32)
                                 for i in range(32)], loop=0, lossless=True)
        sheet = Image.new("RGBA", (8 * 320, 4 * 320))
        for i, f in enumerate(frames):
            sheet.alpha_composite(f, ((i % 8) * 320, (i // 8) * 320))
        sheet.save(OUT / f"capture-{team}-sheet.png")
    for name, box in [("book-mark", "0 0 48 40"), ("gear-mark", "0 0 40 40")]:
        path = symbols[name].replace("currentColor", PLUM).replace("var(--cream)", CREAM)
        svg_file(name + ".svg", f'<g fill="{PLUM}" color="{PLUM}">{path}</g>', box)
    svg_file("selection-ring.svg", f'<circle r="31" fill="none" stroke="{CREAM}" stroke-width="2.3"/>')
    for label, width, height in [("button-paper", 260, 60), ("hud-paper", 390, 66), ("status-paper", 440, 78)]:
        svg_file(label + ".svg", f'<rect x="2" y="4" width="{width - 4}" height="{height - 5}" rx="{height / 2}" fill="#17000e66"/>'
                 f'<rect x="2" y="1" width="{width - 4}" height="{height - 5}" rx="{height / 2}" fill="{CREAM}"/>', f"0 0 {width} {height}")
    skin = (STATIC / "embercourt.js").read_text()
    outer = re.search(r'const outer = "([^"]+)"', skin).group(1)
    inner = re.search(r'const inner = "([^"]+)"', skin).group(1)
    svg_file("board-frame.svg", f'<path d="{outer}" fill="#ba553e" stroke="#df8054"/>'
             f'<path d="{inner}" fill="#683647" stroke="#823f42" stroke-width="1.8"/>', "-60 -50 520 440")
    for side in ["left", "right"]:
        frames = fox_frames(side)
        durations = [round((i + 1) * 1000 / FOX_FPS) - round(i * 1000 / FOX_FPS) for i in range(len(frames))]
        frames[0].save(OUT / f"fox-{side}-idle.webp", save_all=True, append_images=frames[1:], duration=durations,
                       loop=0, lossless=False, quality=82, method=0)
        total = TIMING["impact"] + TIMING["blink"]
        count = math.ceil(total / 1000 * FOX_FPS)
        reaction = [fox_frame(side, i / count * total / 1000, capture_at=0) for i in range(count)]
        reaction[0].save(OUT / f"fox-{side}-capture.webp", save_all=True, append_images=reaction[1:],
                         duration=[round((i + 1) * total / count) - round(i * total / count) for i in range(count)],
                         loop=0, lossless=False, quality=88, method=0)
    metadata = {"style": "Embercourt approved paper artwork", "rig": {
        "left": {"breath_origin": [.5, .92], "ear_hinge": [.29, .32]},
        "right": {"breath_origin": [.5, .92], "ear_hinge": [.73, .33]}},
        "animations": {"fox_idle": {"frames": FOX_FPS * FOX_SECONDS, "fps": FOX_FPS,
                                    "canvas": [448, 576], "duration_ms": 12000,
                                    "ear_keys": EAR_KEYS, "right_phase_seconds": 5.3},
                       "fox_capture": {"frames": count, "duration_ms": total, "eye_keys": EYE_KEYS,
                                       "trigger": "capturing side only, on each confirmed elimination"},
                       "event_timing_ms": TIMING,
                       "capture": {"frames": 32, "fps": 106.67, "canvas": [320, 320], "sheet": [8, 4], "duration_ms": 300},
                       "bead_slide": {"duration_ms": 280, "easing": "cubic-bezier(.22,.7,.2,1)"}},
        "palette": {"plum": PLUM, "board": "#683647", "cream": CREAM, "sun": "#de673c", "copper": "#ba553e"}}
    (OUT / "motion-and-anchors.json").write_text(json.dumps(metadata, indent=2) + "\n")
    font = ImageFont.truetype(str(ART / "CourtSerif-Bold.otf"), 46)
    small = ImageFont.truetype(str(ART / "CourtSerif-Regular.otf"), 24)
    atlas = Image.new("RGBA", (1600, 1100), PLUM)
    draw = ImageDraw.Draw(atlas)
    draw.text((58, 40), "EMBERCOURT / ASSET REVIEW", font=font, fill=CREAM)
    draw.text((60, 105), "Approved paper foxes · independent ear layers · native SVG controls", font=small, fill="#d1a58c")
    for i, side in enumerate(["left", "right"]):
        fox = Image.open(ART / f"fox-{side}.png").convert("RGBA")
        atlas.alpha_composite(fox, (65 + i * 500, 190))
        draw.text((65 + i * 500, 770), side.title() + " fox / ears + capture-triggered blink", font=small, fill=CREAM)
    for i, team in enumerate(["sun", "moon"]):
        atlas.alpha_composite(tokens[team], (1110 + i * 240, 210))
        draw.text((1145 + i * 240, 452), team.title(), font=small, fill=CREAM)
    draw.text((1110, 550), "Capture / 140 + 300 ms", font=small, fill=CREAM)
    draw.text((1110, 595), "Slide / 280 ms", font=small, fill=CREAM)
    draw.text((1110, 640), "Ambient loop / 12 s", font=small, fill=CREAM)
    draw.text((60, 930), "All interface lettering is live text. Board lines follow the existing rules engine.", font=small, fill="#d1a58c")
    atlas.convert("RGB").save(ROOT / "artifacts/embercourt/Embercourt-Asset-Sheet.png")
    hashes = {f.name: {"sha12": hashlib.sha256(f.read_bytes()).hexdigest()[:12]}
              for f in sorted(ART.iterdir()) if f.is_file() and f.name != "asset-manifest.json"}
    (ART / "asset-manifest.json").write_text(json.dumps({"source": "approved Embercourt concept", "assets": hashes}, indent=2) + "\n")
    print("Exported Embercourt asset sheet, SVG components, fox loops and capture spritesheets.")


if __name__ == "__main__":
    main()
