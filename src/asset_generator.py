"""Generate the complete zero-download starter asset pack.

Outputs
-------
assets/backgrounds/village_banyan_tree.png (+ _fg.png)
assets/backgrounds/village_huts_day.png (+ _fg.png)
assets/characters/<name>/body.png, head.png, eyes_*.png, mouth_*.png,
                         arm_<side>_<pose>.png, rig.json
assets/audio/bgm/village_morning.wav, village_evening.wav
assets/audio/sfx/whoosh.wav, twinkle.wav, thud.wav
assets/backgrounds/vignette.png

Everything is drawn/synthesised locally with Pillow + NumPy.  No model
downloads are required for the starter pack.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .art import (
    Canvas,
    add_grain,
    draw_banyan_tree,
    draw_bird,
    draw_cloud,
    draw_field_rows,
    draw_flower,
    draw_grass_tuft,
    draw_hills,
    draw_hut,
    draw_path,
    draw_sun,
    draw_well,
    hex_rgb,
    make_vignette,
    mix,
    rgba,
    shade,
)
from .utils import ensure_dir, get_logger, save_json, setup_logging

# ---------------------------------------------------------------------------
# Character geometry
# ---------------------------------------------------------------------------
CHAR_W, CHAR_H = 900, 1350
HEAD_SIZE = 480
HEAD_ANCHOR = (210, 96)
CENTER_X = 450
FOOT_Y = 1325
VISIBLE_TOP = 40


@dataclass
class CharacterSpec:
    name: str
    display_name: str
    skin: str
    skin_shadow: str
    hair: str
    beard: str
    turban: str
    turban_dark: str
    kurta: str
    kurta_dark: str
    dhoti: str
    dhoti_dark: str
    sash: str
    shoe: str
    lip: str
    eye: str
    accent: str
    beard_style: str
    turban_style: str
    age: str
    gender: str = "male"
    build: float = 1.0
    display_hi: str = ""
    voice_en: str = "am_onyx"
    voice_hi: str = "hm_omega"
    speed: float = 1.0
    pitch: float = 1.0
    extras: dict = field(default_factory=dict)
    # Clothing.  Women wear sarees by default; ``outfit`` can override this
    # ("saree", "lehenga", "kurta").  The saree/blouse colours fall back to the
    # legacy kurta/dhoti fields so older callers keep working.
    outfit: str = ""
    saree: str = ""
    saree_dark: str = ""
    blouse: str = ""
    blouse_dark: str = ""
    pallu: str = ""
    hair_style: str = ""
    jewelry: str = ""


SPECS: dict[str, CharacterSpec] = {
    "elder_man": CharacterSpec(
        name="elder_man",
        display_name="Elder Man",
        skin="#C68642",
        skin_shadow="#9A5F2A",
        hair="#EDEDED",
        beard="#F4F1EA",
        turban="#E07A2E",
        turban_dark="#A95018",
        kurta="#F2E2C4",
        kurta_dark="#C9AE83",
        dhoti="#FBF7EC",
        dhoti_dark="#D9CFBB",
        sash="#8B3A2E",
        shoe="#5A3A22",
        lip="#8E4A42",
        eye="#4A2E1A",
        accent="#E8A33D",
        beard_style="elder",
        turban_style="elder",
        age="elder",
        build=1.0,
        voice_en="am_onyx",
        voice_hi="hm_omega",
        speed=0.90,
        pitch=0.95,
        extras={"shawl": "#F7EEDB", "shawl_dark": "#D8C7A8"},
    ),
    "villager_ramu": CharacterSpec(
        name="villager_ramu",
        display_name="Ramu",
        skin="#B97843",
        skin_shadow="#8C5426",
        hair="#24160F",
        beard="#24160F",
        turban="#2E7D6B",
        turban_dark="#1C574A",
        kurta="#E8A33D",
        kurta_dark="#B97A1F",
        dhoti="#F4E6C8",
        dhoti_dark="#CBB88F",
        sash="#7A2E2E",
        shoe="#4A2E1A",
        lip="#7A3A34",
        eye="#3A2112",
        accent="#4FB3A9",
        beard_style="moustache",
        turban_style="ramu",
        age="young",
        build=1.02,
        voice_en="am_adam",
        voice_hi="hm_psi",
        speed=1.06,
        pitch=1.03,
        extras={"bangles": "#E8C15A"},
    ),
    "villager_shyam": CharacterSpec(
        name="villager_shyam",
        display_name="Shyam",
        skin="#8D5524",
        skin_shadow="#633A16",
        hair="#1D120C",
        beard="#1D120C",
        turban="#3B5BA5",
        turban_dark="#253C73",
        kurta="#4A7C59",
        kurta_dark="#2E5539",
        dhoti="#F5F0E1",
        dhoti_dark="#CFC7B2",
        sash="#C9A227",
        shoe="#3A2A1A",
        lip="#6B2E2E",
        eye="#2E1B0E",
        accent="#7FA7E8",
        beard_style="none",
        turban_style="shyam",
        age="young",
        build=0.97,
        voice_en="am_michael",
        voice_hi="hm_omega",
        speed=1.02,
        pitch=1.12,
        extras={"tilak": "#D94F30"},
    ),
}


# ---------------------------------------------------------------------------
# Character drawing helpers
# ---------------------------------------------------------------------------
def _mirror(points: list[tuple[float, float]], axis: float = 450.0):
    return [(2 * axis - x, y) for x, y in points]


def draw_turban(c: Canvas, spec: CharacterSpec) -> None:
    t = spec.turban
    td = spec.turban_dark
    if spec.turban_style == "elder":
        c.ellipse((92, 48, 388, 220), fill=t, outline=td, width=4)
        c.ellipse((122, 12, 358, 152), fill=shade(t, 1.06), outline=td, width=3)
        for start, end in [(196, 300), (210, 320), (225, 335)]:
            c.arc((100, 62, 380, 238), start, end, fill=rgba(td, 210), width=6)
        for start, end in [(200, 280), (218, 300)]:
            c.arc((118, 74, 362, 226), start, end, fill=rgba(shade(t, 1.18), 190), width=4)
        # Pleated fan
        for i in range(5):
            x = 170 + i * 28
            c.polygon(
                [(x, 42), (x + 18, 10), (x + 32, 48), (x + 16, 78)],
                fill=shade(t, 0.92 if i % 2 else 1.08),
                outline=rgba(td, 140),
                width=1,
            )
        c.circle((356, 152), 26, fill=td)
        c.polygon([(356, 152), (392, 178), (372, 198), (348, 170)], fill=td)
        c.circle((350, 146), 8, fill=rgba(shade(t, 1.2), 200))
    elif spec.turban_style == "ramu":
        c.ellipse((112, 52, 368, 208), fill=t, outline=td, width=4)
        c.ellipse((150, 20, 330, 120), fill=shade(t, 1.07), outline=td, width=3)
        c.rounded_rect((118, 148, 362, 196), 18, fill=td)
        c.line([(122, 168), (358, 168)], fill=rgba(shade(t, 1.2), 210), width=5)
        c.circle((330, 66), 22, fill=td)
        c.circle((330, 66), 13, fill=shade(t, 1.16))
        c.arc((318, 54, 342, 78), 200, 340, fill=rgba(shade(t, 1.3), 200), width=2)
        c.line([(346, 74), (360, 96)], fill=td, width=5)
        # Side tassel
        c.line([(356, 176), (380, 220)], fill=spec.accent, width=4)
        c.circle((382, 226), 7, fill=spec.accent)
    elif spec.turban_style in {"bun", "long"}:
        # Bare-headed: a smooth hair cap with a side part.  No band across the
        # forehead and no ear-flap ovals, which read as a helmet.
        hh = spec.hair
        hsh = shade(hh, 0.66)
        if spec.turban_style == "bun":
            # Low bun behind the ear, drawn first so the cap overlaps its top.
            c.circle((374, 288), 30, fill=hh, outline=hsh, width=3)
            c.circle((366, 278), 11, fill=rgba(shade(hh, 1.25), 110))
        # Smooth skull dome sampled from an ellipse, then a hairline sweep.
        dome = []
        for k in range(25):
            a = math.pi + math.pi * k / 24
            dome.append((240 + 140 * math.cos(a), 226 + 168 * math.sin(a)))
        dome.extend(
            [
                (352, 204),
                (310, 184),
                (268, 176),
                (240, 178),
                (212, 176),
                (170, 184),
                (128, 204),
            ]
        )
        c.polygon(dome, fill=hh)
    else:  # shyam
        c.ellipse((100, 50, 380, 214), fill=t, outline=td, width=4)
        c.polygon(
            [(238, 16), (348, 74), (318, 166), (238, 122)],
            fill=shade(t, 1.05),
            outline=td,
            width=3,
        )
        for start, end in [(200, 310), (215, 330), (230, 345)]:
            c.arc((108, 64, 372, 232), start, end, fill=rgba(td, 200), width=6)
        c.arc((124, 76, 356, 220), 205, 290, fill=rgba(shade(t, 1.2), 180), width=4)
        # Pearl brooch on the front fold
        c.circle((336, 96), 10, fill="#F7F3E8", outline="#D8D0BC", width=2)
        c.circle((333, 93), 3.5, fill=rgba("#FFFFFF", 230))


def draw_head(spec: CharacterSpec) -> Image.Image:
    c = Canvas(HEAD_SIZE, HEAD_SIZE, scale=2)
    skin = spec.skin
    skin_sh = spec.skin_shadow
    hair = spec.hair

    # Back hair / silhouette behind the face
    c.ellipse((96, 84, 384, 334), fill=hair, outline=shade(hair, 0.65), width=3)

    # Ears
    for ex in (105, 335):
        c.ellipse((ex, 238, ex + 40, 310), fill=skin, outline=skin_sh, width=2)
        c.ellipse((ex + 9, 254, ex + 29, 296), fill=rgba(skin_sh, 90))

    # Face
    c.ellipse((120, 110, 360, 412), fill=skin, outline=skin_sh, width=3)
    # Forehead highlight
    c.ellipse((160, 132, 320, 250), fill=rgba(shade(skin, 1.10), 90))

    draw_turban(c, spec)

    # Eyebrows
    brow = shade(hair, 0.62) if (spec.gender == "female" and spec.age == "elder") else shade(hair, 0.9)
    if spec.gender == "female":
        # Softer arched brows instead of the thick male blocks.
        c.arc((150, 202, 230, 252), 200, 332, fill=brow, width=5)
        c.arc((250, 202, 330, 252), 208, 340, fill=brow, width=5)
        c.line([(152, 236), (146, 241)], fill=brow, width=3)
        c.line([(328, 236), (334, 241)], fill=brow, width=3)
    else:
        left_brow = [(152, 232), (184, 216), (220, 224), (218, 238), (184, 232), (156, 242)]
        c.polygon(left_brow, fill=brow, outline=shade(brow, 0.7), width=1)
        c.polygon(_mirror(left_brow, 240), fill=brow, outline=shade(brow, 0.7), width=1)

    # Eyelid creases (eyes themselves are separate layers)
    c.arc((172, 244, 218, 284), 200, 340, fill=rgba(skin_sh, 170), width=2)
    c.arc((262, 244, 308, 284), 200, 340, fill=rgba(skin_sh, 170), width=2)

    # Nose
    if spec.gender == "female":
        c.polygon(
            [(240, 290), (233, 312), (240, 322), (247, 312)],
            fill=shade(skin, 1.03),
            outline=rgba(skin_sh, 120),
            width=2,
        )
        c.ellipse((231, 312, 240, 321), fill=rgba(skin_sh, 110))
        c.ellipse((240, 312, 249, 321), fill=rgba(skin_sh, 110))
        # Cheek blush
        c.ellipse((168, 296, 214, 338), fill=rgba("#E58C7A", 36))
        c.ellipse((266, 296, 312, 338), fill=rgba("#E58C7A", 36))
    else:
        c.polygon(
            [(240, 258), (222, 312), (240, 324), (258, 312)],
            fill=shade(skin, 1.04),
            outline=rgba(skin_sh, 170),
            width=2,
        )
        c.ellipse((225, 306, 236, 318), fill=rgba(skin_sh, 150))
        c.ellipse((244, 306, 255, 318), fill=rgba(skin_sh, 150))
        c.line([(240, 264), (236, 300)], fill=rgba(shade(skin, 1.18), 120), width=3)

    # Mouth shadow / crease
    c.ellipse((202, 330, 278, 374), fill=rgba(skin_sh, 45))
    c.line([(208, 352), (272, 352)], fill=rgba(skin_sh, 100), width=2)

    # A soft double chin reads as age on the older women.
    if spec.gender == "female" and str(spec.age).lower() == "elder":
        c.ellipse((204, 378, 276, 416), fill=rgba(skin_sh, 45))
        c.arc((208, 382, 272, 414), 200, 340, fill=rgba(skin_sh, 110), width=3)

    # Facial hair
    if spec.beard_style == "elder":
        beard = spec.beard
        bsh = shade(beard, 0.82)
        left = [
            (116, 282),
            (172, 298),
            (186, 332),
            (174, 392),
            (204, 442),
            (168, 430),
            (136, 374),
            (120, 322),
        ]
        right = _mirror(left, 240)
        c.polygon(left, fill=beard, outline=bsh, width=2)
        c.polygon(right, fill=beard, outline=bsh, width=2)
        chin = [(184, 382), (296, 382), (284, 452), (240, 486), (196, 452)]
        c.polygon(chin, fill=beard, outline=bsh, width=2)
        # Moustache
        m_left = [(182, 326), (218, 314), (240, 328), (216, 340), (186, 338)]
        c.polygon(m_left, fill=beard, outline=bsh, width=2)
        c.polygon(_mirror(m_left, 240), fill=beard, outline=bsh, width=2)
        # Beard texture
        for i in range(9):
            x = 150 + i * 22
            c.line(
                [(x, 330 + (i % 3) * 14), (x + 10, 410 + (i % 4) * 12)],
                fill=rgba(bsh, 110),
                width=2,
            )
        c.line([(240, 392), (240, 468)], fill=rgba(bsh, 80), width=3)
    elif spec.beard_style == "moustache":
        m_left = [(184, 326), (220, 314), (240, 330), (216, 340), (188, 338)]
        c.polygon(m_left, fill=spec.beard, outline=shade(spec.beard, 0.7), width=2)
        c.polygon(_mirror(m_left, 240), fill=spec.beard, outline=shade(spec.beard, 0.7), width=2)
        c.arc((210, 300, 270, 350), 200, 340, fill=rgba(spec.beard, 100), width=3)

    # Age lines / tilak
    if spec.age == "elder":
        if spec.gender != "female":
            for i, y in enumerate((190, 204, 218)):
                c.arc((176, y - 8, 304, y + 18), 200, 340, fill=rgba(skin_sh, 120), width=2)
        for dx in (-1, 1):
            for i in range(3):
                c.line(
                    [(190 + dx * 18, 272 + i * 7), (170 + dx * 18, 262 + i * 10)],
                    fill=rgba(skin_sh, 90),
                    width=2,
                )
        c.line([(216, 326), (198, 352)], fill=rgba(skin_sh, 90), width=2)
        c.line([(264, 326), (282, 352)], fill=rgba(skin_sh, 90), width=2)
    if "tilak" in spec.extras:
        c.arc((218, 178, 262, 226), 200, 340, fill=spec.extras["tilak"], width=5)
        c.circle((240, 198), 4, fill=spec.extras["tilak"])
    if "bindi" in spec.extras:
        female = spec.gender == "female"
        radius = (11 if str(spec.age).lower() == "elder" else 9) if female else 7
        c.circle(
            (240, 196),
            radius,
            fill=spec.extras["bindi"],
            outline=shade(spec.extras["bindi"], 0.68),
            width=1,
        )
        if female:
            c.circle((237, 192), max(2, radius // 3), fill=rgba("#FFFFFF", 100))

    # Earrings for the elder
    if spec.beard_style == "elder":
        c.circle((122, 306), 6, fill="#E8C15A", outline="#A97A1E", width=1)
    if spec.gender == "female" and str(spec.age).lower() != "child":
        if str(spec.age).lower() == "elder":
            c.ellipse((110, 290, 142, 332), outline="#E8C15A", width=5)
            c.ellipse((338, 290, 370, 332), outline="#E8C15A", width=5)
        else:
            c.circle((124, 306), 6, fill="#E8C15A", outline="#A97A1E", width=1)
            c.circle((356, 306), 6, fill="#E8C15A", outline="#A97A1E", width=1)

    return c.final()


def draw_eyes(spec: CharacterSpec, closed: bool) -> Image.Image:
    c = Canvas(HEAD_SIZE, HEAD_SIZE, scale=2)
    for cx in (195, 285):
        cy = 266
        if closed:
            c.arc((cx - 22, cy - 12, cx + 22, cy + 14), 15, 165, fill="#2B1A12", width=4)
            for k in (-1, 0, 1):
                c.line(
                    [(cx + k * 11, cy + 4), (cx + k * 13, cy + 13)],
                    fill=rgba("#2B1A12", 190),
                    width=2,
                )
            c.arc((cx - 24, cy - 20, cx + 24, cy + 8), 200, 340, fill=rgba(spec.skin_shadow, 130), width=2)
        else:
            female = spec.gender == "female"
            rx, ry = (25, 16) if female else (21, 13)
            c.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill="#FFF8EE", outline=rgba("#3A2418", 200), width=2)
            c.circle((cx + 1, cy), 12 if female else 10, fill=spec.eye, outline="#24140B", width=1)
            c.circle((cx + 1, cy), 5.5 if female else 5, fill="#120B07")
            c.circle((cx - 2, cy - 3), 2.8 if female else 2.6, fill=rgba("#FFFFFF", 240))
            c.arc((cx - rx - 2, cy - 20, cx + rx + 2, cy + 4), 200, 340, fill="#2B1A12", width=4)
            c.line([(cx - rx + 1, cy + 7), (cx + rx - 1, cy + 7)], fill=rgba("#3A2418", 120), width=2)
            if female:
                out = -1 if cx < 240 else 1
                for k, (dx, dy) in enumerate(((22, -6), (26, 1), (27, 8))):
                    c.line(
                        [(cx + out * 20, cy + dy * 0.4), (cx + out * dx, cy + dy - 3)],
                        fill=rgba("#2B1A12", 190),
                        width=2,
                    )
            if cx > 240:
                c.line([(cx + rx - 2, cy - 2), (cx + rx + 5, cy - 7)], fill=rgba("#2B1A12", 170), width=2)
                c.line([(cx + rx - 2, cy + 3), (cx + rx + 6, cy + 2)], fill=rgba("#2B1A12", 150), width=2)
    return c.final()


MOUTH_SHAPES = ("A", "B", "C", "D", "E", "F", "G", "H", "X")


# The nine Preston Blair visemes, rebuilt so they read at puppet scale:
# a single soft opening, a thin lip rim instead of a fat ring, a rounded
# dental arch instead of a white rectangle, and a quiet lower-lip accent.
# ``cy`` is the closed-lip seam, not the middle of the opening, so every
# shape keeps its upper lip on the same line and only the jaw drops.
def draw_mouth(spec: CharacterSpec, shape: str) -> Image.Image:
    c = Canvas(HEAD_SIZE, HEAD_SIZE, scale=2)
    cx, cy = 240, 352
    lip = spec.lip
    lip_light = shade(lip, 1.16)
    lip_dark = shade(lip, 0.62)
    interior = "#451216"
    teeth = "#EADCC1"
    teeth_shadow = rgba("#B79E76", 175)
    tongue = "#A84A50"
    tongue_light = rgba("#C97A7A", 200)
    lip_line = rgba(lip_dark, 235)

    # Upper lip stays put; the opening always starts on the same line.
    TOP = cy - 8

    def opening(width: float, height: float, *, top: float = TOP) -> tuple[float, float, float, float]:
        box = (cx - width / 2.0, top, cx + width / 2.0, top + height)
        c.ellipse(box, fill=interior)
        return box

    def teeth_arch(box: tuple[float, float, float, float], *, depth: float = 0.26, inset: float = 0.34) -> None:
        """Upper dental arch sitting just under the lip, gum line curved."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        arch_h = max(2.5, h * depth)
        top = y0 + 2.5
        arch = (cx - w * inset, top, cx + w * inset, top + 2.0 * arch_h)
        c.pieslice(arch, 180, 360, fill=teeth)
        # A dark lip shadow above the teeth and a soft biting edge below.
        c.arc(
            (arch[0], arch[1] - 2.0, arch[2], arch[1] + 4.0),
            200,
            340,
            fill=rgba(lip_dark, 150),
            width=2.0,
        )
        c.line(
            [(arch[0] + 2, top + arch_h), (arch[2] - 2, top + arch_h)],
            fill=teeth_shadow,
            width=1.3,
        )
        # Two faint gaps read as a row of teeth without drawing every tooth.
        for offset in (-0.16, 0.16):
            x = cx + w * offset
            c.line(
                [(x, top + arch_h * 0.18), (x, top + arch_h * 0.82)],
                fill=rgba("#C9B48F", 90),
                width=1.0,
            )

    def tongue_pad(box: tuple[float, float, float, float], *, spread: float = 0.40, rise: float = 0.36) -> None:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        c.ellipse(
            (cx - w * spread / 2.0, y1 - h * rise, cx + w * spread / 2.0, y1 - h * 0.03),
            fill=tongue,
        )
        c.ellipse(
            (cx - w * spread * 0.28, y1 - h * rise * 0.72, cx + w * spread * 0.28, y1 - h * 0.10),
            fill=tongue_light,
        )

    def rim(box: tuple[float, float, float, float], width: float = 2.6) -> None:
        c.ellipse(box, outline=lip_line, width=width)

    def lower_lip(box: tuple[float, float, float, float], *, drop: float = 4.0) -> None:
        x0, y0, x1, y1 = box
        w = x1 - x0
        c.arc(
            (x0 + w * 0.12, y0 + (y1 - y0) * 0.30 + drop, x1 - w * 0.12, y1 + drop),
            18,
            162,
            fill=rgba(lip_light, 165),
            width=3.0,
        )

    if shape in ("A", "X"):
        # Closed mouth: a soft lower lip and one clean seam, no mound of art.
        c.ellipse((cx - 27, cy - 2, cx + 27, cy + 9), fill=rgba(lip_light, 120))
        lift = 5.0 if shape == "X" else 3.5
        seam = [
            (cx - 34, cy - lift * 0.25),
            (cx - 19, cy - lift),
            (cx, cy - lift - 1.0),
            (cx + 19, cy - lift),
            (cx + 34, cy - lift * 0.25),
        ]
        c.line(seam, fill=lip_line, width=3.2)
        c.line(
            [(x0, y + 2.0) for x0, y in seam[1:-1]],
            fill=rgba("#2B0B0D", 110),
            width=1.2,
        )
        return c.final()

    if shape == "B":
        # M / B / P: lips pressed, only a slim dark seam and a lip pad.
        c.ellipse((cx - 27, cy - 5, cx + 27, cy + 8), fill=rgba(lip_light, 130))
        box = opening(54, 8, top=cy - 5)
        rim(box, 2.4)
        lower_lip(box, drop=2.5)
        return c.final()

    if shape == "E":
        # O / W: rounded pucker.  A dark disc reads as a bullet hole, so the
        # opening is smaller, ringed by the lip, and lit along the inner lower
        # lip the way a real pursed mouth is.
        w, h = 32, 26
        box = (cx - w / 2.0, TOP + 3, cx + w / 2.0, TOP + 3 + h)
        outer = (box[0] - 8, box[1] - 7, box[2] + 8, box[3] + 7)
        c.ellipse(outer, fill=lip)
        c.ellipse(box, fill=shade(lip, 0.45))
        inner = (box[0] + 4, box[1] + 3, box[2] - 4, box[3] - 3)
        c.ellipse(inner, fill=interior)
        c.arc(
            (inner[0], inner[1] + 2, inner[2], inner[3] + 4),
            20,
            160,
            fill=rgba(shade(lip, 0.72), 215),
            width=3.2,
        )
        c.ellipse(box, outline=lip_line, width=2.2)
        c.arc(outer, 25, 155, fill=rgba(lip_light, 180), width=3.0)
        c.arc(outer, 200, 340, fill=rgba(lip_dark, 110), width=2.0)
        return c.final()

    # Open shapes: C (E/I), D (A/ah), F (F/V), G (L/th/S), H (wide open).
    sizes = {
        "C": (52, 19, 0.24, 0.32),
        "D": (60, 30, 0.26, 0.38),
        "F": (52, 13, 0.30, 0.00),
        "G": (46, 17, 0.30, 0.28),
        "H": (66, 36, 0.25, 0.40),
    }
    width, height, arch_depth, tongue_spread = sizes.get(shape, (46, 18, 0.34, 0.30))
    box = opening(width, height)
    teeth_arch(box, depth=arch_depth)
    if tongue_spread:
        tongue_pad(box, spread=max(0.34, tongue_spread), rise=0.40 if shape == "H" else 0.34)
    rim(box)
    lower_lip(box, drop=3.5)
    return c.final()


ARM_POSES = {
    "left": {
        "idle": [(300, 632), (258, 820), (280, 1000), (286, 1044)],
        "wave": [(300, 632), (212, 724), (172, 522), (154, 470)],
        "point": [(300, 632), (212, 790), (126, 772), (84, 766)],
        "explain": [(300, 632), (238, 824), (286, 706), (316, 690)],
    },
    "right": {
        "idle": [(600, 632), (642, 820), (620, 1000), (614, 1044)],
        "wave": [(600, 632), (688, 724), (728, 522), (746, 470)],
        "point": [(600, 632), (688, 790), (774, 772), (816, 766)],
        "explain": [(600, 632), (662, 824), (614, 706), (584, 690)],
    },
}

# Shoulder pivots sit just inside the torso so sleeves read as part of the kurta.
SHOULDER_ANCHOR = {"left": (348, 624), "right": (552, 624)}


def draw_hand(
    c: Canvas,
    center: tuple[float, float],
    pose: str,
    side: str,
    spec: CharacterSpec,
    direction: tuple[float, float] = (0.0, 1.0),
    scale: float = 1.0,
) -> None:
    """Draw a palm-fingers-thumb hand aimed along `direction`.

    Capsules (thick round-capped lines) keep the silhouette soft at puppet
    scale and avoid the starburst look of radiating finger strokes.  ``scale``
    shrinks the whole hand for smaller (feminine / child) builds.
    """
    s = float(scale)
    cx, cy = center
    skin, outline = spec.skin, spec.skin_shadow
    dx, dy = direction
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    px, py = -dy, dx  # perpendicular
    sign = 1 if side == "right" else -1

    palm_w, palm_len = 52 * s, 38 * s
    base = (cx - dx * palm_len * 0.45, cy - dy * palm_len * 0.45)
    knuckle = (cx + dx * palm_len * 0.55, cy + dy * palm_len * 0.55)
    c.line([base, knuckle], fill=outline, width=palm_w + 10 * s)
    c.line([base, knuckle], fill=skin, width=palm_w)
    c.line(
        [
            (base[0] - px * 7 * s, base[1] - py * 7 * s),
            (knuckle[0] - px * 7 * s, knuckle[1] - py * 7 * s),
        ],
        fill=rgba(shade(skin, 1.14), 90),
        width=13 * s,
    )

    if pose == "point":
        # Index finger out, the rest curled into the palm.
        fingers = [(0.0, 2.5)]
        for offset in (-0.85, 0.85, 1.5):
            root = (knuckle[0] + px * offset * palm_w * 0.2,
                    knuckle[1] + py * offset * palm_w * 0.2)
            tip = (root[0] + dx * 13 * s + px * offset * 5 * s,
                   root[1] + dy * 13 * s + py * offset * 5 * s)
            c.line([root, tip], fill=outline, width=16 * s)
            c.line([root, tip], fill=skin, width=11 * s)
    else:
        curl = 0.55 if pose == "idle" else 0.8
        fingers = [(-1.3, curl), (-0.45, curl * 1.12), (0.45, curl * 1.12), (1.3, curl)]

    finger_len = 34 * s
    for offset, scale in fingers:
        root = (
            knuckle[0] + px * offset * palm_w * 0.19,
            knuckle[1] + py * offset * palm_w * 0.19,
        )
        tip = (
            root[0] + dx * finger_len * scale + px * offset * 4 * s,
            root[1] + dy * finger_len * scale + py * offset * 4 * s,
        )
        c.line([root, tip], fill=outline, width=17 * s)
        c.line([root, tip], fill=skin, width=12 * s)
        c.circle(tip, 6 * s, fill=skin)

    # Thumb springs from the side of the palm, angled away from the fingers.
    thumb_root = (
        base[0] + px * palm_w * 0.38 * sign + dx * 8 * s,
        base[1] + py * palm_w * 0.38 * sign + dy * 8 * s,
    )
    thumb_dir = (px * sign * 0.78 + dx * 0.55, py * sign * 0.78 + dy * 0.55)
    tnorm = math.hypot(*thumb_dir) or 1.0
    thumb_tip = (
        thumb_root[0] + thumb_dir[0] / tnorm * 32 * s,
        thumb_root[1] + thumb_dir[1] / tnorm * 32 * s,
    )
    c.line([thumb_root, thumb_tip], fill=outline, width=19 * s)
    c.line([thumb_root, thumb_tip], fill=skin, width=13 * s)
    c.circle(thumb_tip, 7 * s, fill=skin)


def draw_kurta_arm(spec: CharacterSpec, side: str, pose: str) -> Image.Image:
    c = Canvas(CHAR_W, CHAR_H, scale=2)
    _, elbow, wrist, hand = ARM_POSES[side][pose]
    # Anchoring the shoulder inside the torso silhouette keeps the sleeve merged
    # with the kurta instead of reading as a separate shoulder pad.
    shoulder = SHOULDER_ANCHOR[side]
    outline = spec.skin_shadow
    sleeve = spec.kurta
    sleeve_dark = spec.kurta_dark

    # Sleeve (upper arm)
    c.line([shoulder, elbow], fill=outline, width=78)
    c.line([shoulder, elbow], fill=sleeve, width=66)
    cap_r = 33
    c.circle(shoulder, cap_r, fill=sleeve)
    # A partial seam (not a full ring) keeps the sleeve merged with the kurta.
    c.arc(
        (shoulder[0] - cap_r, shoulder[1] - cap_r, shoulder[0] + cap_r, shoulder[1] + cap_r),
        130,
        300,
        fill=rgba(shade(sleeve, 0.72), 180),
        width=3,
    )
    c.arc(
        (shoulder[0] - cap_r, shoulder[1] - cap_r, shoulder[0] + cap_r, shoulder[1] + cap_r),
        190,
        260,
        fill=rgba(shade(sleeve, 0.86), 120),
        width=6,
    )
    # Cuff
    c.circle(elbow, 30, fill=outline)
    c.circle(elbow, 24, fill=sleeve_dark)
    # Sleeve folds
    c.line(
        [
            (shoulder[0] - 14, shoulder[1] + 34),
            (elbow[0] - 10, elbow[1] - 20),
        ],
        fill=rgba(shade(sleeve, 0.82), 120),
        width=3,
    )

    # Forearm
    c.line([elbow, wrist], fill=outline, width=54)
    c.line([elbow, wrist], fill=spec.skin, width=44)
    c.circle(elbow, 26, fill=spec.skin)
    c.circle(wrist, 23, fill=spec.skin)
    # Forearm highlight
    c.line(
        [
            (elbow[0] - 7, elbow[1] + 7),
            (wrist[0] - 7, wrist[1] - 5),
        ],
        fill=rgba(shade(spec.skin, 1.16), 100),
        width=5,
    )

    # Bangles
    if "bangles" in spec.extras:
        for offset in (-6, 6):
            c.circle((wrist[0], wrist[1] + offset), 26, outline=spec.extras["bangles"], width=5)

    # Wrist -> palm connector
    c.line([wrist, hand], fill=outline, width=48)
    c.line([wrist, hand], fill=spec.skin, width=40)
    draw_hand(
        c,
        hand,
        pose,
        side,
        spec,
        direction=(hand[0] - wrist[0], hand[1] - wrist[1]),
        scale=0.9,
    )
    return c.final()


# ---------------------------------------------------------------------------
# Saree bodies (women)
# ---------------------------------------------------------------------------
def _luma(value: str) -> float:
    r, g, b = hex_rgb(value)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _saree_palette(spec: CharacterSpec) -> tuple[str, str, str, str, str]:
    """Return (blouse, blouse_dark, saree, saree_dark, border)."""
    blouse = spec.blouse or spec.kurta
    blouse_dark = spec.blouse_dark or shade(blouse, 0.74)
    saree = spec.saree or spec.dhoti
    if _luma(saree) > 0.82 and _luma(blouse) < 0.82:
        # Legacy rigs stored a cream dhoti; the colour named in the description
        # was the kurta, which is the saree for a woman.
        saree = blouse
        blouse = "#E4668A"
        blouse_dark = shade(blouse, 0.74)
    saree_dark = spec.saree_dark or shade(saree, 0.74)
    border = spec.pallu or spec.sash or "#E8C15A"
    return blouse, blouse_dark, saree, saree_dark, border


def _female_outfit(spec: CharacterSpec) -> str:
    if spec.outfit:
        return spec.outfit
    if spec.gender == "female":
        return "lehenga" if str(spec.age).lower() == "child" else "saree"
    return "kurta"


def draw_saree_body(spec: CharacterSpec) -> Image.Image:
    """A woman in a blouse + draped saree, matching the flat-vector reference.

    Keeps the rig geometry (neck at y=446, feet at y~1330) so every pose and
    the existing head layers still line up.  Younger/middle women are slim with
    a bare midriff; elders are plumper and drape the saree a little higher.
    """
    c = Canvas(CHAR_W, CHAR_H, scale=2)
    skin, skin_sh = spec.skin, spec.skin_shadow
    blouse, blouse_dark, saree, saree_dark, border = _saree_palette(spec)
    age = str(spec.age).lower()
    elder = age == "elder"
    child = age == "child"
    plump = 1.0
    if elder:
        plump = 1.20
    elif age == "middle":
        plump = 1.08
    elif child:
        plump = 0.90

    def sx(x: float) -> float:
        return 450 + (x - 450) * plump

    # Neck (short and broad so the head sits on the shoulders)
    c.rounded_rect((374, 446, 526, 600), 38, fill=skin, outline=skin_sh, width=3)
    c.ellipse((374, 446, 526, 512), fill=rgba(skin_sh, 55))

    # Blouse: fitted torso with a modest round neckline.
    torso = [
        (sx(306), 640),
        (sx(372), 584),
        (sx(528), 584),
        (sx(594), 640),
        (sx(586), 748),
        (sx(570), 822),
        (sx(548), 846),
        (sx(352), 846),
        (sx(330), 822),
        (sx(314), 748),
    ]
    c.polygon(torso, fill=blouse, outline=blouse_dark, width=4)
    # Side shading keeps the flat blouse from reading as a slab.
    c.polygon(
        [(sx(306), 640), (sx(348), 706), (sx(352), 846), (sx(330), 822), (sx(314), 748)],
        fill=rgba(shade(blouse, 0.88), 90),
    )
    c.polygon(
        [(sx(594), 640), (sx(552), 706), (sx(548), 846), (sx(570), 822), (sx(586), 748)],
        fill=rgba(shade(blouse, 1.10), 60),
    )

    # Neckline: a deep U scoop cut into the blouse, not a patch on top of it.
    c.polygon(
        [(414, 584), (486, 584), (482, 642), (450, 672), (418, 642)],
        fill=skin,
        outline=skin_sh,
        width=3,
    )
    c.arc((414, 584, 486, 672), 0, 180, fill=blouse_dark, width=5)
    c.arc((418, 590, 482, 664), 0, 180, fill=rgba(shade(blouse, 1.22), 160), width=2)

    # A small pendant resting in the scoop; a full chain reads as a wire ring.
    c.polygon(
        [(450, 656), (457, 670), (450, 682), (443, 670)],
        fill="#E8C15A",
        outline="#A97A1E",
        width=1,
    )

    # Blouse hem
    c.line([(sx(352), 842), (sx(548), 842)], fill=rgba(blouse_dark, 220), width=4)

    # Bare midriff (adults only)
    if not child:
        c.polygon(
            [(sx(352), 842), (sx(548), 842), (sx(558), 910), (sx(342), 910)],
            fill=skin,
            outline=skin_sh,
            width=2,
        )
        c.polygon(
            [(sx(352), 842), (sx(384), 852), (sx(374), 910), (sx(342), 910)],
            fill=rgba(skin_sh, 45),
        )
        c.polygon(
            [(sx(548), 842), (sx(516), 852), (sx(526), 910), (sx(558), 910)],
            fill=rgba(skin_sh, 45),
        )
        # Navel
        c.ellipse((444, 866, 456, 884), fill=rgba(skin_sh, 120))
        c.arc((440, 860, 460, 886), 200, 340, fill=rgba(skin_sh, 90), width=2)
    else:
        # A little girl's kurti covers the waist.
        c.polygon(
            [(sx(352), 842), (sx(548), 842), (sx(558), 910), (sx(342), 910)],
            fill=blouse,
            outline=blouse_dark,
            width=3,
        )

    waist_y = 910
    # The saree is floor-length: the hem meets the ground and hides the feet,
    # exactly like the reference.  A little girl's lehenga stops at the ankle.
    hem_y = 1302 if child else 1328

    # Skirt / saree lower drape: a straight column, like the reference.
    skirt = [
        (sx(342), waist_y),
        (sx(558), waist_y),
        (sx(590), 1010),
        (sx(596), 1130),
        (sx(578), hem_y),
        (sx(322), hem_y),
        (sx(304), 1130),
        (sx(310), 1010),
    ]
    c.polygon(skirt, fill=saree, outline=saree_dark, width=4)
    # Side folds
    c.polygon(
        [(sx(342), waist_y), (sx(366), 960), (sx(330), 1130), (sx(322), hem_y), (sx(304), 1130), (sx(310), 1010)],
        fill=rgba(shade(saree, 0.86), 80),
    )
    c.polygon(
        [(sx(558), waist_y), (sx(534), 960), (sx(568), 1130), (sx(578), hem_y), (sx(596), 1130), (sx(590), 1010)],
        fill=rgba(shade(saree, 1.12), 70),
    )

    # Waist wrap
    c.polygon(
        [(sx(340), 906), (sx(560), 906), (sx(566), 930), (sx(334), 930)],
        fill=shade(saree, 1.06),
        outline=saree_dark,
        width=2,
    )
    c.line([(sx(336), 926), (sx(564), 926)], fill=border, width=4)

    # Front pleat fan
    c.polygon(
        [(sx(404), 930), (sx(496), 930), (sx(540), hem_y), (sx(360), hem_y)],
        fill=shade(saree, 1.04),
        outline=rgba(saree_dark, 150),
        width=2,
    )
    for i in range(7):
        t = i / 6
        x_top = sx(404) + (sx(496) - sx(404)) * t
        x_bot = sx(360) + (sx(540) - sx(360)) * t
        c.line(
            [(x_top, 936), (x_bot, hem_y - 4)],
            fill=rgba(saree_dark if i % 2 else shade(saree, 1.18), 120),
            width=2,
        )

    # Diagonal wrap line across the skirt
    c.line([(sx(560), 932), (sx(340), hem_y - 8)], fill=rgba(shade(saree, 1.16), 70), width=3)

    # Hem border
    c.polygon(
        [(sx(322), hem_y - 28), (sx(578), hem_y - 28), (sx(578), hem_y), (sx(322), hem_y)],
        fill=border,
        outline=shade(border, 0.78),
        width=2,
    )
    c.line([(sx(324), hem_y - 24), (sx(576), hem_y - 24)], fill=rgba("#FFFFFF", 70), width=2)

    # Feet: only the little girl's lehenga is short enough to show them.
    if child:
        for x0 in (sx(356), sx(474)):
            c.ellipse((x0, 1314, x0 + 78, 1344), fill="#6B4A2F", outline="#4A2E1A", width=2)
            c.ellipse((x0 + 4, 1298, x0 + 70, 1338), fill=skin, outline=skin_sh, width=2)
            for k in range(3):
                c.circle((x0 + 14 + k * 13, 1324 + (k % 2) * 2), 5, fill=skin, outline=skin_sh, width=1)
            c.line([(x0 + 8, 1306), (x0 + 64, 1306)], fill=rgba(border, 210), width=3)

    # Pallu: over her right shoulder, diagonally across the chest to the left
    # hip, then falling over the skirt.  The free edge carries the dotted
    # border, which is what makes the outfit read as a saree at a glance.
    if not child:
        chest = [
            (sx(296), 708),
            (sx(328), 636),
            (sx(402), 610),
            (sx(470), 706),
            (sx(552), 812),
            (sx(606), 900),
            (sx(470), 908),
            (sx(332), 756),
        ]
        c.polygon(chest, fill=saree)
        edge = [(sx(402), 610), (sx(470), 706), (sx(552), 812), (sx(606), 900)]
        c.line(edge, fill=saree_dark, width=4)
        # Soft fold highlight down the middle of the drape.
        c.polygon(
            [(sx(330), 660), (sx(404), 618), (sx(470), 724), (sx(396), 776)],
            fill=rgba(shade(saree, 1.14), 60),
        )
        # Dotted border on the free (leading) edge.
        dots = []
        for a, b in zip(edge, edge[1:]):
            for k in range(4):
                t = k / 4
                dots.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        dots.append(edge[-1])
        for i, (x, y) in enumerate(dots):
            dot = border if i % 2 else spec.accent
            c.circle((x, y), 4.5, fill=dot, outline=shade(dot, 0.75), width=1)
        # Lower drape over the skirt, ending mid-thigh.
        lower = [
            (sx(470), 906),
            (sx(606), 900),
            (sx(614), 1016),
            (sx(598), 1140),
            (sx(524), 1144),
            (sx(494), 1018),
        ]
        c.polygon(lower, fill=shade(saree, 1.06), outline=saree_dark, width=3)
        c.line([(sx(608), 1000), (sx(592), 1136)], fill=border, width=5)
        for i in range(6):
            t = i / 5
            dot = border if i % 2 else spec.accent
            c.circle(
                (sx(608) - 12 * t, 1004 + 128 * t),
                4,
                fill=dot,
                outline=shade(dot, 0.75),
                width=1,
            )
        c.line([(sx(500), 1010), (sx(546), 1136)], fill=rgba(shade(saree, 1.2), 80), width=3)

    return c.final()


def draw_hair(spec: CharacterSpec) -> Image.Image | None:
    """Long hair as a separate overlay (drawn in front of the arms)."""
    style = spec.hair_style or ("long" if str(spec.age).lower() in {"young", "middle"} else "")
    if spec.gender != "female" or style != "long":
        return None
    c = Canvas(CHAR_W, CHAR_H, scale=2)
    hair = spec.hair or "#24160F"
    hsh = shade(hair, 0.68)
    # A single lock over her right shoulder, wide at the shoulder and tapering
    # to the waist, like the reference.  It hides the shoulder seam, so keep it
    # in front of the sleeve but beside the neckline.
    lock = [
        (302, 404),
        (344, 428),
        (354, 560),
        (358, 700),
        (350, 820),
        (334, 918),
        (316, 944),
        (302, 920),
        (296, 820),
        (294, 700),
        (296, 570),
    ]
    c.polygon(lock, fill=hair, outline=hsh, width=3)
    for x0, x1 in ((300, 318), (314, 334), (328, 350)):
        c.line([(x0, 520), (x1, 908)], fill=rgba(shade(hair, 1.35), 90), width=2)
    c.arc((290, 520, 366, 940), 250, 290, fill=rgba(shade(hair, 1.25), 70), width=3)
    return c.final()


def draw_saree_arm(spec: CharacterSpec, side: str, pose: str) -> Image.Image:
    """Short blouse sleeve, bare forearm, bangles and a smaller hand."""
    c = Canvas(CHAR_W, CHAR_H, scale=2)
    _, elbow, wrist, hand = ARM_POSES[side][pose]
    shoulder = (344, 626) if side == "left" else (556, 626)
    skin, skin_sh = spec.skin, spec.skin_shadow
    blouse, blouse_dark, _, _, _ = _saree_palette(spec)
    elder = str(spec.age).lower() == "elder"
    plump = 1.10 if elder else 1.0
    up_w = 54 * plump
    fore_w = 42 * plump

    # Bare upper arm
    c.line([shoulder, elbow], fill=skin_sh, width=up_w + 10)
    c.line([shoulder, elbow], fill=skin, width=up_w)

    # Elbow-length sleeve like the reference.
    t = 0.70
    cuff = (
        shoulder[0] + (elbow[0] - shoulder[0]) * t,
        shoulder[1] + (elbow[1] - shoulder[1]) * t,
    )
    c.line([shoulder, cuff], fill=blouse_dark, width=up_w + 20)
    c.line([shoulder, cuff], fill=blouse, width=up_w + 12)
    cap_r = (up_w + 12) / 2
    c.circle(shoulder, cap_r, fill=blouse)
    dx, dy = elbow[0] - shoulder[0], elbow[1] - shoulder[1]
    norm = math.hypot(dx, dy) or 1.0
    px, py = -dy / norm, dx / norm
    half = (up_w + 12) / 2
    c.line(
        [(cuff[0] - px * half, cuff[1] - py * half), (cuff[0] + px * half, cuff[1] + py * half)],
        fill=blouse_dark,
        width=5,
    )
    c.line(
        [
            (shoulder[0] - px * half * 0.4, shoulder[1] - py * half * 0.4),
            (cuff[0] - px * half * 0.35, cuff[1] - py * half * 0.35),
        ],
        fill=rgba(shade(blouse, 0.78), 110),
        width=3,
    )

    # Forearm
    c.line([elbow, wrist], fill=skin_sh, width=fore_w + 9)
    c.line([elbow, wrist], fill=skin, width=fore_w)
    c.circle(elbow, fore_w / 2, fill=skin)
    c.circle(wrist, fore_w / 2, fill=skin)
    c.line(
        [
            (elbow[0] - px * 5, elbow[1] - py * 5),
            (wrist[0] - px * 4, wrist[1] - py * 4),
        ],
        fill=rgba(shade(skin, 1.16), 100),
        width=6,
    )

    # Bangles
    dx2, dy2 = wrist[0] - elbow[0], wrist[1] - elbow[1]
    norm2 = math.hypot(dx2, dy2) or 1.0
    px2, py2 = -dy2 / norm2, dx2 / norm2
    for tt in (0.78, 0.86, 0.94):
        bx = elbow[0] + dx2 * tt
        by = elbow[1] + dy2 * tt
        half_b = fore_w / 2 + 3
        c.line(
            [(bx - px2 * half_b, by - py2 * half_b), (bx + px2 * half_b, by + py2 * half_b)],
            fill="#E8C15A",
            width=4,
        )

    # Wrist -> palm
    c.line([wrist, hand], fill=skin_sh, width=fore_w + 4)
    c.line([wrist, hand], fill=skin, width=fore_w - 4)
    draw_hand(
        c,
        hand,
        pose,
        side,
        spec,
        direction=(hand[0] - wrist[0], hand[1] - wrist[1]),
        scale=0.82,
    )
    return c.final()


def draw_body(spec: CharacterSpec) -> Image.Image:
    if _female_outfit(spec) in {"saree", "lehenga"}:
        return draw_saree_body(spec)
    return draw_kurta_body(spec)


def draw_arm(spec: CharacterSpec, side: str, pose: str) -> Image.Image:
    if _female_outfit(spec) in {"saree", "lehenga"}:
        return draw_saree_arm(spec, side, pose)
    return draw_kurta_arm(spec, side, pose)


def draw_kurta_body(spec: CharacterSpec) -> Image.Image:
    c = Canvas(CHAR_W, CHAR_H, scale=2)
    skin, skin_sh = spec.skin, spec.skin_shadow
    kurta, kurta_dark = spec.kurta, spec.kurta_dark
    dhoti, dhoti_dark = spec.dhoti, spec.dhoti_dark

    # Neck
    c.rounded_rect((382, 446, 518, 606), 34, fill=skin, outline=skin_sh, width=3)
    c.ellipse((382, 446, 518, 520), fill=rgba(skin_sh, 55))
    c.arc((382, 470, 518, 620), 200, 340, fill=rgba(skin_sh, 45), width=6)

    # Torso / kurta (natural sloped shoulders, not a wide slab)
    torso = [
        (336, 606),
        (378, 588),
        (522, 588),
        (564, 606),
        (588, 760),
        (582, 900),
        (570, 1012),
        (552, 1078),
        (348, 1078),
        (330, 1012),
        (318, 900),
        (312, 760),
    ]
    c.polygon(torso, fill=kurta, outline=kurta_dark, width=4)
    # Armhole shading lives in the arm layer now: a translucent ellipse here
    # bled past the silhouette and showed up as a pale disc on the background.

    # Collar / V-neck
    c.polygon([(416, 594), (484, 594), (450, 700)], fill=skin_sh)
    c.polygon(
        [(398, 590), (436, 600), (452, 700), (420, 684)],
        fill=shade(kurta, 0.92),
        outline=kurta_dark,
        width=2,
    )
    c.polygon(
        [(502, 590), (464, 600), (448, 700), (480, 684)],
        fill=shade(kurta, 0.92),
        outline=kurta_dark,
        width=2,
    )
    # Necklace
    c.arc((414, 570, 486, 624), 200, 340, fill="#E8C15A", width=4)
    c.circle((450, 620), 5, fill="#E8C15A", outline="#A97A1E", width=1)

    # Buttons
    for y in (742, 800, 858):
        c.circle((450, y), 6, fill=spec.accent, outline=shade(spec.accent, 0.7), width=1)

    # Waist sash
    c.polygon(
        [(318, 880), (582, 880), (590, 950), (310, 950)],
        fill=spec.sash,
        outline=shade(spec.sash, 0.72),
        width=3,
    )
    for i in range(4):
        y = 892 + i * 14
        c.line([(322, y), (578, y + 4)], fill=rgba(shade(spec.sash, 1.18), 120), width=2)
    # Sash knot / hanging end
    c.polygon(
        [(568, 900), (606, 918), (594, 1010), (566, 986)],
        fill=spec.sash,
        outline=shade(spec.sash, 0.72),
        width=2,
    )

    # Dhoti / legs
    left_leg = [
        (336, 946),
        (444, 946),
        (452, 1238),
        (430, 1308),
        (326, 1292),
        (312, 1120),
    ]
    right_leg = _mirror(left_leg, 450)
    c.polygon(left_leg, fill=dhoti, outline=dhoti_dark, width=4)
    c.polygon(right_leg, fill=dhoti, outline=dhoti_dark, width=4)
    # Central pleat
    c.polygon(
        [(420, 946), (480, 946), (496, 1240), (450, 1300), (404, 1240)],
        fill=shade(dhoti, 0.98),
        outline=dhoti_dark,
        width=2,
    )
    # Dhoti folds
    for x0, x1 in [(356, 340), (392, 378), (508, 522), (544, 560)]:
        c.line([(x0, 980), (x1, 1240)], fill=rgba(dhoti_dark, 110), width=3)
    c.line([(450, 960), (450, 1280)], fill=rgba(dhoti_dark, 120), width=2)

    # Feet / shoes
    for x0 in (320, 448):
        c.ellipse((x0, 1268, x0 + 132, 1338), fill=spec.shoe, outline=shade(spec.shoe, 0.65), width=3)
        c.ellipse((x0 + 12, 1282, x0 + 108, 1316), fill=rgba(shade(spec.shoe, 1.18), 110))
        c.arc((x0 + 16, 1288, x0 + 116, 1330), 200, 340, fill=rgba("#000000", 60), width=3)

    # Elder shawl
    if "shawl" in spec.extras:
        shawl = spec.extras["shawl"]
        shawl_dark = spec.extras["shawl_dark"]
        # A narrow stole draped over the left shoulder; a wide polygon here
        # reads as a bib and hides the kurta.
        c.polygon(
            [
                (316, 602),
                (378, 594),
                (404, 664),
                (388, 752),
                (400, 878),
                (362, 886),
                (342, 820),
                (346, 718),
                (328, 652),
            ],
            fill=shawl,
            outline=shawl_dark,
            width=3,
        )
        for i in range(4):
            x = 364 + i * 11
            c.line([(x, 882), (x + 3, 910)], fill=rgba(shawl_dark, 150), width=3)
        c.line([(340, 620), (368, 858)], fill=rgba(shawl_dark, 90), width=3)
        c.line([(366, 612), (386, 856)], fill=rgba(shawl_dark, 55), width=2)

    # Kurta folds
    for x0, x1 in [(360, 340), (400, 388), (500, 512), (540, 560)]:
        c.line([(x0, 700), (x1, 860)], fill=rgba(kurta_dark, 80), width=3)

    return c.final()


def build_character(spec: CharacterSpec, out_dir: Path, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rig_path = out_dir / "rig.json"
    expected = [out_dir / "body.png", out_dir / "head.png", out_dir / "eyes_open.png"]
    if rig_path.exists() and all(p.exists() for p in expected) and not force:
        return rig_path

    logger = get_logger()
    logger.info("Generating character: %s", spec.name)
    body = draw_body(spec)
    body.save(out_dir / "body.png", compress_level=6)
    head = draw_head(spec)
    head.save(out_dir / "head.png", compress_level=6)
    draw_eyes(spec, False).save(out_dir / "eyes_open.png", compress_level=6)
    draw_eyes(spec, True).save(out_dir / "eyes_closed.png", compress_level=6)
    for shape in MOUTH_SHAPES:
        draw_mouth(spec, shape).save(out_dir / f"mouth_{shape}.png", compress_level=6)
    for side in ("left", "right"):
        for pose in ("idle", "wave", "point", "explain"):
            draw_arm(spec, side, pose).save(
                out_dir / f"arm_{side}_{pose}.png", compress_level=6
            )
    hair = draw_hair(spec)
    if hair is not None:
        hair.save(out_dir / "hair.png", compress_level=6)

    # Children need child proportions.  The body art is shared, so the cheapest
    # honest fix is a larger head: the animator already shrinks the whole figure
    # for a child, and a bigger head sells the age.
    head_size = HEAD_SIZE
    head_anchor = list(HEAD_ANCHOR)
    if spec.gender == "female" and str(getattr(spec, "age", "")).lower() != "child":
        # Women read better with the chin closer to the collar.
        head_anchor[1] = HEAD_ANCHOR[1] + 40
    if str(getattr(spec, "age", "")).lower() == "child":
        head_size = int(round(HEAD_SIZE * 1.16))
        head_anchor = [
            CENTER_X - head_size // 2,
            (HEAD_ANCHOR[1] + HEAD_SIZE) - head_size,
        ]
        layers = ["head.png", "eyes_open.png", "eyes_closed.png"] + [
            f"mouth_{shape}.png" for shape in MOUTH_SHAPES
        ]
        for layer in layers:
            path = out_dir / layer
            with Image.open(path) as image:
                resized = image.resize(
                    (head_size, head_size), Image.Resampling.LANCZOS
                )
            resized.save(path, compress_level=6)

    rig = {
        "name": spec.name,
        "display_name": spec.display_name,
        "display_hi": spec.display_hi,
        "canvas": [CHAR_W, CHAR_H],
        "head_anchor": head_anchor,
        "head_size": [head_size, head_size],
        "center_x": CENTER_X,
        "foot_y": FOOT_Y,
        "visible_top": VISIBLE_TOP,
        "body": "body.png",
        "head": "head.png",
        "eyes": {"open": "eyes_open.png", "closed": "eyes_closed.png"},
        "mouths": {shape: f"mouth_{shape}.png" for shape in MOUTH_SHAPES},
        "arms": {
            side: {pose: f"arm_{side}_{pose}.png" for pose in ("idle", "wave", "point", "explain")}
            for side in ("left", "right")
        },
        "voice": {
            "en": spec.voice_en,
            "hi": spec.voice_hi,
            "speed": spec.speed,
            "pitch": spec.pitch,
        },
        "accent": spec.accent,
        "palette": {
            "skin": spec.skin,
            "kurta": spec.kurta,
            "dhoti": spec.dhoti,
            "turban": spec.turban,
        },
    }
    if hair is not None:
        rig["hair"] = "hair.png"
    rig["gender"] = spec.gender
    rig["age"] = spec.age
    outfit = _female_outfit(spec)
    if outfit != "kurta":
        blouse, _, saree, _, pallu = _saree_palette(spec)
        rig["outfit"] = outfit
        rig["hair_style"] = spec.hair_style or (
            "bun" if str(spec.age).lower() == "elder" else "long"
        )
        rig["palette"].update({"saree": saree, "blouse": blouse, "pallu": pallu})
    save_json(rig_path, rig)
    return rig_path


# ---------------------------------------------------------------------------
# Background drawing
# ---------------------------------------------------------------------------
def draw_bush(c: Canvas, x: float, y: float, scale: float, color: str = "#4F8A4B") -> None:
    for dx, dy, r in [(-30, -10, 38), (0, -24, 46), (32, -8, 34), (8, 0, 36)]:
        c.circle((x + dx * scale, y + dy * scale), r * scale, fill=rgba(shade(color, 0.82), 240))
    for dx, dy, r in [(-28, -16, 24), (2, -30, 30), (30, -14, 22)]:
        c.circle((x + dx * scale, y + dy * scale), r * scale, fill=rgba(color, 230))
    for dx, dy, r in [(-20, -26, 10), (6, -36, 12)]:
        c.circle((x + dx * scale, y + dy * scale), r * scale, fill=rgba(shade(color, 1.2), 150))


def draw_mango_tree(c: Canvas, x: float, ground_y: float, scale: float) -> None:
    c.soft_shadow(
        (x - 150 * scale, ground_y - 10 * scale, x + 150 * scale, ground_y + 26 * scale),
        alpha=70,
        blur=14,
    )
    c.polygon(
        [
            (x - 26 * scale, ground_y + 6 * scale),
            (x + 26 * scale, ground_y + 6 * scale),
            (x + 14 * scale, ground_y - 230 * scale),
            (x - 14 * scale, ground_y - 230 * scale),
        ],
        fill="#6B4328",
        outline="#4A2C18",
        width=3,
    )
    clusters = [(-70, -260, 78), (0, -310, 92), (72, -256, 76), (-30, -210, 68), (44, -210, 66)]
    for dx, dy, r in clusters:
        c.circle((x + dx * scale, ground_y + dy * scale), r * scale, fill=rgba("#2F5D3A", 245))
    for dx, dy, r in clusters:
        c.circle(
            (x + (dx - 10) * scale, ground_y + (dy - 12) * scale),
            r * 0.82 * scale,
            fill=rgba("#3F7A45", 240),
        )
        c.circle(
            (x + (dx - 22) * scale, ground_y + (dy - 26) * scale),
            r * 0.38 * scale,
            fill=rgba("#5E9B55", 160),
        )


def draw_cart(c: Canvas, x: float, y: float, scale: float) -> None:
    c.soft_shadow((x - 120 * scale, y - 8 * scale, x + 120 * scale, y + 20 * scale), alpha=60, blur=10)
    c.rounded_rect(
        (x - 90 * scale, y - 66 * scale, x + 70 * scale, y - 14 * scale),
        10 * scale,
        fill="#B97B45",
        outline="#7A4A2A",
        width=3,
    )
    c.line([(x - 88 * scale, y - 40 * scale), (x + 68 * scale, y - 40 * scale)], fill=rgba("#7A4A2A", 120), width=3)
    for dx in (-56, 44):
        c.circle((x + dx * scale, y - 4 * scale), 30 * scale, fill="#6B4328", outline="#3E2616", width=4)
        c.circle((x + dx * scale, y - 4 * scale), 10 * scale, fill="#B97B45")
        for k in range(6):
            a = math.tau * k / 6
            c.line(
                [
                    (x + dx * scale, y - 4 * scale),
                    (x + dx * scale + math.cos(a) * 28 * scale, y - 4 * scale + math.sin(a) * 28 * scale),
                ],
                fill=rgba("#3E2616", 160),
                width=2,
            )
    c.line([(x + 70 * scale, y - 48 * scale), (x + 150 * scale, y - 70 * scale)], fill="#6B4328", width=6 * scale)


def draw_chicken(c: Canvas, x: float, y: float, scale: float) -> None:
    c.ellipse((x - 14 * scale, y - 18 * scale, x + 14 * scale, y + 4 * scale), fill="#F7F3E8", outline="#C9BFA8", width=2)
    c.circle((x + 12 * scale, y - 22 * scale), 9 * scale, fill="#F7F3E8", outline="#C9BFA8", width=2)
    c.polygon([(x + 20 * scale, y - 23 * scale), (x + 28 * scale, y - 20 * scale), (x + 20 * scale, y - 17 * scale)], fill="#E8A33D")
    c.circle((x + 14 * scale, y - 24 * scale), 1.8 * scale, fill="#24160F")
    c.line([(x - 2 * scale, y + 4 * scale), (x - 2 * scale, y + 12 * scale)], fill="#C9A227", width=2 * scale)
    c.line([(x + 4 * scale, y + 4 * scale), (x + 4 * scale, y + 12 * scale)], fill="#C9A227", width=2 * scale)


def build_banyan_background(out_dir: Path, force: bool = False) -> None:
    bg_path = out_dir / "village_banyan_tree.png"
    fg_path = out_dir / "village_banyan_tree_fg.png"
    if bg_path.exists() and fg_path.exists() and not force:
        return
    logger = get_logger()
    logger.info("Painting background: village_banyan_tree")
    W, H = 1920, 1080
    c = Canvas(W, H, scale=2)
    c.gradient_rect((0, 0, W, H), "#79C3E8", "#FFE2B8")

    # Sun and clouds
    draw_sun(c, 330, 190, 78)
    draw_cloud(c, 640, 180, 240, 100)
    draw_cloud(c, 1240, 130, 300, 120)
    draw_cloud(c, 1660, 250, 210, 90)

    # Birds
    for x, y, s in [(760, 260, 1.0), (820, 230, 0.8), (900, 280, 0.9), (1480, 200, 0.8)]:
        draw_bird(c, x, y, s)

    # Hills
    draw_hills(c, 590, color="#7FA37A", outline="#5E7F5B", seed=9, layers=3)

    # Ground
    c.gradient_rect((0, 560, W, H), "#A8C97F", "#5F8F49")
    c.polygon(
        [(0, 700), (300, 650), (640, 690), (980, 640), (1320, 690), (1680, 650), (1920, 690), (1920, 820), (0, 820)],
        fill=rgba("#8FB86A", 180),
    )
    draw_field_rows(c, 700, 980, color_a="#7FB069", color_b="#A8C97F", seed=5)

    # Path
    draw_path(c, [(1040, 1080), (1080, 960), (1140, 872), (1220, 820), (1340, 792), (1460, 776)], 92)

    # Distant huts
    draw_hut(c, 340, 792, 0.86, wall="#D9A066", wall_dark="#B97B45", roof="#B65A3A", roof_dark="#8E3F28")
    draw_hut(c, 690, 770, 0.68, wall="#D9B07A", wall_dark="#B98B57", roof="#A9542F", roof_dark="#7A3A20", flip=True)

    # Well
    draw_well(c, 1010, 808, 0.82)

    # Banyan tree
    draw_banyan_tree(c, 1700, 950, 0.86)

    # Bushes and foreground vegetation
    for x, y, s in [(120, 880, 1.0), (250, 930, 0.8), (600, 860, 0.7), (1180, 870, 0.8), (1780, 920, 1.1)]:
        draw_bush(c, x, y, s)
    for x, y, s in [(80, 1010, 1.2), (240, 1040, 0.9), (520, 1020, 1.0), (1080, 1040, 0.8), (1400, 1010, 1.1), (1800, 1030, 1.0)]:
        draw_grass_tuft(c, x, y, s)
    for x, y, s, col in [(160, 1018, 1.1, "#F2A6B8"), (300, 1048, 0.8, "#F2C14E"), (560, 1032, 0.9, "#E86A6A"), (1320, 1038, 0.9, "#F2A6B8"), (1740, 1044, 1.0, "#F2C14E")]:
        draw_flower(c, x, y, s, petal=col)

    # Warm light wash (soft gradient, no hard edge)
    haze = np.linspace(24, 0, 380, dtype=np.float32)[:, None]
    overlay = np.zeros((380, W, 4), dtype=np.uint8)
    overlay[..., 0], overlay[..., 1], overlay[..., 2] = 255, 242, 208
    overlay[..., 3] = haze.astype(np.uint8)
    c.image.alpha_composite(Image.fromarray(overlay, "RGBA"), (0, 0))
    image = add_grain(c.final(), strength=6, seed=12)
    image.save(bg_path, compress_level=6)

    # Foreground parallax layer
    fg = Canvas(W, H, scale=2)
    for x, y, s in [(60, 1088, 1.6), (220, 1090, 1.3), (430, 1092, 1.5), (700, 1088, 1.2), (980, 1092, 1.4), (1260, 1088, 1.3), (1530, 1092, 1.5), (1800, 1090, 1.4)]:
        draw_grass_tuft(fg, x, y, s, color="#3F7A3C", dark="#27532A")
    for x, y, s, col in [(140, 1076, 1.3, "#E86A6A"), (540, 1080, 1.1, "#F2C14E"), (1140, 1078, 1.2, "#F2A6B8"), (1660, 1080, 1.1, "#F2C14E")]:
        draw_flower(fg, x, y, s, petal=col)
    fg.save(fg_path, compress_level=6)


def build_huts_background(out_dir: Path, force: bool = False) -> None:
    bg_path = out_dir / "village_huts_day.png"
    fg_path = out_dir / "village_huts_day_fg.png"
    if bg_path.exists() and fg_path.exists() and not force:
        return
    logger = get_logger()
    logger.info("Painting background: village_huts_day")
    W, H = 1920, 1080
    c = Canvas(W, H, scale=2)
    c.gradient_rect((0, 0, W, H), "#6EC6F0", "#E6F6FF")

    draw_sun(c, 1610, 170, 74)
    draw_cloud(c, 310, 190, 250, 100)
    draw_cloud(c, 900, 130, 320, 120)
    draw_cloud(c, 1420, 290, 220, 90)
    for x, y, s in [(560, 250, 0.9), (620, 220, 0.7), (1180, 190, 0.8)]:
        draw_bird(c, x, y, s)

    draw_hills(c, 600, color="#8DB38A", outline="#6B9168", seed=14, layers=2)

    c.gradient_rect((0, 580, W, H), "#B7D98A", "#6B9A4E")
    c.polygon(
        [(0, 690), (260, 650), (560, 690), (900, 640), (1260, 690), (1600, 650), (1920, 690), (1920, 840), (0, 840)],
        fill=rgba("#9CC476", 170),
    )
    draw_field_rows(c, 700, 1010, color_a="#7FB069", color_b="#A8C97F", seed=21)

    # Path
    draw_path(c, [(880, 1080), (930, 960), (980, 880), (1000, 810)], 110)

    # Mango trees
    draw_mango_tree(c, 110, 800, 0.86)
    draw_mango_tree(c, 1830, 812, 0.80)

    # Huts (mid-ground, kept small enough to sit behind the cast)
    draw_hut(c, 340, 812, 0.74, wall="#D9A066", wall_dark="#B97B45", roof="#B65A3A", roof_dark="#8E3F28", accent="#F2C14E")
    draw_hut(c, 900, 826, 0.80, wall="#D9B07A", wall_dark="#B98B57", roof="#A9542F", roof_dark="#7A3A20", accent="#4FB3A9", flip=True)
    draw_hut(c, 1520, 806, 0.68, wall="#C98B5A", wall_dark="#A66A3A", roof="#8E4B35", roof_dark="#6B3424", accent="#E8A33D")

    # Well and cart
    draw_well(c, 640, 872, 0.58)
    draw_cart(c, 170, 930, 0.60)

    # Chickens on the path (kept in the clear corridor between the cast)
    for x, y, s in [(900, 1000, 0.8), (950, 1016, 0.7), (1005, 1002, 0.75)]:
        draw_chicken(c, x, y, s)

    # Bushes / flowers
    for x, y, s in [(220, 940, 0.9), (1380, 920, 0.8), (1740, 980, 1.0)]:
        draw_bush(c, x, y, s)
    for x, y, s in [(80, 1030, 1.1), (400, 1040, 0.9), (720, 1030, 1.0), (1000, 1040, 0.9), (1460, 1030, 1.0), (1780, 1040, 1.1)]:
        draw_grass_tuft(c, x, y, s)
    for x, y, s, col in [(260, 1036, 1.0, "#F2A6B8"), (620, 1044, 0.9, "#F2C14E"), (1240, 1038, 1.0, "#E86A6A"), (1600, 1044, 0.9, "#F2A6B8")]:
        draw_flower(c, x, y, s, petal=col)

    # Soft sky wash (gradient to transparent so there is no seam)
    haze = np.linspace(20, 0, 300, dtype=np.float32)[:, None]
    overlay = np.zeros((300, W, 4), dtype=np.uint8)
    overlay[..., 0], overlay[..., 1], overlay[..., 2] = 255, 255, 255
    overlay[..., 3] = haze.astype(np.uint8)
    c.image.alpha_composite(Image.fromarray(overlay, "RGBA"), (0, 0))
    image = add_grain(c.final(), strength=5, seed=22)
    image.save(bg_path, compress_level=6)

    fg = Canvas(W, H, scale=2)
    for x, y, s in [(40, 1090, 1.5), (260, 1088, 1.3), (500, 1092, 1.4), (760, 1088, 1.2), (1040, 1092, 1.5), (1320, 1088, 1.3), (1580, 1092, 1.4), (1840, 1090, 1.5)]:
        draw_grass_tuft(fg, x, y, s, color="#3F7A3C", dark="#27532A")
    for x, y, s, col in [(180, 1078, 1.2, "#F2C14E"), (660, 1080, 1.1, "#F2A6B8"), (1180, 1078, 1.2, "#E86A6A"), (1500, 1080, 1.1, "#F2C14E")]:
        draw_flower(fg, x, y, s, petal=col)
    fg.save(fg_path, compress_level=6)


# ---------------------------------------------------------------------------
# Audio synthesis
# ---------------------------------------------------------------------------
def _add_signal(mix: np.ndarray, start: float, signal: np.ndarray, sr: int, gain: float, pan: float = 0.0) -> None:
    start_idx = int(start * sr)
    if start_idx >= len(mix) or len(signal) == 0:
        return
    end_idx = min(len(mix), start_idx + len(signal))
    chunk = signal[: end_idx - start_idx] * gain
    left = math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    right = math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    mix[start_idx:end_idx, 0] += chunk * left
    mix[start_idx:end_idx, 1] += chunk * right


def _pluck(freq: float, duration: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    env = np.exp(-t * 3.2)
    tone = np.zeros(n)
    for k in range(1, 7):
        tone += (1.0 / k) * np.sin(2 * math.pi * freq * k * t + rng.uniform(0, math.tau))
    noise = rng.normal(0, 1, n) * np.exp(-t * 70) * 0.5
    return (tone * 0.6 + noise) * env


def _bell(freq: float, duration: float, sr: int) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    env = np.exp(-t * 5.0)
    return (
        np.sin(2 * math.pi * freq * t) * 0.6
        + np.sin(2 * math.pi * freq * 2.01 * t) * 0.25
        + np.sin(2 * math.pi * freq * 3.02 * t) * 0.12
    ) * env


BGM_MOOD_PRESETS = {
    "morning": {
        "scale": [261.63, 293.66, 329.63, 392.00, 440.00, 523.25],
        "tempo": 0.78, "birds": 14, "seed": 101,
    },
    "day": {
        "scale": [261.63, 293.66, 329.63, 392.00, 440.00, 523.25],
        "tempo": 0.92, "birds": 9, "seed": 111,
    },
    "evening": {
        "scale": [196.00, 220.00, 246.94, 293.66, 329.63, 392.00],
        "tempo": 1.05, "birds": 4, "seed": 202,
    },
    "night": {
        "scale": [174.61, 196.00, 220.00, 261.63, 293.66, 349.23],
        "tempo": 1.25, "birds": 0, "seed": 303, "dark": True,
    },
    "festival": {
        "scale": [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 523.25],
        "tempo": 0.52, "birds": 2, "seed": 404, "festive": True,
    },
    "tense": {
        "scale": [220.00, 233.08, 261.63, 277.18, 311.13, 329.63],
        "tempo": 0.62, "birds": 0, "seed": 505, "tense": True,
    },
    "sad": {
        "scale": [196.00, 220.00, 233.08, 261.63, 293.66, 311.13],
        "tempo": 1.20, "birds": 0, "seed": 606, "sad": True,
    },
    "celebration": {
        "scale": [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33],
        "tempo": 0.54, "birds": 6, "seed": 707, "festive": True,
    },
    "mystery": {
        "scale": [174.61, 207.65, 233.08, 261.63, 311.13, 349.23],
        "tempo": 1.32, "birds": 0, "seed": 808, "mystery": True,
    },
}


def synth_bgm(path: Path, mood: str = "morning", duration: float = 60.0, sr: int = 44100) -> Path:
    logger = get_logger()
    logger.info("Synthesising BGM: %s (%s)", path.name, mood)
    preset = BGM_MOOD_PRESETS.get(mood, BGM_MOOD_PRESETS["day"])
    rng = np.random.default_rng(int(preset.get("seed", 101)))
    n = int(duration * sr)
    t = np.arange(n) / sr
    mix = np.zeros((n, 2), dtype=np.float64)
    scale = list(preset["scale"])
    tempo = float(preset["tempo"])
    dark = bool(preset.get("dark"))
    tense = bool(preset.get("tense"))
    sad = bool(preset.get("sad"))
    festive = bool(preset.get("festive"))
    mystery = bool(preset.get("mystery"))

    # Drone (Sa-Pa). Tense/night moods lean on a darker, detuned pad.
    if dark or tense or sad:
        drone_notes = [(87.31, 0.045, -0.20), (130.81, 0.045, 0.20), (174.61, 0.030, 0.0)]
    else:
        drone_notes = [(110.0, 0.055, -0.15), (164.81, 0.040, 0.20), (220.0, 0.025, 0.0)]
    for freq, amp, pan in drone_notes:
        lfo = 0.75 + 0.25 * np.sin(2 * math.pi * 0.045 * t + rng.uniform(0, math.tau))
        wave = np.sin(2 * math.pi * freq * t + 0.25 * np.sin(2 * math.pi * 0.11 * t))
        if tense or mystery:
            wave += 0.22 * np.sin(2 * math.pi * (freq * 1.06) * t)
        _add_signal(mix, 0.0, wave * lfo, sr, amp, pan)

    # Pentatonic plucked melody.
    note_times = np.arange(0.9, duration - 1.0, tempo)
    index = 2
    for start in note_times:
        index = max(0, min(len(scale) - 1, index + int(rng.integers(-2, 3))))
        if mystery and rng.random() < 0.45:
            continue
        freq = scale[index]
        gain = 0.075 * (1.25 if festive else 1.0)
        _add_signal(
            mix,
            float(start + rng.uniform(-0.08, 0.08)),
            _pluck(freq, 1.6 if not sad else 2.2, sr, rng),
            sr,
            gain,
            float(rng.uniform(-0.55, 0.55)),
        )

    # Flute-like long tones.
    for start in np.arange(2.0, duration - 3.0, 4.8 if not sad else 6.4):
        freq = scale[int(rng.integers(0, len(scale)))] * 2
        dur = 2.6 if not sad else 3.6
        nn = int(dur * sr)
        tt = np.arange(nn) / sr
        vib = 0.006 * np.sin(2 * math.pi * (5.0 if not tense else 6.5) * tt)
        env = np.minimum(1.0, tt / 0.25) * np.exp(-tt * (0.55 if not sad else 0.38))
        wave = np.sin(2 * math.pi * freq * (tt + vib)) * 0.5
        wave += np.sin(2 * math.pi * freq * 2 * tt) * 0.08
        _add_signal(mix, float(start), wave * env, sr, 0.045, float(rng.uniform(-0.3, 0.3)))

    # Soft tabla pulse. Festival/celebration get a livelier, denser groove.
    pulse = 1.6 if not festive else 0.8
    for start in np.arange(1.2, duration - 0.5, pulse):
        dur = 0.35
        nn = int(dur * sr)
        tt = np.arange(nn) / sr
        freq = 82 * np.exp(-tt * 7) + 58
        env = np.exp(-tt * (12 if not festive else 16))
        wave = np.sin(2 * math.pi * freq * tt) * env
        click = rng.normal(0, 1, nn) * np.exp(-tt * 90) * (0.25 if not festive else 0.4)
        _add_signal(mix, float(start), wave + click, sr, 0.06 if not festive else 0.085, 0.0)

    # Birds only in bright, outdoor moods.
    bird_count = int(preset.get("birds", 0))
    for _ in range(bird_count):
        start = rng.uniform(1.0, duration - 1.0)
        dur = rng.uniform(0.08, 0.16)
        nn = int(dur * sr)
        tt = np.arange(nn) / sr
        f0 = rng.uniform(2200, 3000)
        f1 = f0 + rng.uniform(500, 1400)
        phase = 2 * math.pi * (f0 * tt + 0.5 * (f1 - f0) * tt**2 / max(dur, 1e-3))
        env = np.sin(math.pi * tt / max(dur, 1e-3)) ** 2
        _add_signal(mix, float(start), np.sin(phase) * env, sr, 0.018, float(rng.uniform(-0.8, 0.8)))

    # Wind / room tone (more for sad/tense, less for night/mystery).
    try:
        from scipy.signal import butter, lfilter

        b, a = butter(2, 0.012, btype="low")
        wind = lfilter(b, a, rng.normal(0, 1, n))
        wind2 = lfilter(b, a, rng.normal(0, 1, n))
    except Exception:
        wind = np.convolve(rng.normal(0, 1, n), np.ones(400) / 400, mode="same")
        wind2 = np.convolve(rng.normal(0, 1, n), np.ones(400) / 400, mode="same")
    wind_env = 0.6 + 0.4 * np.sin(2 * math.pi * 0.035 * t)
    wind_gain = 0.028 if (sad or tense) else (0.010 if mystery else 0.018)
    mix[:, 0] += wind * wind_env * wind_gain
    mix[:, 1] += wind2 * wind_env * wind_gain

    # Simple stereo reverb
    dry = mix.copy()
    for delay, gain in ((0.11, 0.16), (0.23, 0.10), (0.37, 0.07)):
        d = int(delay * sr)
        if d < n:
            mix[d:] += dry[:-d] * gain

    # Gentle fade in/out
    fade = int(1.2 * sr)
    mix[:fade] *= np.linspace(0, 1, fade)[:, None]
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]

    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.24 / peak
    data = np.clip(mix, -1.0, 1.0).astype(np.float32)
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, data, sr, subtype="PCM_16")
    return path


def synth_ambience(path: Path, kind: str = "birds", duration: float = 30.0, sr: int = 44100) -> Path:
    """Simple looping ambience beds for story scenes."""
    import soundfile as sf

    logger = get_logger()
    logger.info("Synthesising ambience: %s (%s)", path.name, kind)
    rng = np.random.default_rng(abs(hash(kind)) % 100000)
    n = int(duration * sr)
    t = np.arange(n) / sr
    data = np.zeros((n, 2), dtype=np.float64)

    def noise_band(low: float, high: float) -> np.ndarray:
        noise = rng.normal(0, 1, n)
        try:
            from scipy.signal import butter, lfilter

            b, a = butter(2, [low, high], btype="band")
            return lfilter(b, a, noise)
        except Exception:
            return np.convolve(noise, np.ones(50) / 50, mode="same")

    if kind in {"river", "rain", "wind", "fire"}:
        band = {"river": (0.02, 0.30), "rain": (0.04, 0.55), "wind": (0.005, 0.10), "fire": (0.01, 0.18)}[kind]
        base = noise_band(*band)
        lfo = 0.7 + 0.3 * np.sin(2 * math.pi * (0.06 if kind != "fire" else 0.22) * t)
        data[:, 0] += base * lfo * 0.10
        data[:, 1] += np.roll(base, 371) * lfo * 0.10
        if kind == "rain":
            for _ in range(int(duration * 9)):
                start = int(rng.uniform(0, max(1, n - 2000)))
                dur = int(rng.uniform(0.002, 0.008) * sr)
                burst = rng.normal(0, 1, dur) * np.hanning(dur)
                data[start:start + dur] += burst[:, None] * 0.04
    elif kind in {"market", "crowd"}:
        murmur = noise_band(0.02, 0.20)
        lfo = 0.55 + 0.45 * np.sin(2 * math.pi * 0.11 * t)
        data[:, 0] += murmur * lfo * 0.08
        data[:, 1] += np.roll(murmur, 997) * (1.0 - 0.3 * lfo) * 0.08
        # Occasional distant voices
        for _ in range(max(2, int(duration / 6))):
            start = int(rng.uniform(0, max(1, n - sr)))
            seg = int(rng.uniform(0.25, 0.7) * sr)
            env = np.sin(np.linspace(0, math.pi, seg)) ** 2
            voice = np.sin(2 * math.pi * rng.uniform(180, 300) * np.arange(seg) / sr) * env
            data[start:start + seg, 0] += voice * 0.02
    elif kind in {"birds", "night", "temple"}:
        if kind == "birds":
            for _ in range(int(duration * 0.5)):
                start = int(rng.uniform(0, max(1, n - sr)))
                dur = rng.uniform(0.06, 0.14)
                nn = int(dur * sr)
                tt = np.arange(nn) / sr
                f0 = rng.uniform(2300, 3200)
                f1 = f0 + rng.uniform(400, 1200)
                phase = 2 * math.pi * (f0 * tt + 0.5 * (f1 - f0) * tt**2 / max(dur, 1e-3))
                chirp = np.sin(phase) * np.sin(math.pi * tt / max(dur, 1e-3)) ** 2
                data[start:start + nn, int(rng.integers(0, 2))] += chirp * 0.05
        elif kind == "night":
            for _ in range(int(duration * 1.2)):
                start = int(rng.uniform(0, max(1, n - sr // 2)))
                dur = 0.10
                nn = int(dur * sr)
                tt = np.arange(nn) / sr
                chirp = np.sin(2 * math.pi * 4200 * tt) * np.exp(-tt * 30) * 0.012
                data[start:start + nn, int(rng.integers(0, 2))] += chirp
            pad = np.sin(2 * math.pi * 98 * t) * 0.012
            data[:, 0] += pad
        else:  # temple bell / chant bed
            for start in np.arange(1.0, duration - 1.0, 6.0):
                bell = _bell(523.25, 4.0, sr)
                idx = int(start * sr)
                end = min(n, idx + len(bell))
                data[idx:end] += bell[: end - idx, None] * 0.06
    else:  # generic soft room tone
        base = noise_band(0.01, 0.12)
        data[:, 0] += base * 0.05
        data[:, 1] += np.roll(base, 503) * 0.05

    fade = int(0.8 * sr)
    if fade * 2 < n:
        data[:fade] *= np.linspace(0, 1, fade)[:, None]
        data[-fade:] *= np.linspace(1, 0, fade)[:, None]
    peak = float(np.max(np.abs(data))) or 1.0
    data *= 0.30 / peak
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(data, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    return path


def synth_sfx(out_dir: Path, force: bool = False, sr: int = 44100) -> None:
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(303)

    whoosh = out_dir / "whoosh.wav"
    if force or not whoosh.exists():
        dur = 0.55
        n = int(dur * sr)
        t = np.arange(n) / sr
        noise = rng.normal(0, 1, n)
        try:
            from scipy.signal import butter, lfilter

            b, a = butter(2, [0.02, 0.28], btype="band")
            noise = lfilter(b, a, noise)
        except Exception:
            pass
        env = np.sin(math.pi * t / dur) ** 2
        sweep = np.sin(2 * math.pi * (300 * t + 1400 * t**2 / dur)) * 0.25
        data = (noise * 0.7 + sweep) * env
        data *= 0.55 / (np.max(np.abs(data)) or 1.0)
        sf.write(whoosh, data.astype(np.float32), sr, subtype="PCM_16")

    twinkle = out_dir / "twinkle.wav"
    if force or not twinkle.exists():
        dur = 1.1
        n = int(dur * sr)
        data = np.zeros(n)
        for i, freq in enumerate((880.0, 1108.73, 1318.51)):
            start = int(i * 0.09 * sr)
            bell = _bell(freq, 0.8, sr)
            end = min(n, start + len(bell))
            data[start:end] += bell[: end - start] * (0.55 - i * 0.08)
        data *= 0.6 / (np.max(np.abs(data)) or 1.0)
        sf.write(twinkle, data.astype(np.float32), sr, subtype="PCM_16")

    thud = out_dir / "thud.wav"
    if force or not thud.exists():
        dur = 0.35
        n = int(dur * sr)
        t = np.arange(n) / sr
        freq = 88 * np.exp(-t * 8) + 45
        env = np.exp(-t * 14)
        data = np.sin(2 * math.pi * freq * t) * env
        data += rng.normal(0, 1, n) * np.exp(-t * 80) * 0.2
        data *= 0.7 / (np.max(np.abs(data)) or 1.0)
        sf.write(thud, data.astype(np.float32), sr, subtype="PCM_16")

    def _save(name: str, data: np.ndarray, peak: float = 0.6) -> None:
        target = out_dir / f"{name}.wav"
        if not force and target.exists():
            return
        data = np.asarray(data, dtype=np.float32)
        data *= peak / (np.max(np.abs(data)) or 1.0)
        sf.write(target, data, sr, subtype="PCM_16")

    # bell
    bell = out_dir / "bell.wav"
    if force or not bell.exists():
        _save("bell", _bell(784.0, 2.2, sr), 0.55)

    # splash
    splash = out_dir / "splash.wav"
    if force or not splash.exists():
        dur = 0.8
        n = int(dur * sr)
        t = np.arange(n) / sr
        noise = rng.normal(0, 1, n)
        try:
            from scipy.signal import butter, lfilter

            b, a = butter(2, [0.03, 0.5], btype="band")
            noise = lfilter(b, a, noise)
        except Exception:
            pass
        env = np.exp(-t * 6) * np.minimum(1.0, t / 0.01)
        sweep = np.sin(2 * math.pi * (700 * t - 400 * t**2 / dur)) * 0.2
        _save("splash", (noise + sweep) * env, 0.5)

    # knock
    knock = out_dir / "knock.wav"
    if force or not knock.exists():
        dur = 0.5
        n = int(dur * sr)
        data = np.zeros(n)
        for start in (0.0, 0.18, 0.36):
            i = int(start * sr)
            seg = int(0.09 * sr)
            tt = np.arange(seg) / sr
            knock = np.sin(2 * math.pi * 180 * tt) * np.exp(-tt * 45)
            data[i:i + seg] += knock
        _save("knock", data, 0.6)

    # thunder
    thunder = out_dir / "thunder.wav"
    if force or not thunder.exists():
        dur = 2.6
        n = int(dur * sr)
        t = np.arange(n) / sr
        base = rng.normal(0, 1, n)
        try:
            from scipy.signal import butter, lfilter

            b, a = butter(2, 0.04, btype="low")
            base = lfilter(b, a, base)
        except Exception:
            base = np.convolve(base, np.ones(300) / 300, mode="same")
        env = np.exp(-t * 1.1) * (0.6 + 0.4 * np.sin(2 * math.pi * 2.5 * t))
        _save("thunder", base * env, 0.55)

    # clap
    clap = out_dir / "clap.wav"
    if force or not clap.exists():
        dur = 0.7
        n = int(dur * sr)
        data = np.zeros(n)
        for start in (0.0, 0.12, 0.24):
            i = int(start * sr)
            seg = int(0.05 * sr)
            burst = rng.normal(0, 1, seg) * np.exp(-np.arange(seg) / (sr * 0.008))
            data[i:i + seg] += burst * 0.5
        _save("clap", data, 0.5)

    # gasp
    gasp = out_dir / "gasp.wav"
    if force or not gasp.exists():
        dur = 0.6
        n = int(dur * sr)
        t = np.arange(n) / sr
        breath = rng.normal(0, 1, n)
        try:
            from scipy.signal import butter, lfilter

            b, a = butter(2, [0.08, 0.4], btype="band")
            breath = lfilter(b, a, breath)
        except Exception:
            pass
        env = np.sin(math.pi * t / dur) ** 2
        tone = np.sin(2 * math.pi * 480 * t) * 0.12
        _save("gasp", (breath * 0.8 + tone) * env, 0.4)

    # footsteps
    footsteps = out_dir / "footsteps.wav"
    if force or not footsteps.exists():
        dur = 1.6
        n = int(dur * sr)
        data = np.zeros(n)
        for start in np.arange(0.0, dur - 0.2, 0.36):
            i = int(start * sr)
            seg = int(0.12 * sr)
            tt = np.arange(seg) / sr
            step = np.sin(2 * math.pi * (120 * np.exp(-tt * 10) + 70) * tt) * np.exp(-tt * 30)
            data[i:i + seg] += step + rng.normal(0, 0.08, seg) * np.exp(-tt * 40)
        _save("footsteps", data, 0.45)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def generate_all(force: bool = False) -> dict:
    config.ensure_directories()
    logger = get_logger()
    logger.info("Building starter assets%s", " (force)" if force else "")

    build_banyan_background(config.BACKGROUNDS_DIR, force=force)
    build_huts_background(config.BACKGROUNDS_DIR, force=force)

    vignette = config.BACKGROUNDS_DIR / "vignette.png"
    if force or not vignette.exists():
        make_vignette(config.VIDEO_WIDTH, config.VIDEO_HEIGHT, strength=105).save(
            vignette, compress_level=6
        )

    for spec in SPECS.values():
        build_character(spec, config.CHARACTERS_DIR / spec.name, force=force)

    for track in config.BGM_TRACKS:
        mood = track.replace("village_", "")
        if mood not in BGM_MOOD_PRESETS:
            mood = "day"
        path = config.BGM_DIR / f"{track}.wav"
        if force or not path.exists():
            synth_bgm(path, mood, 60.0)
    for ambience in config.AMBIENCE_TRACKS:
        path = config.AMBIENCE_DIR / f"{ambience}.wav"
        if force or not path.exists():
            synth_ambience(path, ambience, 30.0)
    synth_sfx(config.SFX_DIR, force=force)

    summary = {
        "backgrounds": [p.name for p in config.BACKGROUNDS_DIR.glob("*.png")],
        "characters": sorted(p.name for p in config.CHARACTERS_DIR.iterdir() if p.is_dir()),
        "bgm": [p.name for p in config.BGM_DIR.glob("*.wav")],
        "ambience": [p.name for p in config.AMBIENCE_DIR.glob("*.wav")],
        "sfx": [p.name for p in config.SFX_DIR.glob("*.wav")],
    }
    logger.info("Starter assets ready: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the local cartoon starter assets")
    parser.add_argument("--force", action="store_true", help="Regenerate existing assets")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose, config.LOGS_DIR)
    try:
        generate_all(force=args.force)
    except Exception as exc:  # noqa: BLE001
        get_logger().exception("Asset generation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
