"""Procedural story props drawn as flat-vector sprites.

The puppet stage can carry a few hand-drawn objects that belong to the story
itself: a clay elephant, water pots, a cart, a well, an oil lamp.  They are
drawn once, cached, and composited behind or in front of the cast so a story
about an elephant actually *shows* an elephant instead of only describing one.

Everything here is deterministic and offline; no image model is involved.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

from PIL import Image

from .art import Canvas, rgba, shade
from .schemas import PropPlacement, Scene

# Visible height at ``placement.scale == 1.0`` as a fraction of the character
# base height (720 px at 1080p).  An adult elephant is bigger than a person;
# a pot cluster is much smaller.
PROP_HEIGHT = {
    "elephant": 1.12,
    "pots": 0.44,
    "cart": 0.54,
    "well": 0.82,
    "diya": 0.16,
    "cow": 0.62,
    "kalash": 0.32,
    "tree": 0.86,
}

# Words that make a story object appear on stage.  English and Hindi (the
# pipeline's two main languages) are both covered.
PROP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "elephant": ("elephant", "हाथी", "हाथियों", "hathi", "haathi"),
    "pots": (
        "pot",
        "pots",
        "घड़ा",
        "घड़े",
        "घड़ा",
        "घड़े",
        "मटका",
        "मटके",
        "मटका",
        "matka",
    ),
    "cart": ("cart", "bullock", "बैलगाड़ी", "बैलगाड़ी", "गाड़ी", "गाड़ी"),
    "well": ("well", "कुआँ", "कुआं", "kuan", "kuaan"),
    "diya": ("diya", "lamp", "lamps", "दीया", "दीये", "दीपक"),
    "cow": ("cow", "calf", "गाय", "बछड़ा", "बछड़ा"),
    "kalash": ("kalash", "कलश"),
}

# Priority when a scene mentions several objects: the hero object wins, then
# the most common village props.
_PROP_ORDER = ("elephant", "pots", "cart", "well", "diya", "cow", "kalash")
_SMALL_WORDS = (
    "छोटा",
    "छोटे",
    "छोटी",
    "small",
    "calf",
    "toy",
    "खिलौना",
    "statue",
    "मूर्ति",
)


# ---------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------
def _tube(
    c: Canvas,
    points: list[tuple[float, float]],
    widths: list[float],
    *,
    fill: str,
    outline: str,
    pad: float = 7.0,
) -> None:
    """Draw a tapered tube with rounded joints (used for the elephant trunk)."""
    for (x0, y0), (x1, y1), width in zip(points, points[1:], widths):
        c.line([(x0, y0), (x1, y1)], fill=outline, width=width + pad * 2)
    for (x, y), width in zip(points, widths):
        c.circle((x, y), (width + pad * 2) / 2.0, fill=outline)
    for (x0, y0), (x1, y1), width in zip(points, points[1:], widths):
        c.line([(x0, y0), (x1, y1)], fill=fill, width=width)
    for (x, y), width in zip(points, widths):
        c.circle((x, y), width / 2.0, fill=fill)


def _toenails(c: Canvas, x0: float, x1: float, y: float, *, cream: str, outline: str) -> None:
    span = x1 - x0
    for index in range(3):
        cx = x0 + span * (0.22 + index * 0.28)
        c.ellipse((cx - 11, y - 12, cx + 11, y + 10), fill=cream, outline=outline, width=2)


# ---------------------------------------------------------------------------
# Elephant
# ---------------------------------------------------------------------------
def _draw_elephant() -> Image.Image:
    """A friendly painted clay elephant, side view facing right."""
    c = Canvas(940, 790, scale=2)
    clay = "#C77A4B"
    clay_dark = "#9B5533"
    clay_light = "#E2A174"
    outline = "#5C2F1D"
    cream = "#F4E6C9"
    gold = "#E8B44A"
    red = "#A83E3E"
    teal = "#3E7C74"

    c.soft_shadow((110, 706, 790, 782), alpha=92, blur=22)

    # Tail (behind the body)
    tail = [(210, 430), (168, 495), (140, 565), (155, 628)]
    c.line(tail, fill=outline, width=19, joint="curve")
    c.line(tail, fill=clay_dark, width=11, joint="curve")
    c.ellipse((128, 606, 182, 660), fill=clay_dark, outline=outline, width=4)
    c.circle((144, 620), 5, fill=gold)

    # Far legs
    for x0 in (232, 512):
        c.rounded_rect((x0, 520, x0 + 84, 736), 32, fill=shade(clay, 0.80), outline=outline, width=6)
        _toenails(c, x0 + 6, x0 + 78, 724, cream=shade(cream, 0.92), outline=outline)

    # Near legs
    for x0 in (326, 604):
        c.rounded_rect((x0, 540, x0 + 92, 750), 34, fill=clay, outline=outline, width=7)
        c.arc((x0 + 8, 604, x0 + 84, 654), 20, 160, fill=rgba(clay_dark, 130), width=4)
        _toenails(c, x0 + 8, x0 + 84, 738, cream=cream, outline=outline)

    # Body
    body = [
        (172, 430),
        (180, 342),
        (236, 278),
        (336, 246),
        (470, 246),
        (596, 280),
        (662, 348),
        (672, 486),
        (628, 584),
        (524, 612),
        (306, 612),
        (208, 574),
        (160, 502),
    ]
    c.polygon(body, fill=clay, outline=outline, width=8)
    c.ellipse((214, 386, 612, 606), fill=rgba(clay_light, 78))
    c.arc((212, 306, 606, 560), 196, 344, fill=rgba("#FFFFFF", 46), width=10)

    # Under-cloth peeking below the blanket
    under = [
        (238, 418),
        (334, 470),
        (436, 480),
        (524, 458),
        (560, 516),
        (612, 484),
        (600, 534),
        (518, 556),
        (418, 550),
        (318, 532),
        (238, 486),
    ]
    c.polygon(under, fill=teal, outline=shade(teal, 0.62), width=4)

    # Blanket / saddle cloth
    blanket = [
        (236, 318),
        (360, 286),
        (522, 286),
        (618, 330),
        (642, 398),
        (610, 468),
        (556, 498),
        (522, 444),
        (432, 464),
        (332, 454),
        (256, 424),
        (214, 370),
    ]
    c.polygon(blanket, fill=red, outline=shade(red, 0.62), width=5)
    c.line(
        [(256, 424), (332, 454), (432, 464), (522, 444), (556, 498), (610, 468)],
        fill=gold,
        width=11,
        joint="curve",
    )
    for x, y in (
        (300, 356),
        (356, 342),
        (412, 338),
        (468, 342),
        (524, 356),
        (576, 380),
        (318, 402),
        (374, 392),
        (430, 388),
        (486, 392),
        (542, 406),
    ):
        c.circle((x, y), 7, fill=gold)
        c.circle((x, y), 3, fill=shade(red, 0.7))

    # Trunk (drawn before the head so the root tucks under the forehead)
    trunk_path = [
        (766, 360),
        (806, 398),
        (832, 454),
        (846, 520),
        (848, 588),
        (834, 650),
        (810, 704),
    ]
    trunk_widths = [86, 78, 68, 58, 50, 42, 34]
    _tube(c, trunk_path, trunk_widths, fill=clay, outline=outline, pad=8)
    c.circle((810, 704), 17, fill=clay, outline=outline, width=5)
    for y, box in (
        (486, (804, 468, 870, 504)),
        (548, (812, 532, 878, 568)),
        (610, (812, 594, 872, 630)),
    ):
        c.arc(box, 200, 340, fill=rgba(outline, 110), width=4)

    # Head
    c.ellipse((548, 236, 826, 548), fill=clay, outline=outline, width=8)
    c.ellipse((606, 224, 796, 404), fill=clay)
    c.ellipse((596, 372, 796, 530), fill=rgba(clay_light, 46))

    # Ear
    c.ellipse((498, 276, 704, 548), fill=shade(clay, 0.90), outline=outline, width=7)
    c.ellipse((548, 326, 676, 512), fill=rgba(clay_dark, 112))
    c.arc((560, 338, 668, 506), 22, 158, fill=rgba(outline, 100), width=4)
    c.circle((690, 508), 12, fill=gold, outline=shade(gold, 0.6), width=3)
    c.circle((690, 530), 7, fill=gold, outline=shade(gold, 0.6), width=2)

    # Painted forehead ornament
    c.arc((612, 248, 792, 404), 200, 340, fill=gold, width=11)
    c.polygon(
        [(692, 286), (708, 320), (692, 348), (676, 320)],
        fill=red,
        outline=gold,
        width=4,
    )
    c.circle((692, 320), 7, fill=cream)
    for x, y in ((660, 286), (724, 286), (646, 316), (738, 316)):
        c.circle((x, y), 5, fill=cream)
        c.circle((x, y), 2, fill=red)

    # Eye
    c.ellipse((700, 344, 742, 384), fill="#FFF8EC", outline=outline, width=3)
    c.circle((724, 364), 8, fill="#2A1A12")
    c.circle((721, 360), 2.6, fill="#FFFFFF")
    c.arc((696, 330, 746, 362), 200, 340, fill=outline, width=4)

    # Tusks
    c.polygon(
        [(746, 470), (730, 502), (710, 540), (723, 547), (748, 508), (762, 480)],
        fill=cream,
        outline=outline,
        width=3,
    )
    c.polygon(
        [(780, 462), (764, 496), (740, 542), (753, 549), (780, 510), (796, 476)],
        fill=cream,
        outline=outline,
        width=3,
    )

    # Mouth crease
    c.arc((728, 430, 808, 500), 24, 116, fill=outline, width=5)

    # Painted body spots
    for x, y, r in (
        (250, 500, 9),
        (296, 522, 7),
        (560, 392, 7),
        (588, 430, 5),
        (852, 430, 6),
        (840, 620, 5),
    ):
        c.circle((x, y), r, fill=cream)
        c.circle((x, y), max(2, r * 0.42), fill=red)

    return c.final()


# ---------------------------------------------------------------------------
# Pots
# ---------------------------------------------------------------------------
def _draw_pots() -> Image.Image:
    c = Canvas(470, 350, scale=2)
    c.soft_shadow((24, 296, 446, 344), alpha=74, blur=14)

    def pot(x: float, base_y: float, width: float, height: float, color: str, band: str) -> None:
        dark = shade(color, 0.58)
        c.ellipse(
            (x - width / 2, base_y - height, x + width / 2, base_y),
            fill=color,
            outline=dark,
            width=5,
        )
        c.ellipse(
            (x - width * 0.34, base_y - height * 0.92, x + width * 0.34, base_y - height * 0.52),
            fill=rgba(shade(color, 1.12), 120),
        )
        c.rounded_rect(
            (x - width * 0.23, base_y - height * 1.12, x + width * 0.23, base_y - height * 0.88),
            9,
            fill=color,
            outline=dark,
            width=4,
        )
        c.ellipse(
            (x - width * 0.33, base_y - height * 1.18, x + width * 0.33, base_y - height * 0.94),
            fill=shade(color, 1.10),
            outline=dark,
            width=4,
        )
        c.ellipse(
            (x - width * 0.22, base_y - height * 1.14, x + width * 0.22, base_y - height * 0.99),
            fill="#3A2418",
        )
        c.line(
            [(x - width * 0.34, base_y - height * 0.62), (x + width * 0.34, base_y - height * 0.62)],
            fill=band,
            width=7,
        )
        for dx in (-0.20, 0.0, 0.20):
            c.circle((x + width * dx, base_y - height * 0.62), 4, fill=shade(band, 0.8))

    pot(116, 322, 156, 198, "#C97A4E", "#F2E2C4")
    pot(276, 326, 138, 166, "#B96A42", "#E8B44A")
    pot(396, 320, 96, 124, "#D99A6C", "#3E7C74")
    return c.final()


# ---------------------------------------------------------------------------
# Cart
# ---------------------------------------------------------------------------
def _draw_cart() -> Image.Image:
    c = Canvas(520, 350, scale=2)
    wood = "#B97B45"
    dark = "#7A4A2A"
    c.soft_shadow((28, 296, 490, 344), alpha=70, blur=14)
    # Shaft
    c.line([(330, 196), (492, 156)], fill=dark, width=12)
    # Bed
    c.rounded_rect((58, 190, 392, 252), 14, fill=wood, outline=dark, width=5)
    for x in range(86, 380, 34):
        c.line([(x, 196), (x, 246)], fill=rgba(dark, 110), width=3)
    # Side rail
    c.rounded_rect((58, 154, 392, 186), 12, fill=shade(wood, 1.1), outline=dark, width=4)
    # Wheels
    for cx in (140, 340):
        c.circle((cx, 276), 58, fill="#6B4328", outline="#3E2616", width=6)
        c.circle((cx, 276), 20, fill=wood, outline="#3E2616", width=4)
        for k in range(8):
            angle = math.tau * k / 8
            c.line(
                [(cx, 276), (cx + math.cos(angle) * 52, 276 + math.sin(angle) * 52)],
                fill=rgba("#3E2616", 150),
                width=3,
            )
    # A few sacks in the bed
    for x, y, r in ((150, 178, 26), (204, 172, 30), (258, 178, 24)):
        c.ellipse((x - r, y - r, x + r, y + r), fill="#D9B07A", outline=dark, width=3)
    return c.final()


# ---------------------------------------------------------------------------
# Well
# ---------------------------------------------------------------------------
def _draw_well() -> Image.Image:
    c = Canvas(440, 430, scale=2)
    stone = "#B8A48A"
    stone_dark = "#7E6B55"
    wood = "#8E5A34"
    c.soft_shadow((32, 372, 408, 424), alpha=76, blur=16)
    # Base
    c.rounded_rect((72, 250, 368, 396), 26, fill=stone, outline=stone_dark, width=6)
    for y in (286, 326, 366):
        c.line([(80, y), (360, y)], fill=rgba(stone_dark, 110), width=4)
    for x in (126, 214, 302):
        c.line([(x, 258), (x, 390)], fill=rgba(stone_dark, 80), width=3)
    # Mouth
    c.ellipse((110, 232, 330, 292), fill="#2C2118", outline=stone_dark, width=5)
    c.ellipse((130, 244, 310, 282), fill="#1B1611")
    # Posts
    for x in (112, 328):
        c.rounded_rect((x - 13, 92, x + 13, 264), 8, fill=wood, outline="#4E2F1B", width=4)
    # Roof
    c.polygon(
        [(72, 96), (220, 26), (368, 96), (340, 108), (220, 54), (100, 108)],
        fill="#A9542F",
        outline="#6E3320",
        width=4,
    )
    # Rope + bucket
    c.line([(220, 96), (220, 206)], fill="#C9A227", width=4)
    c.rounded_rect((196, 202, 244, 250), 8, fill="#8E5A34", outline="#4E2F1B", width=4)
    c.ellipse((196, 240, 244, 258), fill="#5A3A22")
    return c.final()


# ---------------------------------------------------------------------------
# Diya / oil lamp
# ---------------------------------------------------------------------------
def _draw_diya() -> Image.Image:
    c = Canvas(240, 210, scale=2)
    clay = "#C97A4E"
    outline = "#5C2F1D"
    c.soft_shadow((34, 166, 206, 206), alpha=70, blur=12)
    c.ellipse((42, 126, 198, 184), fill=clay, outline=outline, width=5)
    c.ellipse((60, 132, 180, 164), fill=shade(clay, 1.12))
    # Flame
    c.ellipse((100, 58, 140, 136), fill="#F2C14E", outline="#B97B45", width=3)
    c.ellipse((108, 78, 132, 132), fill="#FFF3C4")
    c.ellipse((114, 98, 126, 128), fill="#FFFFFF")
    c.line([(120, 128), (120, 140)], fill="#3A2418", width=5)
    # Painted dots
    for x in (74, 96, 144, 166):
        c.circle((x, 150), 5, fill="#F4E6C9")
    return c.final()


# ---------------------------------------------------------------------------
# Cow
# ---------------------------------------------------------------------------
def _draw_cow() -> Image.Image:
    c = Canvas(560, 400, scale=2)
    white = "#F7F3E8"
    outline = "#4A3B30"
    c.soft_shadow((40, 348, 520, 396), alpha=72, blur=14)
    # Legs
    for x in (156, 230, 380, 452):
        c.rounded_rect((x - 14, 256, x + 14, 372), 10, fill=white, outline=outline, width=4)
        c.ellipse((x - 16, 358, x + 16, 378), fill="#3A2A20")
    # Body
    c.ellipse((120, 150, 480, 322), fill=white, outline=outline, width=5)
    # Neck + head
    c.polygon(
        [(420, 190), (486, 150), (534, 172), (528, 236), (470, 262), (424, 250)],
        fill=white,
        outline=outline,
        width=5,
    )
    c.ellipse((474, 150, 556, 250), fill=white, outline=outline, width=5)
    c.ellipse((514, 206, 562, 248), fill="#E8A6A6", outline=outline, width=3)
    c.circle((514, 208), 4, fill="#3A2A20")
    c.circle((540, 208), 4, fill="#3A2A20")
    # Horns
    c.arc((488, 122, 526, 172), 200, 350, fill="#E8DCC0", width=8)
    c.arc((522, 122, 560, 172), 190, 340, fill="#E8DCC0", width=8)
    # Ears
    c.ellipse((468, 154, 504, 190), fill=white, outline=outline, width=3)
    # Eye
    c.circle((510, 182), 7, fill="#2A1A12")
    c.circle((508, 180), 2.4, fill="#FFFFFF")
    # Patches
    for x, y, w, h in ((190, 180, 62, 46), (300, 214, 50, 38), (404, 168, 40, 30)):
        c.ellipse((x, y, x + w, y + h), fill="#3A2A20")
    # Tail
    c.line([(126, 196), (88, 240), (80, 300)], fill=outline, width=7, joint="curve")
    c.ellipse((66, 288, 94, 318), fill="#3A2A20")
    # Udder
    c.ellipse((272, 288, 336, 326), fill="#F2C6C6", outline=outline, width=3)
    return c.final()


# ---------------------------------------------------------------------------
# Kalash
# ---------------------------------------------------------------------------
def _draw_kalash() -> Image.Image:
    c = Canvas(260, 320, scale=2)
    clay = "#C9A227"
    outline = "#7A5A18"
    c.soft_shadow((44, 272, 216, 314), alpha=70, blur=12)
    # Pot
    c.ellipse((62, 150, 198, 292), fill=clay, outline=outline, width=5)
    c.ellipse((78, 158, 182, 232), fill=rgba("#F4E6C9", 90))
    c.rounded_rect((92, 126, 168, 166), 10, fill=clay, outline=outline, width=4)
    c.ellipse((82, 116, 178, 152), fill="#E8B44A", outline=outline, width=4)
    # Mango leaves
    for angle in (-58, -30, 0, 30, 58):
        rad = math.radians(angle - 90)
        x = 130 + math.cos(rad) * 56
        y = 118 + math.sin(rad) * 42
        c.ellipse((x - 16, y - 30, x + 16, y + 12), fill="#3F7A45", outline="#27532A", width=2)
    # Coconut
    c.circle((130, 88), 30, fill="#8E5A34", outline="#4E2F1B", width=4)
    c.arc((108, 66, 152, 110), 200, 340, fill=rgba("#FFFFFF", 80), width=4)
    # Red thread
    c.line([(96, 168), (164, 168)], fill="#B03A48", width=6)
    return c.final()


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------
def _draw_tree() -> Image.Image:
    c = Canvas(520, 620, scale=2)
    c.soft_shadow((92, 560, 430, 612), alpha=70, blur=16)
    c.polygon(
        [(236, 580), (284, 580), (272, 300), (248, 300)],
        fill="#6B4328",
        outline="#4A2C18",
        width=5,
    )
    for dx, dy, r in ((-86, -20, 92), (0, -74, 108), (88, -16, 90), (-38, 40, 82), (52, 44, 80)):
        c.circle((260 + dx, 300 + dy), r, fill=rgba("#2F5D3A", 245))
    for dx, dy, r in ((-86, -30, 72), (0, -86, 86), (88, -26, 70)):
        c.circle((260 + dx, 300 + dy), r, fill=rgba("#3F7A45", 240))
        c.circle((260 + dx - 18, 300 + dy - 20), r * 0.34, fill=rgba("#5E9B55", 170))
    return c.final()


_DRAWERS = {
    "elephant": _draw_elephant,
    "pots": _draw_pots,
    "cart": _draw_cart,
    "well": _draw_well,
    "diya": _draw_diya,
    "cow": _draw_cow,
    "kalash": _draw_kalash,
    "tree": _draw_tree,
}


@lru_cache(maxsize=None)
def prop_sprite(kind: str) -> Image.Image | None:
    """Return a cropped RGBA sprite for ``kind`` (cached for the whole run)."""
    drawer = _DRAWERS.get(str(kind).strip().lower())
    if drawer is None:
        return None
    image = drawer()
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    return image


# ---------------------------------------------------------------------------
# Story detection and staging
# ---------------------------------------------------------------------------
def detect_prop_kinds(text: str) -> list[str]:
    lowered = str(text or "").lower()

    def has_word(word: str) -> bool:
        # Unicode-aware boundaries: "गाय" (cow) must not match "गायब"
        # (vanished), and "cart" must not match "cartoon".
        return (
            re.search(rf"(?<!\w){re.escape(word)}(?!\w)", lowered) is not None
        )

    found = []
    for kind in _PROP_ORDER:
        if any(has_word(word) for word in PROP_KEYWORDS[kind]):
            found.append(kind)
    return found


def _is_small(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in _SMALL_WORDS)


def auto_props(scene: Scene, *, title: str = "", style: str = "", limit: int = 2) -> list[PropPlacement]:
    """Guess which story objects belong on stage for this scene."""
    text = " ".join(
        [
            str(title or ""),
            str(style or ""),
            str(scene.setting or ""),
            str(scene.background or ""),
            *[turn.text for turn in scene.dialogue_turns],
        ]
    )
    kinds = detect_prop_kinds(text)[:limit]
    props: list[PropPlacement] = []
    first_speaker = scene.dialogue_turns[0].speaker if scene.dialogue_turns else ""
    speaker_x = next(
        (p.x_pos for p in scene.characters_on_stage if p.name == first_speaker),
        0.5,
    )
    for kind in kinds:
        if kind == "elephant":
            small = _is_small(text)
            scale = 0.42 if small else 0.82
            # A big elephant turns its head toward the first speaker so a
            # close-up of that speaker still catches the elephant's face.
            flip = (not small) and speaker_x < 0.5
        else:
            scale = 1.0
            flip = False
        props.append(
            PropPlacement(kind=kind, scale=scale, flip=flip, auto=True, name="auto")
        )
    return props


def make_room_for_props(scene: Scene) -> None:
    """Push the cast aside when a large elephant needs the centre of frame."""
    big = [
        prop
        for prop in scene.props
        if prop.kind == "elephant" and prop.scale >= 0.8 and prop.behind
    ]
    if not big:
        return
    ordered = sorted(scene.characters_on_stage, key=lambda item: item.x_pos)
    if len(ordered) <= 2:
        for index, placement in enumerate(ordered):
            placement.x_pos = 0.17 if index == 0 else 0.83
    elif len(ordered) == 3:
        ordered[0].x_pos = 0.12
        ordered[-1].x_pos = 0.88
        # Leave the elephant's head clear: the sprite faces right unless flipped.
        ordered[1].x_pos = 0.36 if not big[0].flip else 0.64


def layout_props(scene: Scene) -> None:
    """Place auto props in the widest gaps between the cast."""
    if not scene.props:
        return
    xs = sorted(float(p.x_pos) for p in scene.characters_on_stage)
    edges = [0.04, *xs, 0.96]
    gaps: list[tuple[float, float]] = []
    for left, right in zip(edges, edges[1:]):
        width = right - left
        if width > 0.02:
            gaps.append(((left + right) / 2.0, width))
    gaps.sort(key=lambda item: item[1], reverse=True)
    used: list[float] = []

    for prop in scene.props:
        if not prop.auto:
            continue
        foreground = prop.kind in {"pots", "diya", "kalash"}
        candidates = gaps
        if foreground:
            edge_gaps = [
                gap for gap in gaps if gap[0] < 0.24 or gap[0] > 0.76
            ]
            if edge_gaps:
                candidates = edge_gaps
        chosen = None
        for center, _width in candidates:
            if all(abs(center - other) > 0.11 for other in used):
                chosen = center
                break
        if chosen is None:
            chosen = candidates[0][0] if candidates else 0.5
        used.append(chosen)
        prop.x_pos = round(max(0.06, min(0.94, chosen)), 4)

        if prop.kind == "elephant":
            prop.y_pos = 0.965
            prop.behind = True
            if prop.scale < 0.8 and scene.characters_on_stage:
                nearest = min(
                    scene.characters_on_stage,
                    key=lambda item: abs(item.x_pos - prop.x_pos),
                )
                prop.flip = nearest.x_pos < prop.x_pos
        elif prop.kind == "pots":
            prop.y_pos = 0.985
            prop.behind = False
            prop.scale = min(prop.scale, 0.78)
        elif prop.kind == "cart":
            prop.y_pos = 0.965
            prop.behind = True
        elif prop.kind == "well":
            prop.y_pos = 0.945
            prop.behind = True
        elif prop.kind == "diya":
            prop.y_pos = 0.985
            prop.behind = False
        elif prop.kind == "cow":
            prop.y_pos = 0.96
            prop.behind = True
        elif prop.kind == "kalash":
            prop.y_pos = 0.98
            prop.behind = False


def attach_props(storyboard) -> None:
    """Give every scene the props its text mentions (if it has none yet)."""
    for scene in storyboard.scenes:
        if scene.props:
            continue
        scene.props = auto_props(
            scene,
            title=getattr(storyboard, "title", ""),
            style=getattr(storyboard, "style", ""),
        )
