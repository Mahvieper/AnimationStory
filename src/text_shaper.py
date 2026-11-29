"""Complex-script text rendering for subtitle overlays.

Neither libass in this FFmpeg build nor stock Pillow performs the GSUB/GPOS
shaping Devanagari needs (conjuncts like क्ष, reordered matras like ि), so
subtitles are shaped with HarfBuzz and rasterised with FreeType into
transparent PNG overlays that FFmpeg composites during mastering.

Only the glyphs actually used are cached, so a full 9-cue subtitle track costs
a few milliseconds per frame budget-wise: overlays are pre-rendered once.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

try:
    import freetype
    import uharfbuzz as hb
except ImportError as exc:  # pragma: no cover - dependency guard
    raise RuntimeError(
        "Subtitle shaping needs 'uharfbuzz' and 'freetype-py'. "
        "Run: pip install -r requirements.txt"
    ) from exc

from PIL import Image, ImageDraw, ImageFilter

from . import config
DEVANAGARI_RANGE = (0x0900, 0x097F)


# ---------------------------------------------------------------------------
# Shaping
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _font_stack(font_path: str) -> tuple[hb.Font, freetype.Face, int]:
    blob = hb.Blob.from_file_path(font_path)
    hb_face = hb.Face(blob)
    hb_font = hb.Font(hb_face)
    upem = hb_face.upem
    hb_font.scale = (upem, upem)
    ft_face = freetype.Face(font_path)
    return hb_font, ft_face, upem


def has_devanagari(text: str) -> bool:
    low, high = DEVANAGARI_RANGE
    return any(low <= ord(ch) <= high for ch in text)


def _shape(text: str, font_path: str, size: float):
    """Return [(glyph_id, x_advance, x_offset, y_offset)] in pixels."""
    hb_font, _ft, upem = _font_stack(font_path)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font, buf, {"kern": True, "liga": True, "calt": True})
    scale = size / upem
    glyphs = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs.append(
            (
                info.codepoint,
                pos.x_advance * scale,
                pos.x_offset * scale,
                pos.y_offset * scale,
            )
        )
    return glyphs


def measure(text: str, font_path: str, size: float) -> float:
    return sum(g[1] for g in _shape(text, font_path, size))


# ---------------------------------------------------------------------------
# Rasterising
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _glyph_bitmap(font_path: str, size: int, glyph_id: int):
    _hb, ft_face, _upem = _font_stack(font_path)
    ft_face.set_pixel_sizes(0, size)
    ft_face.load_glyph(
        glyph_id, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL
    )
    slot = ft_face.glyph
    bitmap = slot.bitmap
    width, height = bitmap.width, bitmap.rows
    if width == 0 or height == 0:
        return None, slot.bitmap_left, slot.bitmap_top, 0, 0
    pitch = bitmap.pitch
    raw = bytes(bitmap.buffer)
    rows = [raw[y * pitch : y * pitch + width] for y in range(height)]
    return b"".join(rows), slot.bitmap_left, slot.bitmap_top, width, height


def _text_mask(text: str, font_path: str, size: int) -> tuple[Image.Image, int, int]:
    """Render `text` on one baseline. Returns (mask, baseline, left_pad)."""
    _hb, ft_face, _upem = _font_stack(font_path)
    ft_face.set_pixel_sizes(0, size)
    ascent = int(ft_face.size.ascender / 64)
    descent = int(-ft_face.size.descender / 64)
    # Devanagari matras can reach well outside the font's nominal ascent and
    # descent, so keep a generous margin and crop to the real ink afterwards.
    pad = max(8, int(size * 0.75))

    glyphs = _shape(text, font_path, size)
    advance = sum(g[1] for g in glyphs)
    width = int(math.ceil(advance)) + pad * 2
    height = ascent + descent + pad * 2
    mask = Image.new("L", (max(1, width), max(1, height)), 0)

    pen = float(pad)
    baseline = pad + ascent
    for glyph_id, x_adv, x_off, y_off in glyphs:
        data, left, top, gw, gh = _glyph_bitmap(font_path, size, glyph_id)
        if data is not None:
            glyph_img = Image.frombytes("L", (gw, gh), data)
            px = int(round(pen + x_off)) + left
            py = int(round(baseline - y_off)) - top
            mask.paste(glyph_img, (px, py), glyph_img)
        pen += x_adv
    return mask, baseline, pad


def _outlined(mask: Image.Image, color, outline, outline_px: int) -> Image.Image:
    """Turn an alpha mask into a coloured glyph layer with a soft dark rim."""
    layer = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    if outline_px > 0:
        rim = mask.filter(ImageFilter.MaxFilter(outline_px * 2 + 1))
        rim_layer = Image.new("RGBA", mask.size, outline)
        rim_layer.putalpha(rim.point(lambda v: int(v * (outline[3] / 255))))
        layer = Image.alpha_composite(layer, rim_layer)
    fill = Image.new("RGBA", mask.size, color)
    fill.putalpha(mask)
    return Image.alpha_composite(layer, fill)


def wrap_text(
    text: str,
    font_path: str,
    size: float,
    max_width: float,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if measure(candidate, font_path, size) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def font_for(text: str) -> Path:
    if has_devanagari(text):
        return config.FONTS_DIR / "NotoSansDevanagari-Bold.ttf"
    return config.FONTS_DIR / "Poppins-Bold.ttf"


# ---------------------------------------------------------------------------
# Cue composition
# ---------------------------------------------------------------------------
def render_cue(
    body: str,
    speaker: str,
    accent: tuple[int, int, int],
    out_path: Path,
) -> Path:
    """Render one subtitle cue as a full-frame transparent RGBA PNG."""
    style = config.SUBTITLE
    body_font = str(font_for(body))
    name_font = str(font_for(speaker))
    devanagari = has_devanagari(body)
    body_size = style["text_size"] + (2 if devanagari else 0)
    name_size = style["speaker_size"] + (2 if devanagari else 0)
    # Devanagari is wider per character, so it wraps at a narrower measure.
    max_text_w = (1260 if devanagari else style["max_width"]) - style["padding_x"] * 2

    body_lines = wrap_text(body, body_font, body_size, max_text_w)

    def ink_mask(text: str, font_path: str, size: int) -> Image.Image:
        mask, _baseline, _pad = _text_mask(text, font_path, size)
        bbox = mask.getbbox()
        return mask.crop(bbox) if bbox else mask

    name_mask = (
        ink_mask(speaker.upper(), name_font, name_size)
        if speaker.strip()
        else None
    )
    body_masks = [ink_mask(line, body_font, body_size) for line in body_lines]

    gap = style["line_gap"]
    name_gap = max(6, gap + 2)
    widths = [m.width for m in body_masks]
    if name_mask is not None:
        widths.append(name_mask.width)
    block_w = max(widths)
    block_h = (
        (name_mask.height + name_gap if name_mask is not None else 0)
        + sum(m.height for m in body_masks)
        + gap * max(0, len(body_masks) - 1)
    )

    box_w = int(block_w) + style["padding_x"] * 2
    box_h = block_h + style["padding_y"] * 2
    frame = Image.new("RGBA", (config.VIDEO_WIDTH, config.VIDEO_HEIGHT), (0, 0, 0, 0))

    left = (config.VIDEO_WIDTH - box_w) // 2
    top = config.VIDEO_HEIGHT - style["bottom_margin"] - box_h
    radius = style["radius"]

    # Soft drop shadow, then the translucent plate and its accent hairline.
    shadow = Image.new("RGBA", (box_w + 48, box_h + 48), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (24, 28, 24 + box_w, 28 + box_h),
        radius=radius,
        fill=(0, 0, 0, 105),
    )
    frame.alpha_composite(
        shadow.filter(ImageFilter.GaussianBlur(9)), (left - 24, top - 24)
    )

    plate = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    plate_draw = ImageDraw.Draw(plate)
    plate_draw.rounded_rectangle(
        (0, 0, box_w - 1, box_h - 1),
        radius=radius,
        fill=style["bg_rgba"],
        outline=(*accent, style["border_rgba"][3]),
        width=2,
    )
    frame.alpha_composite(plate, (left, top))

    # Speaker tag sits on its own line, tinted with the character accent.
    x = left + style["padding_x"]
    y = top + style["padding_y"]
    if name_mask is not None:
        name_layer = _outlined(
            name_mask, (*accent, 255), (16, 10, 4, 170), outline_px=2
        )
        y += max(0, (name_mask.height - name_layer.height) // 2)
        frame.alpha_composite(name_layer, (x, y))
        y = top + style["padding_y"] + name_mask.height + name_gap

    for mask in body_masks:
        layer = _outlined(mask, (255, 255, 255, 255), (20, 12, 4, 150), outline_px=2)
        frame.alpha_composite(layer, (x, y - (layer.height - mask.height) // 2))
        y += mask.height + gap

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.save(out_path, optimize=True)
    return out_path
