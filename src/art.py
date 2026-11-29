"""Procedural 2D vector-style art helpers built on Pillow.

Everything is drawn at a supersampled resolution and downsampled with Lanczos,
which gives clean edges without requiring SVG/Cairo dependencies.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
def hex_rgb(value: str) -> RGB:
    value = value.lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rgba(value: str | RGB | RGBA, alpha: int = 255) -> RGBA:
    if isinstance(value, str):
        r, g, b = hex_rgb(value)
        return (r, g, b, alpha)
    if len(value) == 3:
        return (value[0], value[1], value[2], alpha)  # type: ignore[index]
    return value  # type: ignore[return-value]


def mix(a: str | RGB, b: str | RGB, t: float) -> RGB:
    ar, ag, ab = hex_rgb(a) if isinstance(a, str) else a
    br, bg, bb = hex_rgb(b) if isinstance(b, str) else b
    t = max(0.0, min(1.0, t))
    return (
        int(ar + (br - ar) * t),
        int(ag + (bg - ag) * t),
        int(ab + (bb - ab) * t),
    )


def shade(value: str | RGB, factor: float) -> RGB:
    """factor < 1 darkens, > 1 lightens (clamped)."""
    r, g, b = hex_rgb(value) if isinstance(value, str) else value
    return (
        max(0, min(255, int(r * factor))),
        max(0, min(255, int(g * factor))),
        max(0, min(255, int(b * factor))),
    )


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------
class Canvas:
    """Supersampled RGBA canvas addressed in final-resolution coordinates."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        scale: int = 2,
        background: RGBA = (0, 0, 0, 0),
    ) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self.image = Image.new(
            "RGBA", (width * scale, height * scale), background
        )
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    # -- coordinate helpers -------------------------------------------------
    def _s(self, value: float) -> int:
        return int(round(value * self.scale))

    def _box(self, box: Sequence[float]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        return (self._s(x0), self._s(y0), self._s(x1), self._s(y1))

    def _points(self, points: Iterable[Sequence[float]]) -> list[tuple[int, int]]:
        return [(self._s(x), self._s(y)) for x, y in points]

    # -- alpha-correct primitives ------------------------------------------
    @staticmethod
    def _needs_layer(*colors: RGBA | None) -> bool:
        return any(c is not None and len(c) == 4 and c[3] < 255 for c in colors)

    def _alpha_layer(self, box: Sequence[float], draw_func) -> None:
        """Draw a translucent primitive on a small layer, then composite it.

        Pillow's ImageDraw replaces pixels (including alpha) instead of
        blending when an RGBA fill is used.  Compositing a layer is the only
        reliable way to get soft shading without punching transparent holes.
        """
        pad = 6
        x0 = max(0, int(math.floor(box[0])) - pad)
        y0 = max(0, int(math.floor(box[1])) - pad)
        x1 = min(self.image.width, int(math.ceil(box[2])) + pad)
        y1 = min(self.image.height, int(math.ceil(box[3])) + pad)
        if x1 <= x0 or y1 <= y0:
            return
        layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw_func(draw, x0, y0)
        self.image.alpha_composite(layer, (x0, y0))

    # -- primitives ---------------------------------------------------------
    def ellipse(
        self,
        box: Sequence[float],
        fill: str | RGB | RGBA | None = None,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill) if fill is not None else None
        outline_rgba = rgba(outline) if outline is not None else None
        box_s = self._box(box)
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba, outline_rgba):
            self._alpha_layer(
                box_s,
                lambda d, ox, oy: d.ellipse(
                    (box_s[0] - ox, box_s[1] - oy, box_s[2] - ox, box_s[3] - oy),
                    fill=fill_rgba,
                    outline=outline_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.ellipse(
                box_s, fill=fill_rgba, outline=outline_rgba, width=width_s
            )

    def circle(
        self,
        center: tuple[float, float],
        radius: float,
        fill: str | RGB | RGBA | None = None,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        cx, cy = center
        self.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill,
            outline,
            width,
        )

    def rect(
        self,
        box: Sequence[float],
        fill: str | RGB | RGBA | None = None,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill) if fill is not None else None
        outline_rgba = rgba(outline) if outline is not None else None
        box_s = self._box(box)
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba, outline_rgba):
            self._alpha_layer(
                box_s,
                lambda d, ox, oy: d.rectangle(
                    (box_s[0] - ox, box_s[1] - oy, box_s[2] - ox, box_s[3] - oy),
                    fill=fill_rgba,
                    outline=outline_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.rectangle(
                box_s, fill=fill_rgba, outline=outline_rgba, width=width_s
            )

    def rounded_rect(
        self,
        box: Sequence[float],
        radius: float,
        fill: str | RGB | RGBA | None = None,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill) if fill is not None else None
        outline_rgba = rgba(outline) if outline is not None else None
        box_s = self._box(box)
        radius_s = self._s(radius)
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba, outline_rgba):
            self._alpha_layer(
                box_s,
                lambda d, ox, oy: d.rounded_rectangle(
                    (box_s[0] - ox, box_s[1] - oy, box_s[2] - ox, box_s[3] - oy),
                    radius=radius_s,
                    fill=fill_rgba,
                    outline=outline_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.rounded_rectangle(
                box_s,
                radius=radius_s,
                fill=fill_rgba,
                outline=outline_rgba,
                width=width_s,
            )

    def polygon(
        self,
        points: Iterable[Sequence[float]],
        fill: str | RGB | RGBA | None = None,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill) if fill is not None else None
        outline_rgba = rgba(outline) if outline is not None else None
        pts = self._points(points)
        if not pts:
            return
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba, outline_rgba):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            box = (min(xs), min(ys), max(xs), max(ys))
            self._alpha_layer(
                box,
                lambda d, ox, oy: d.polygon(
                    [(x - ox, y - oy) for x, y in pts],
                    fill=fill_rgba,
                    outline=outline_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.polygon(
                pts, fill=fill_rgba, outline=outline_rgba, width=width_s
            )

    def line(
        self,
        points: Iterable[Sequence[float]],
        fill: str | RGB | RGBA,
        width: float = 1,
        joint: str = "curve",
    ) -> None:
        fill_rgba = rgba(fill)
        pts = self._points(points)
        if not pts:
            return
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            pad = width_s
            box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
            self._alpha_layer(
                box,
                lambda d, ox, oy: d.line(
                    [(x - ox, y - oy) for x, y in pts],
                    fill=fill_rgba,
                    width=width_s,
                    joint=joint,
                ),
            )
        else:
            self.draw.line(pts, fill=fill_rgba, width=width_s, joint=joint)

    def arc(
        self,
        box: Sequence[float],
        start: float,
        end: float,
        fill: str | RGB | RGBA,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill)
        box_s = self._box(box)
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba):
            self._alpha_layer(
                box_s,
                lambda d, ox, oy: d.arc(
                    (box_s[0] - ox, box_s[1] - oy, box_s[2] - ox, box_s[3] - oy),
                    start=start,
                    end=end,
                    fill=fill_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.arc(
                box_s, start=start, end=end, fill=fill_rgba, width=width_s
            )

    def pieslice(
        self,
        box: Sequence[float],
        start: float,
        end: float,
        fill: str | RGB | RGBA,
        outline: str | RGB | RGBA | None = None,
        width: float = 1,
    ) -> None:
        fill_rgba = rgba(fill)
        outline_rgba = rgba(outline) if outline is not None else None
        box_s = self._box(box)
        width_s = max(1, self._s(width))
        if self._needs_layer(fill_rgba, outline_rgba):
            self._alpha_layer(
                box_s,
                lambda d, ox, oy: d.pieslice(
                    (box_s[0] - ox, box_s[1] - oy, box_s[2] - ox, box_s[3] - oy),
                    start=start,
                    end=end,
                    fill=fill_rgba,
                    outline=outline_rgba,
                    width=width_s,
                ),
            )
        else:
            self.draw.pieslice(
                box_s,
                start=start,
                end=end,
                fill=fill_rgba,
                outline=outline_rgba,
                width=width_s,
            )

    # -- gradients / glows --------------------------------------------------
    def gradient_rect(
        self,
        box: Sequence[float],
        top: str | RGB,
        bottom: str | RGB,
        *,
        horizontal: bool = False,
        alpha: int = 255,
    ) -> None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        sw, sh = w * self.scale, h * self.scale
        top_rgb, bottom_rgb = hex_rgb(top), hex_rgb(bottom)
        if horizontal:
            t = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
            arr = np.zeros((sh, sw, 4), dtype=np.uint8)
            for i in range(3):
                arr[..., i] = (
                    top_rgb[i] + (bottom_rgb[i] - top_rgb[i]) * t
                ).astype(np.uint8)
        else:
            t = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
            arr = np.zeros((sh, sw, 4), dtype=np.uint8)
            for i in range(3):
                arr[..., i] = (
                    top_rgb[i] + (bottom_rgb[i] - top_rgb[i]) * t
                ).astype(np.uint8)
        arr[..., 3] = alpha
        layer = Image.fromarray(arr, "RGBA")
        self.image.alpha_composite(layer, (self._s(x0), self._s(y0)))

    def radial_glow(
        self,
        center: tuple[float, float],
        radius: float,
        color: str | RGB,
        *,
        max_alpha: int = 160,
        power: float = 2.0,
    ) -> None:
        size = max(4, int(radius * 2 * self.scale))
        yy, xx = np.mgrid[0:size, 0:size]
        cx = cy = size / 2
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2)
        alpha = np.clip(1.0 - dist, 0.0, 1.0) ** power * max_alpha
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        r, g, b = hex_rgb(color) if isinstance(color, str) else color
        arr[..., 0], arr[..., 1], arr[..., 2] = r, g, b
        arr[..., 3] = alpha.astype(np.uint8)
        layer = Image.fromarray(arr, "RGBA")
        px = self._s(center[0]) - size // 2
        py = self._s(center[1]) - size // 2
        self.image.alpha_composite(layer, (px, py))

    # -- text ---------------------------------------------------------------
    def font(self, path: Path | str, size: float) -> ImageFont.FreeTypeFont:
        key = (str(path), self._s(size))
        if key not in self._font_cache:
            try:
                self._font_cache[key] = ImageFont.truetype(str(path), self._s(size))
            except OSError:
                self._font_cache[key] = ImageFont.load_default()
        return self._font_cache[key]

    def text(
        self,
        position: tuple[float, float],
        value: str,
        *,
        font_path: Path | str,
        size: float,
        fill: str | RGB | RGBA,
        anchor: str = "mm",
        stroke_width: float = 0,
        stroke_fill: str | RGB | RGBA | None = None,
    ) -> None:
        fill_rgba = rgba(fill)
        stroke_rgba = rgba(stroke_fill) if stroke_fill is not None else None
        font = self.font(font_path, size)
        pos = (self._s(position[0]), self._s(position[1]))
        stroke_s = max(0, self._s(stroke_width))
        if self._needs_layer(fill_rgba, stroke_rgba):
            bbox = self.draw.textbbox(
                pos,
                value,
                font=font,
                anchor=anchor,
                stroke_width=stroke_s,
            )
            self._alpha_layer(
                bbox,
                lambda d, ox, oy: d.text(
                    (pos[0] - ox, pos[1] - oy),
                    value,
                    font=font,
                    fill=fill_rgba,
                    anchor=anchor,
                    stroke_width=stroke_s,
                    stroke_fill=stroke_rgba,
                ),
            )
        else:
            self.draw.text(
                pos,
                value,
                font=font,
                fill=fill_rgba,
                anchor=anchor,
                stroke_width=stroke_s,
                stroke_fill=stroke_rgba,
            )

    # -- layers -------------------------------------------------------------
    def soft_shadow(
        self,
        box: Sequence[float],
        *,
        color: str | RGB = "#000000",
        alpha: int = 80,
        blur: float = 12,
    ) -> None:
        layer = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer, "RGBA")
        draw.ellipse(self._box(box), fill=rgba(color, alpha))
        layer = layer.filter(ImageFilter.GaussianBlur(self._s(blur)))
        self.image.alpha_composite(layer)

    def composite(self, layer: Image.Image, offset: tuple[int, int] = (0, 0)) -> None:
        self.image.alpha_composite(layer, offset)

    def blur(self, radius: float) -> None:
        self.image = self.image.filter(ImageFilter.GaussianBlur(self._s(radius)))
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def crop_to_content(self) -> tuple[Image.Image, tuple[int, int, int, int]]:
        bbox = self.image.getbbox()
        if not bbox:
            return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), (0, 0, 1, 1)
        return self.image.crop(bbox), bbox

    def final(self) -> Image.Image:
        return self.image.resize(
            (self.width, self.height), Image.Resampling.LANCZOS
        )

    def save(self, path: Path, *, compress_level: int = 6) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.final().save(path, "PNG", compress_level=compress_level)
        return path


# ---------------------------------------------------------------------------
# Scene elements
# ---------------------------------------------------------------------------
def draw_cloud(
    canvas: Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    color: str = "#FFF8EC",
    shadow: str = "#E6D8C4",
    alpha: int = 235,
) -> None:
    """Fluffy cartoon cloud made from overlapping ellipses."""
    parts = [
        (-0.42, 0.10, 0.38, 0.62),
        (-0.16, -0.18, 0.34, 0.72),
        (0.10, -0.24, 0.38, 0.78),
        (0.34, 0.02, 0.30, 0.56),
        (-0.02, 0.16, 0.54, 0.52),
    ]
    for dx, dy, wf, hf in parts:
        canvas.ellipse(
            (
                x + dx * width - wf * width / 2,
                y + dy * height - hf * height / 2,
                x + dx * width + wf * width / 2,
                y + dy * height + hf * height / 2,
            ),
            fill=rgba(shadow, alpha),
        )
    for dx, dy, wf, hf in parts:
        canvas.ellipse(
            (
                x + dx * width - wf * width / 2,
                y + dy * height - hf * height / 2 - height * 0.06,
                x + dx * width + wf * width / 2,
                y + dy * height + hf * height / 2 - height * 0.06,
            ),
            fill=rgba(color, alpha),
        )


def draw_sun(
    canvas: Canvas,
    x: float,
    y: float,
    radius: float,
    *,
    color: str = "#FFD98A",
    glow: str = "#FFE9B8",
) -> None:
    canvas.radial_glow((x, y), radius * 2.8, glow, max_alpha=90, power=1.8)
    canvas.circle((x, y), radius, fill=color)
    canvas.circle(
        (x - radius * 0.18, y - radius * 0.18),
        radius * 0.55,
        fill=rgba("#FFF4D0", 110),
    )


def draw_hills(
    canvas: Canvas,
    base_y: float,
    *,
    color: str = "#7FA37A",
    outline: str = "#5E7F5B",
    seed: int = 4,
    layers: int = 3,
) -> None:
    rng = random.Random(seed)
    for layer in range(layers):
        y = base_y - layer * 46
        amp = 34 + layer * 14
        points = [(0, y + 200)]
        step = 120
        phase = rng.uniform(0, math.tau)
        for x in range(0, canvas.width + step, step):
            yy = y - math.sin(x / 420 + phase) * amp - math.sin(x / 170 + phase) * 8
            points.append((x, yy))
        points.append((canvas.width, y + 200))
        shade_color = mix(color, "#FFFFFF", layer * 0.10)
        canvas.polygon(points, fill=shade_color)
        canvas.line(points[1:-1], fill=rgba(outline, 90), width=3)


def draw_path(
    canvas: Canvas,
    points: Sequence[Sequence[float]],
    width: float,
    *,
    color: str = "#D8B07A",
    edge: str = "#B98B57",
) -> None:
    canvas.line(points, fill=rgba(edge, 220), width=width + 8)
    canvas.line(points, fill=rgba(color, 255), width=width)
    # Pebbles
    rng = random.Random(11)
    for i in range(1, len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        for _ in range(5):
            t = rng.random()
            x = x0 + (x1 - x0) * t + rng.uniform(-width * 0.3, width * 0.3)
            y = y0 + (y1 - y0) * t + rng.uniform(-width * 0.25, width * 0.25)
            r = rng.uniform(2.0, 4.5)
            canvas.ellipse((x - r, y - r, x + r, y + r), fill=rgba("#C49A68", 170))


def draw_grass_tuft(
    canvas: Canvas,
    x: float,
    y: float,
    scale: float,
    *,
    color: str = "#4F8A4B",
    dark: str = "#356B38",
) -> None:
    blades = [
        (-14, -26, -20, -4),
        (-7, -34, -6, -2),
        (0, -40, 3, -2),
        (8, -33, 12, -3),
        (15, -24, 20, -4),
    ]
    for x0, y0, x1, y1 in blades:
        canvas.line(
            [(x + x0 * scale, y + y1 * scale), (x + x1 * scale, y + y0 * scale)],
            fill=rgba(dark, 230),
            width=4 * scale,
        )
    for x0, y0, x1, y1 in blades:
        canvas.line(
            [(x + x0 * scale, y + y1 * scale), (x + x1 * scale, y + y0 * scale)],
            fill=rgba(color, 255),
            width=2.5 * scale,
        )


def draw_flower(
    canvas: Canvas,
    x: float,
    y: float,
    scale: float,
    *,
    petal: str = "#F2A6B8",
    center: str = "#F2C14E",
) -> None:
    canvas.line([(x, y), (x, y + 18 * scale)], fill=rgba("#3F7A3C"), width=2.5 * scale)
    for i in range(5):
        angle = math.tau * i / 5
        px = x + math.cos(angle) * 6 * scale
        py = y + math.sin(angle) * 6 * scale
        canvas.circle((px, py), 5.5 * scale, fill=petal)
    canvas.circle((x, y), 3.2 * scale, fill=center)


def draw_bird(
    canvas: Canvas,
    x: float,
    y: float,
    scale: float,
    *,
    color: str = "#3B3B46",
) -> None:
    canvas.arc(
        (x - 14 * scale, y - 8 * scale, x, y + 6 * scale),
        200,
        340,
        fill=rgba(color, 210),
        width=2.2 * scale,
    )
    canvas.arc(
        (x, y - 8 * scale, x + 14 * scale, y + 6 * scale),
        200,
        340,
        fill=rgba(color, 210),
        width=2.2 * scale,
    )


def draw_banyan_tree(
    canvas: Canvas,
    x: float,
    ground_y: float,
    scale: float,
    *,
    seed: int = 7,
) -> None:
    rng = random.Random(seed)
    trunk = "#6B4328"
    trunk_dark = "#4A2C18"
    trunk_light = "#8A5A36"
    leaf_dark = "#2F5D3A"
    leaf_mid = "#3F7A45"
    leaf_light = "#5E9B55"

    # Ground shadow
    canvas.soft_shadow(
        (x - 330 * scale, ground_y - 30 * scale, x + 330 * scale, ground_y + 40 * scale),
        alpha=90,
        blur=20,
    )

    # Roots
    for dx, spread in [(-130, 150), (-60, 108), (0, 88), (60, 108), (130, 150)]:
        canvas.polygon(
            [
                (x + dx * scale - 15 * scale, ground_y + 10 * scale),
                (x + dx * scale + 15 * scale, ground_y + 10 * scale),
                (x + dx * scale + spread * 0.35 * scale, ground_y - 70 * scale),
                (x + dx * scale + 9 * scale, ground_y - 190 * scale),
                (x + dx * scale - 9 * scale, ground_y - 190 * scale),
            ],
            fill=trunk_dark,
        )

    # Main trunk
    canvas.polygon(
        [
            (x - 78 * scale, ground_y + 8 * scale),
            (x + 78 * scale, ground_y + 8 * scale),
            (x + 52 * scale, ground_y - 300 * scale),
            (x + 20 * scale, ground_y - 430 * scale),
            (x - 30 * scale, ground_y - 420 * scale),
            (x - 56 * scale, ground_y - 300 * scale),
        ],
        fill=trunk,
        outline=trunk_dark,
        width=3,
    )
    canvas.polygon(
        [
            (x - 20 * scale, ground_y - 20 * scale),
            (x + 22 * scale, ground_y - 20 * scale),
            (x + 12 * scale, ground_y - 300 * scale),
            (x - 8 * scale, ground_y - 330 * scale),
        ],
        fill=trunk_light,
    )
    # Bark lines
    for i in range(6):
        yy = ground_y - 40 * scale - i * 46 * scale
        canvas.line(
            [
                (x - 40 * scale + rng.uniform(-6, 6) * scale, yy),
                (x - 8 * scale, yy - 20 * scale),
                (x + 28 * scale, yy - 8 * scale),
            ],
            fill=rgba(trunk_dark, 140),
            width=2.2 * scale,
        )

    # Branches
    branches = [
        ((-20, -360), (-190, -530), 34),
        ((10, -380), (170, -545), 32),
        ((-10, -420), (-80, -610), 26),
        ((20, -420), (80, -620), 24),
        ((-30, -350), (-250, -445), 22),
        ((30, -350), (250, -455), 22),
    ]
    for (sx, sy), (ex, ey), width in branches:
        canvas.line(
            [(x + sx * scale, ground_y + sy * scale), (x + ex * scale, ground_y + ey * scale)],
            fill=trunk_dark,
            width=(width + 6) * scale,
        )
        canvas.line(
            [(x + sx * scale, ground_y + sy * scale), (x + ex * scale, ground_y + ey * scale)],
            fill=trunk,
            width=width * scale,
        )

    # Canopy clusters
    canopy_center = (x, ground_y - 700 * scale)
    clusters = []
    for i in range(34):
        angle = rng.uniform(0, math.tau)
        radius = rng.uniform(0, 330) * scale
        cx = canopy_center[0] + math.cos(angle) * radius * 1.25
        cy = canopy_center[1] + math.sin(angle) * radius * 0.60
        r = rng.uniform(70, 150) * scale
        clusters.append((cx, cy, r))
    clusters.sort(key=lambda item: item[1])
    for cx, cy, r in clusters:
        canvas.circle((cx, cy), r, fill=rgba(leaf_dark, 245))
    for cx, cy, r in clusters:
        canvas.circle(
            (cx - r * 0.12, cy - r * 0.16),
            r * 0.86,
            fill=rgba(leaf_mid, 245),
        )
    for cx, cy, r in clusters:
        if rng.random() < 0.75:
            canvas.circle(
                (cx - r * 0.24, cy - r * 0.28),
                r * 0.48,
                fill=rgba(leaf_light, 170),
            )

    # Low skirt of leaves hides the branch tips
    for dx, dy, r in [
        (-235, -452, 104),
        (-150, -500, 122),
        (0, -470, 132),
        (150, -500, 122),
        (238, -452, 104),
    ]:
        canvas.circle((x + dx * scale, ground_y + dy * scale), r * scale, fill=rgba(leaf_dark, 245))
        canvas.circle(
            (x + (dx - 8) * scale, ground_y + (dy - 10) * scale),
            r * 0.86 * scale,
            fill=rgba(leaf_mid, 245),
        )
        canvas.circle(
            (x + (dx - 20) * scale, ground_y + (dy - 24) * scale),
            r * 0.42 * scale,
            fill=rgba(leaf_light, 150),
        )

    # Aerial roots
    for i in range(10):
        rx = x + rng.uniform(-255, 255) * scale
        top = ground_y - rng.uniform(470, 650) * scale
        bottom = ground_y - rng.uniform(0, 70) * scale
        sway = rng.uniform(-10, 10) * scale
        canvas.line(
            [
                (rx, top),
                (rx + sway, (top + bottom) / 2),
                (rx - sway * 0.4, bottom),
            ],
            fill=rgba(trunk_dark, 140),
            width=rng.uniform(1.4, 2.8) * scale,
        )


def draw_hut(
    canvas: Canvas,
    x: float,
    ground_y: float,
    scale: float,
    *,
    wall: str = "#D9A066",
    wall_dark: str = "#B97B45",
    roof: str = "#B65A3A",
    roof_dark: str = "#8E3F28",
    door: str = "#5A3422",
    accent: str = "#F2C14E",
    flip: bool = False,
) -> None:
    direction = -1 if flip else 1
    # Shadow
    canvas.soft_shadow(
        (x - 150 * scale, ground_y - 12 * scale, x + 150 * scale, ground_y + 26 * scale),
        alpha=70,
        blur=14,
    )
    # Wall
    canvas.rounded_rect(
        (x - 120 * scale, ground_y - 190 * scale, x + 120 * scale, ground_y + 4 * scale),
        10 * scale,
        fill=wall,
        outline=wall_dark,
        width=3,
    )
    # Mud texture
    rng = random.Random(int(x) + 31)
    for _ in range(14):
        px = x + rng.uniform(-105, 105) * scale
        py = ground_y - rng.uniform(20, 175) * scale
        canvas.ellipse(
            (px - 8 * scale, py - 3 * scale, px + 8 * scale, py + 3 * scale),
            fill=rgba(wall_dark, 45),
        )
    # Roof
    roof_pts = [
        (x - 158 * scale, ground_y - 176 * scale),
        (x + 158 * scale, ground_y - 176 * scale),
        (x + 92 * scale, ground_y - 286 * scale),
        (x - 92 * scale, ground_y - 286 * scale),
    ]
    canvas.polygon(roof_pts, fill=roof, outline=roof_dark, width=3)
    # Thatch lines
    for i in range(1, 7):
        t = i / 7
        y = ground_y - 176 * scale - t * 104 * scale
        half = 158 * scale * (1 - t * 0.42)
        canvas.line(
            [(x - half, y), (x + half, y)],
            fill=rgba(roof_dark, 120),
            width=2.2 * scale,
        )
    # Roof edge
    canvas.line(
        [(x - 162 * scale, ground_y - 176 * scale), (x + 162 * scale, ground_y - 176 * scale)],
        fill=rgba(roof_dark, 230),
        width=5 * scale,
    )
    # Door
    door_x = x + direction * 20 * scale
    canvas.rounded_rect(
        (
            door_x - 34 * scale,
            ground_y - 116 * scale,
            door_x + 34 * scale,
            ground_y + 4 * scale,
        ),
        16 * scale,
        fill=door,
        outline=shade(door, 0.7),
        width=3,
    )
    canvas.circle((door_x + 20 * scale, ground_y - 58 * scale), 4 * scale, fill=accent)
    # Window
    wx = x - direction * 68 * scale
    canvas.rounded_rect(
        (wx - 22 * scale, ground_y - 150 * scale, wx + 22 * scale, ground_y - 104 * scale),
        4 * scale,
        fill="#3E2A1C",
        outline="#7A4A2A",
        width=2,
    )
    canvas.line(
        [(wx, ground_y - 150 * scale), (wx, ground_y - 104 * scale)],
        fill=rgba("#D9A066", 220),
        width=3 * scale,
    )
    canvas.line(
        [(wx - 22 * scale, ground_y - 127 * scale), (wx + 22 * scale, ground_y - 127 * scale)],
        fill=rgba("#D9A066", 220),
        width=3 * scale,
    )
    # Pots
    for dx, r in [(-92, 14), (-72, 10)]:
        canvas.ellipse(
            (
                x + dx * scale - r * scale,
                ground_y - r * 1.5 * scale,
                x + dx * scale + r * scale,
                ground_y + r * 0.2 * scale,
            ),
            fill="#A9542F",
            outline="#74351D",
            width=2,
        )


def draw_well(canvas: Canvas, x: float, ground_y: float, scale: float) -> None:
    canvas.soft_shadow(
        (x - 90 * scale, ground_y - 10 * scale, x + 90 * scale, ground_y + 22 * scale),
        alpha=70,
        blur=10,
    )
    canvas.ellipse(
        (x - 74 * scale, ground_y - 36 * scale, x + 74 * scale, ground_y + 8 * scale),
        fill="#9A9A8E",
        outline="#6E6E64",
        width=3,
    )
    canvas.ellipse(
        (x - 56 * scale, ground_y - 30 * scale, x + 56 * scale, ground_y - 2 * scale),
        fill="#2E4A52",
        outline="#4E6E76",
        width=2,
    )
    # Posts and roof
    canvas.line(
        [(x - 64 * scale, ground_y - 30 * scale), (x - 64 * scale, ground_y - 150 * scale)],
        fill="#6B4328",
        width=9 * scale,
    )
    canvas.line(
        [(x + 64 * scale, ground_y - 30 * scale), (x + 64 * scale, ground_y - 150 * scale)],
        fill="#6B4328",
        width=9 * scale,
    )
    canvas.polygon(
        [
            (x - 100 * scale, ground_y - 148 * scale),
            (x + 100 * scale, ground_y - 148 * scale),
            (x + 60 * scale, ground_y - 196 * scale),
            (x - 60 * scale, ground_y - 196 * scale),
        ],
        fill="#B65A3A",
        outline="#8E3F28",
        width=3,
    )
    canvas.line(
        [(x - 64 * scale, ground_y - 120 * scale), (x + 64 * scale, ground_y - 120 * scale)],
        fill="#8A5A36",
        width=5 * scale,
    )
    canvas.line(
        [(x, ground_y - 120 * scale), (x, ground_y - 46 * scale)],
        fill="#C9A227",
        width=2.5 * scale,
    )


def draw_field_rows(
    canvas: Canvas,
    y_start: float,
    y_end: float,
    *,
    color_a: str = "#7FB069",
    color_b: str = "#A8C97F",
    seed: int = 3,
) -> None:
    rng = random.Random(seed)
    rows = 7
    for i in range(rows):
        t = i / max(1, rows - 1)
        y = y_start + (y_end - y_start) * t
        pts = []
        for x in range(-40, canvas.width + 80, 90):
            pts.append((x, y + math.sin(x / 260 + i) * 8 + rng.uniform(-3, 3)))
        canvas.line(pts, fill=rgba(color_a if i % 2 == 0 else color_b, 160), width=3)
        for x in range(0, canvas.width, 64):
            yy = y + math.sin(x / 260 + i) * 8
            canvas.line(
                [(x, yy), (x + 5, yy - 18 - rng.uniform(0, 10))],
                fill=rgba("#4F8A4B", 120),
                width=2,
            )


# ---------------------------------------------------------------------------
# Texture / post
# ---------------------------------------------------------------------------
def add_grain(image: Image.Image, strength: float = 7.0, seed: int = 5) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(image.convert("RGBA"), dtype=np.int16)
    noise = rng.normal(0, strength, arr.shape[:2]).astype(np.int16)
    arr[..., :3] = np.clip(arr[..., :3] + noise[..., None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def add_vignette(image: Image.Image, strength: float = 110.0) -> Image.Image:
    w, h = image.size
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    alpha = np.clip((dist - 0.35) / 0.75, 0, 1) ** 1.8 * strength
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    overlay[..., 3] = alpha.astype(np.uint8)
    return Image.alpha_composite(image.convert("RGBA"), Image.fromarray(overlay, "RGBA"))


def make_vignette(width: int, height: int, strength: int = 100) -> Image.Image:
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = width / 2, height / 2
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    alpha = np.clip((dist - 0.42) / 0.68, 0, 1) ** 1.7 * strength
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(overlay, "RGBA")
