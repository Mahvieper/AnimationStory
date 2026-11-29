"""Subtitle authoring.

Two outputs are produced:

* an ASS file (kept for editing/export), and
* one transparent PNG cue per line, shaped with HarfBuzz and rasterised with
  FreeType (see :mod:`src.text_shaper`), which masters burn in as overlays.

The overlay path is used for burn-in because this FFmpeg's libass build (and
stock Pillow) do no complex-script shaping, so Devanagari came out as isolated
matras around dotted circles.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from . import config
from .text_shaper import render_cue
from .timeline import StoryTimeline
from .utils import get_logger

DEVANAGARI_FONT = "Noto Sans Devanagari"
LATIN_FONT = "Poppins"


def _bgr(hex_color: str, alpha: int = 0) -> str:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        value = "FFFFFF"
    rr, gg, bb = value[0:2], value[2:4], value[4:6]
    return f"&H{alpha:02X}{bb}{gg}{rr}"


def _timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:d}:{minutes:02d}:{secs:05.2f}"


def _escape(text: str) -> str:
    return (
        text.replace("\\", "")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def _wrap(text: str, width: int) -> list[str]:
    lines = textwrap.wrap(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return lines or [text]


def build_ass(
    timeline: StoryTimeline,
    out_path: Path,
    *,
    enabled: bool = True,
) -> Path | None:
    logger = get_logger()
    if not enabled:
        return None

    language = timeline.storyboard.language
    devanagari = language == "hi"
    font = DEVANAGARI_FONT if devanagari else LATIN_FONT
    style = config.SUBTITLE
    text_size = style["text_size"] + (2 if devanagari else 0)
    wrap_width = 40 if devanagari else 50
    margin_lr = max(80, (config.VIDEO_WIDTH - style["max_width"]) // 2)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.VIDEO_WIDTH}
PlayResY: {config.VIDEO_HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Dialogue,{font},{text_size},{_bgr('#FFFFFF')},{_bgr('#FFFFFF')},{_bgr('#1A1208')},{_bgr('#000000', 0x3A)},-1,0,0,0,100,100,0.4,0,3,16,0,2,{margin_lr},{margin_lr},{style['bottom_margin']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    for scene in timeline.scenes:
        base = timeline.scene_start(scene.index)
        for clip in scene.clips:
            start = base + clip.start
            end = base + clip.end
            if end - start < 0.15:
                end = start + 0.15
            accent = _bgr(clip.profile.get("accent", "#F2C14E"))
            name = _escape(clip.display_name)
            body = _escape(clip.text)
            wrapped = _wrap(body, wrap_width)
            if clip.is_narration:
                # The storyteller has no character tag; italic body only.
                text = "{\\fad(140,140)\\i1}" + "\\N".join(wrapped)
            else:
                text = (
                    f"{{\\fad(140,140)\\b1\\c{accent}}}{name}:{{\\b0\\c&H00FFFFFF&}}"
                    + "\\N"
                    + "\\N".join(wrapped)
                )
            events.append(
                "Dialogue: 0,"
                f"{_timestamp(start)},{_timestamp(end)},Dialogue,{name},0,0,0,,{text}"
            )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    logger.info("Subtitles: %s (%d cues)", out_path.name, len(events))
    return out_path


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = (hex_color or "#F2C14E").lstrip("#")
    if len(value) != 6:
        value = "F2C14E"
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def build_cue_images(
    timeline: StoryTimeline,
    out_dir: Path,
    *,
    enabled: bool = True,
) -> list[tuple[float, float, Path]]:
    """Pre-render every dialogue cue as a transparent PNG overlay."""
    logger = get_logger()
    if not enabled:
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cues: list[tuple[float, float, Path]] = []
    for scene in timeline.scenes:
        base = timeline.scene_start(scene.index)
        for clip in scene.clips:
            start = base + clip.start
            end = max(base + clip.end, start + 0.15)
            image = out_dir / f"cue_{len(cues) + 1:03d}.png"
            render_cue(
                clip.text,
                "" if clip.is_narration else clip.display_name,
                _rgb(clip.profile.get("accent", "#F2C14E")),
                image,
            )
            cues.append((start, end, image))
    logger.info("Subtitle cues: %d overlays", len(cues))
    return cues
