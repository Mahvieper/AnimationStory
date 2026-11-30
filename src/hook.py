"""Cold-open hook shot: the first frame a viewer ever sees.

YouTube decides a click from a still frame and then keeps the viewer with the
first second of motion, so the two have to be the same thing.  This module
renders a short, silent-stinger opening shot built from the film's own scene 1
art: a tight close-up of the lead character with a deliberately open mouth, a
high-contrast grade, and one or two words held under the chin.

The resulting clip is prepended to the master in ``video_assembler.assemble``
and its very first frame is saved as ``thumbnail.jpg``, which makes the hover
transition (still -> playing video) seamless.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import config
from .animator import CharState, SceneRenderer, Shot, _intermediate_args
from .text_shaper import _outlined, _text_mask, font_for
from .timeline import SceneTimeline, StoryTimeline
from .utils import get_logger

HOOK_SECONDS = 1.9

# One or two words, never a sentence: the picture carries the story.
_STINGERS = {
    "hi": {
        "suspense": "रुको!",
        "mystery": "कौन?",
        "tense": "खतरा!",
        "sad": "अरे नहीं!",
        "festival": "देखो!",
        "celebration": "देखो!",
        "day": "रुको!",
        "morning": "अरे!",
        "evening": "रुको!",
        "night": "कौन?",
    },
    "hinglish": {
        "suspense": "Ruko!",
        "mystery": "Kaun?",
        "tense": "Khatra!",
        "sad": "Arre nahi!",
        "festival": "Dekho!",
        "celebration": "Dekho!",
        "day": "Ruko!",
        "morning": "Arre!",
        "evening": "Ruko!",
        "night": "Kaun?",
    },
    "en": {
        "suspense": "STOP!",
        "mystery": "WHO?",
        "tense": "LOOK OUT!",
        "sad": "OH NO!",
        "festival": "LOOK!",
        "celebration": "LOOK!",
        "day": "WAIT!",
        "morning": "HEY!",
        "evening": "WAIT!",
        "night": "WHO?",
    },
}

_SUSPENSE_WORDS = ("suspense", "mystery", "thriller", "horror", "scary", "रहस्य", "सस्पेंस", "डर")


@dataclass
class HookShot:
    video: Path
    audio: Path
    frame: Path
    seconds: float
    text: str


def hero_of(scene: SceneTimeline) -> str:
    """The character the hook should show: first person who actually speaks."""
    for clip in scene.clips:
        if clip.is_narration:
            continue
        return clip.speaker
    for placement in scene.scene.characters_on_stage:
        return placement.name
    return ""


def stinger_for(storyboard, scene: SceneTimeline) -> str:
    """Pick the 1-2 word hook line; storyboards may set it explicitly."""
    explicit = str(getattr(storyboard, "hook", "") or "").strip()
    if explicit:
        return " ".join(explicit.split()[:3])

    language = str(getattr(storyboard, "language", "hi") or "hi")
    shelf = _STINGERS.get(language) or _STINGERS["hi"]
    style = f"{getattr(storyboard, 'style', '')} {scene.scene.setting} {scene.scene.mood}".lower()
    if any(word in style for word in _SUSPENSE_WORDS):
        mood = "suspense"
    else:
        mood = scene.scene.mood if scene.scene.mood in shelf else "day"
    return shelf.get(mood, shelf["day"])


def _widest_mouth(hero: str) -> str:
    """The rig's most open mouth shape: reads as a shout on a phone."""
    folder = config.CHARACTERS_DIR / hero
    best, best_area = "A", 0
    for path in sorted(folder.glob("mouth_*.png")):
        try:
            with Image.open(path) as sprite:
                box = sprite.getbbox()
        except OSError:
            continue
        if not box:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area > best_area:
            best, best_area = path.stem.split("_", 1)[1], area
    return best


def _grade(image: Image.Image) -> Image.Image:
    """Punch the colours so the frame survives a crowded mobile feed."""
    image = ImageEnhance.Contrast(image).enhance(1.16)
    image = ImageEnhance.Color(image).enhance(1.14)
    # The close shot is blown up past its native pixels, so recover the edges
    # that a phone screen would otherwise smear away.
    image = image.filter(ImageFilter.UnsharpMask(radius=2.4, percent=115, threshold=2))
    width, height = image.size
    vignette = Image.new("L", (width, height), 0)
    ImageDraw.Draw(vignette).ellipse(
        (-width * 0.22, -height * 0.30, width * 1.22, height * 1.30), fill=255
    )
    vignette = vignette.filter(ImageFilter.GaussianBlur(width * 0.06))
    dark = Image.new("RGB", (width, height), (6, 8, 14))
    return Image.composite(image, dark, vignette)


def _text_layer(text: str, size: int) -> Image.Image | None:
    mask, _baseline, _pad = _text_mask(text, str(font_for(text)), int(size))
    box = mask.getbbox()
    if not box:
        return None
    mask = mask.crop(box)
    return _outlined(mask, (255, 211, 77, 255), (12, 9, 4, 235), outline_px=4)


def _stamp_stinger(frame: Image.Image, text: str) -> Image.Image:
    """One short word, big, bottom-left, with a hard outline (no plate)."""
    if not text:
        return frame
    width, height = frame.size
    layer = _text_layer(text, 132)
    if layer is None:
        return frame
    max_width = int(width * 0.72)
    if layer.width > max_width:
        scale = max_width / layer.width
        layer = layer.resize(
            (max_width, max(1, int(layer.height * scale))), Image.Resampling.LANCZOS
        )
    frame = frame.copy()
    frame.alpha_composite(
        layer,
        (int(width * 0.055), int(height - layer.height - height * 0.085)),
    )
    return frame


def _tight_crop(image: Image.Image, zoom: float) -> Image.Image:
    """Second crop on top of the renderer's close shot: head-and-shoulders."""
    width, height = image.size
    crop_w = width / zoom
    crop_h = height / zoom
    cx = width * 0.5
    cy = height * (0.40 - 0.012 * (zoom - 1.15))
    left = max(0, int(cx - crop_w / 2))
    top = max(0, int(cy - crop_h / 2))
    box = (left, top, left + int(crop_w), top + int(crop_h))
    return image.crop(box).resize(
        (config.VIDEO_WIDTH, config.VIDEO_HEIGHT), Image.Resampling.LANCZOS
    )


def _build_audio(out_path: Path, seconds: float) -> Path:
    """A gasp + whoosh sting: enough motion to feel alive on hover."""
    sfx = config.BASE_DIR / "assets" / "audio" / "sfx"
    gasp = sfx / "gasp.wav"
    whoosh = sfx / "whoosh.wav"
    thud = sfx / "thud.wav"
    inputs: list[str] = []
    chains: list[str] = []
    for index, (path, gain, delay) in enumerate(
        ((gasp, 1.0, 0), (thud, 0.7, 0), (whoosh, 0.6, 140))
    ):
        if not path.is_file():
            continue
        inputs.extend(["-i", str(path)])
        chains.append(
            f"[{index}:a]aformat=sample_fmts=fltp:sample_rates=48000:"
            f"channel_layouts=stereo,volume={gain},adelay={delay}|{delay}[s{index}]"
        )
    if not chains:
        return Path()
    mix = "".join(f"[s{index}]" for index in range(len(chains)))
    graph = ";".join(chains) + (
        f";{mix}amix=inputs={len(chains)}:duration=longest:normalize=0,"
        f"alimiter=limit=0.92,apad,atrim=0:{seconds:.3f}[out]"
    )
    command = [
        config.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        *inputs, "-filter_complex", graph, "-map", "[out]",
        "-ar", "48000", "-ac", "2", str(out_path),
    ]
    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return out_path


def _encode_video(frames: list[Image.Image], out_path: Path) -> Path:
    with tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False) as handle:
        log_path = Path(handle.name)
    command = [
        config.FFMPEG, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}",
        "-r", str(config.FPS), "-i", "-", "-an",
        *_intermediate_args(), "-movflags", "+faststart", str(out_path),
    ]
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_file
        )
        assert process.stdin is not None
        try:
            for frame in frames:
                process.stdin.write(frame.convert("RGB").tobytes())
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
        if process.wait() != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Hook encode failed:\n{tail}")
    log_path.unlink(missing_ok=True)
    return out_path


def build_hook(
    timeline: StoryTimeline,
    folder: Path,
    *,
    seconds: float = HOOK_SECONDS,
    force: bool = False,
) -> HookShot:
    """Render the cold open and its poster frame."""
    logger = get_logger()
    scene = timeline.scenes[0]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = stinger_for(timeline.storyboard, scene)
    seconds = max(0.8, min(float(seconds), scene.duration * 0.45))
    video = folder / "hook.mp4"
    audio = folder / "hook.wav"
    frame_path = folder / "hook_frame.png"

    if video.is_file() and audio.is_file() and frame_path.is_file() and not force:
        logger.info("Reusing hook shot: %s", video.name)
        return HookShot(video, audio, frame_path, seconds, text)

    hero = hero_of(scene)
    renderer = SceneRenderer(scene)
    if hero not in renderer.char_by_name:
        hero = next(iter(renderer.char_by_name), "")
    if not hero:
        raise RuntimeError("Hook shot needs at least one character on stage")

    # One close-up, held for the whole sting, with the lead's mouth wide open
    # and nobody blinking: the still has to read as a shout.
    renderer.shots = [Shot(0.0, max(seconds + 0.5, scene.duration), "close", (hero,))]
    renderer.force_states = {
        name: CharState(blink=False)
        for name in renderer.char_by_name
    }
    renderer.force_states[hero] = CharState(
        speaking=True,
        mouth=_widest_mouth(hero),
        blink=False,
        gesture_weight=0.8,
    )

    logger.info("Rendering hook shot: %s, %s", hero, text)
    frames: list[Image.Image] = []
    count = max(1, int(round(seconds * config.FPS)))
    for index in range(count):
        progress = index / max(1, count - 1)
        zoom = 1.30 + 0.10 * progress
        image = _tight_crop(renderer.frame(index / config.FPS), zoom)
        image = _grade(image).convert("RGBA")
        image = _stamp_stinger(image, text)
        frames.append(image)

    _encode_video(frames, video)
    if not _build_audio(audio, seconds).is_file():
        # Silent fallback keeps the pipeline usable without SFX assets.
        _silence(audio, seconds)
    frames[0].convert("RGB").save(frame_path, "PNG")
    logger.info("Hook ready: %ss", f"{seconds:.2f}")
    return HookShot(video, audio, frame_path, seconds, text)


def _silence(out_path: Path, seconds: float) -> None:
    subprocess.run(
        [
            config.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", f"{seconds:.3f}", str(out_path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
