"""1080p30 puppet animator.

Renders each scene as a sequence of composited frames:

    background plate
      -> characters (body / arms / head / eyes / mouth)
      -> foreground grass layer
      -> pollen particles
      -> warm colour grade + vignette
      -> camera crop / zoom / pan
      -> raw RGB frames piped straight into FFmpeg

The renderer is deliberately deterministic: the same timeline always yields
the same frames, which keeps lip-sync and subtitles aligned.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from . import config
from .art import hex_rgb
from .lipsync_engine import mouth_at
from .props import PROP_HEIGHT, prop_sprite
from .timeline import DialogueClip, SceneTimeline
from .utils import get_logger

OVERSCAN = 1.2
# Seconds a cutout takes to swing from one profile to the other.
TURN_SECONDS = 0.16
# Whole-figure height by age, so a child is not the same size as an adult.
AGE_HEIGHT = {"child": 0.72, "young": 1.0, "middle": 0.98, "elder": 0.93}
MAX_ZOOM = 1.12
ARM_POSES = ("idle", "wave", "point", "explain")
GESTURE_ARMS: dict[str, tuple[str, str]] = {
    "idle": ("idle", "idle"),
    "wave": ("idle", "wave"),
    "point": ("idle", "point"),
    "explain": ("idle", "explain"),
    "explain_both": ("explain", "explain"),
    "nod": ("idle", "idle"),
    "shrug": ("explain", "explain"),
}


# ---------------------------------------------------------------------------
# Small maths helpers
# ---------------------------------------------------------------------------
def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _hash01(*parts: object) -> float:
    text = "|".join(str(p) for p in parts)
    value = 2166136261
    for char in text:
        value ^= ord(char)
        value = (value * 16777619) & 0xFFFFFFFF
    return (value % 10000) / 10000.0


def composite_clipped(dst: Image.Image, src: Image.Image, pos: tuple[int, int]) -> None:
    """alpha_composite that tolerates negative / overflowing offsets."""
    x, y = int(pos[0]), int(pos[1])
    sx = max(0, -x)
    sy = max(0, -y)
    if sx >= src.width or sy >= src.height:
        return
    dx = max(0, x)
    dy = max(0, y)
    w = min(src.width - sx, dst.width - dx)
    h = min(src.height - sy, dst.height - dy)
    if w <= 0 or h <= 0:
        return
    dst.alpha_composite(src.crop((sx, sy, sx + w, sy + h)), (dx, dy))


def _with_alpha(image: Image.Image, weight: float) -> Image.Image:
    if weight >= 0.999:
        return image
    out = image.copy()
    alpha = out.getchannel("A").point(lambda v: int(v * weight + 0.5))
    out.putalpha(alpha)
    return out


# ---------------------------------------------------------------------------
# Rig loading
# ---------------------------------------------------------------------------
class Rig:
    """Lazily loads and rescales one character's layer set."""

    _CACHE_LIMIT = 24

    def __init__(self, name: str) -> None:
        folder = config.CHARACTERS_DIR / name
        rig_path = folder / "rig.json"
        if not rig_path.exists():
            raise FileNotFoundError(f"Missing rig for character '{name}': {rig_path}")
        self.folder = folder
        self.data = json.loads(rig_path.read_text(encoding="utf-8"))
        self.name = name
        self.canvas_w, self.canvas_h = self.data["canvas"]
        self.head_anchor = tuple(self.data["head_anchor"])
        self.head_size = tuple(self.data["head_size"])
        self._layers: dict[str, Image.Image] = {}
        self._scaled: OrderedDict[tuple, Image.Image] = OrderedDict()
        self._alpha_cache: OrderedDict[tuple, Image.Image] = OrderedDict()
        self.soles_y = self._measure_soles()

    def _measure_soles(self) -> float:
        """The y of the actual soles in the body layer.

        Hand-drawn and sliced rigs both leave a little transparent padding
        under the feet, and it is not always the same.  Measuring the alpha
        lets the animator put the soles exactly on the planned floor line
        instead of assuming a fixed canvas inset.
        """
        try:
            bbox = self.layer(self.data["body"]).getchannel("A").getbbox()
        except Exception:  # noqa: BLE001 - broken layer, use the rig hint
            bbox = None
        if bbox:
            return float(min(self.canvas_h, bbox[3]))
        return float(self.data.get("foot_y") or (self.canvas_h - 25))

    def layer(self, key: str) -> Image.Image:
        if key not in self._layers:
            self._layers[key] = Image.open(self.folder / key).convert("RGBA")
        return self._layers[key]

    def body(self) -> Image.Image:
        return self.layer(self.data["body"])

    def hair(self) -> Image.Image | None:
        key = self.data.get("hair")
        return self.layer(key) if key else None

    def head(self) -> Image.Image:
        return self.layer(self.data["head"])

    def eyes(self, closed: bool) -> Image.Image:
        return self.layer(self.data["eyes"]["closed" if closed else "open"])

    def mouth(self, shape: str) -> Image.Image:
        table = self.data["mouths"]
        return self.layer(table.get(shape, table["X"]))

    def arm(self, side: str, pose: str) -> Image.Image:
        table = self.data["arms"][side]
        return self.layer(table.get(pose, table["idle"]))

    def scaled(self, image: Image.Image, scale: float, key: tuple) -> Image.Image:
        cache_key = (key, round(scale, 5))
        if cache_key in self._scaled:
            self._scaled.move_to_end(cache_key)
            return self._scaled[cache_key]
        size = (
            max(1, int(round(image.width * scale))),
            max(1, int(round(image.height * scale))),
        )
        scaled = image.resize(size, Image.Resampling.LANCZOS)
        self._scaled[cache_key] = scaled
        while len(self._scaled) > self._CACHE_LIMIT:
            self._scaled.popitem(last=False)
        return scaled

    def blended(self, a: Image.Image, b: Image.Image, weight: float, key: tuple) -> Image.Image:
        level = round(weight * 4) / 4
        if level <= 0:
            return a
        if level >= 1:
            return b
        cache_key = (key, level)
        if cache_key in self._alpha_cache:
            self._alpha_cache.move_to_end(cache_key)
            return self._alpha_cache[cache_key]
        blended = Image.blend(a, b, level)
        self._alpha_cache[cache_key] = blended
        while len(self._alpha_cache) > self._CACHE_LIMIT:
            self._alpha_cache.popitem(last=False)
        return blended

    def faded(self, image: Image.Image, weight: float, key: tuple) -> Image.Image:
        level = round(weight * 4) / 4  # 0, .25, .5, .75, 1
        if level <= 0:
            return None  # type: ignore[return-value]
        if level >= 1:
            return image
        cache_key = (key, level)
        if cache_key in self._alpha_cache:
            self._alpha_cache.move_to_end(cache_key)
            return self._alpha_cache[cache_key]
        faded = _with_alpha(image, level)
        self._alpha_cache[cache_key] = faded
        while len(self._alpha_cache) > self._CACHE_LIMIT:
            self._alpha_cache.popitem(last=False)
        return faded


# ---------------------------------------------------------------------------
# Per-character animation state
# ---------------------------------------------------------------------------
@dataclass
class CharState:
    speaking: bool = False
    mouth: str = "X"
    blink: bool = False
    left_pose: str = "idle"
    right_pose: str = "idle"
    gesture_weight: float = 0.0
    arm_bob: float = 0.0
    nod: float = 0.0


def _blink_state(t: float, phase: float, offset_phase: float) -> bool:
    period = 2.6 + 3.4 * phase
    offset = offset_phase * 23.0
    u = (t + offset) / period
    frac = u - math.floor(u)
    if frac < 0.085:
        return True
    return 0.20 <= frac < 0.26 and phase > 0.55


def _gesture_state(clips: Iterable[DialogueClip], speaker: str, t: float) -> tuple[str, str, float, float]:
    for clip in clips:
        if clip.speaker != speaker:
            continue
        if t < clip.start - 0.32 or t > clip.end + 0.45:
            continue
        if t < clip.start:
            weight = smoothstep((t - (clip.start - 0.32)) / 0.32)
        elif t <= clip.end:
            weight = 1.0
        else:
            weight = 1.0 - smoothstep((t - clip.end) / 0.45)
        left, right = GESTURE_ARMS.get(clip.gesture, ("idle", "idle"))
        bob = 0.0
        if clip.gesture == "wave":
            bob = math.sin(2 * math.pi * 5.5 * t)
        nod = 0.0
        if clip.gesture == "nod":
            nod = max(0.0, math.sin(2 * math.pi * 2.2 * t))
        return left, right, weight, bob if right == "wave" else (bob if left == "wave" else nod)
    return "idle", "idle", 0.0, 0.0


def _state_for(
    placement_name: str,
    clips: list[DialogueClip],
    t: float,
    phase: float,
    offset_phase: float = 0.0,
) -> CharState:
    state = CharState()
    state.blink = _blink_state(t, phase, offset_phase)
    for clip in clips:
        if clip.speaker != placement_name:
            continue
        if clip.start - 0.02 <= t <= clip.end + 0.02:
            state.speaking = True
            state.mouth = mouth_at(clip.cues, t - clip.start)
            break
    left, right, weight, extra = _gesture_state(clips, placement_name, t)
    state.left_pose, state.right_pose = left, right
    state.gesture_weight = weight
    if right == "wave" or left == "wave":
        state.arm_bob = extra
    else:
        state.nod = extra
    return state


# ---------------------------------------------------------------------------
# Character on stage
# ---------------------------------------------------------------------------
class CharInstance:
    def __init__(self, placement, rig: Rig, scene: SceneTimeline, base_size: tuple[int, int]):
        self.placement = placement
        self.rig = rig
        self.name = placement.name
        age = str(rig.data.get("age") or "").lower()
        self.age_height = AGE_HEIGHT.get(age, 1.0)
        self.visible_h = (
            config.CHARACTER_BASE_HEIGHT
            * placement.scale
            * OVERSCAN
            * self.age_height
        )
        self.full_h = self.visible_h * (rig.canvas_h / max(1, rig.canvas_h - 65))
        self.scale = self.full_h / rig.canvas_h
        self.width = int(round(rig.canvas_w * self.scale))
        self.height = int(round(rig.canvas_h * self.scale))
        base_w, base_h = base_size
        # y_pos is expressed in finished-frame space; convert to the overscanned
        # canvas so feet land where the planner asked at zoom 1.0.
        top_margin = (base_h - config.VIDEO_HEIGHT) / 2
        self.foot_y = top_margin + placement.y_pos * config.VIDEO_HEIGHT
        # Tall characters placed "far back" would push their turban out of frame,
        # so nudge the feet down until the whole figure fits.
        min_top = top_margin + 0.035 * config.VIDEO_HEIGHT
        max_foot = top_margin + 0.98 * config.VIDEO_HEIGHT
        if self.foot_y - self.visible_h < min_top:
            self.foot_y = min_top + self.visible_h
        self.foot_y = min(self.foot_y, max_foot)
        # Plant the measured soles on the planned floor line.  The old fixed
        # 25 px canvas inset only matched one art style; sliced AI bodies end
        # at a different y, which left them hovering or sunk into the floor.
        self.foot_y = float(round(self.foot_y))
        self.left = placement.x_pos * base_w - (rig.canvas_w / 2) * self.scale
        self.top = self.foot_y - rig.soles_y * self.scale
        self.mirror = placement.facing == "left"
        self.phase = _hash01("blink", self.name, scene.scene_id)
        self.blink_offset = _hash01("blink-offset", self.name, scene.scene_id)
        self.breath_phase = _hash01("breath", self.name, scene.scene_id) * math.tau
        self.shadow = _make_shadow(int(330 * self.scale), int(92 * self.scale))
        self.shadow_pos = (
            int(placement.x_pos * base_w - 165 * self.scale),
            int(self.foot_y - 40 * self.scale),
        )

    # -- layer access -----------------------------------------------------
    def _scaled(self, image: Image.Image, key: str) -> Image.Image:
        return self.rig.scaled(image, self.scale, (self.name, key))

    def head_box(self) -> tuple[float, float, float, float]:
        """Head top-left/width/height in overscanned frame pixels."""
        head_w = self.rig.head_size[0] * self.scale
        head_h = self.rig.head_size[1] * self.scale
        if self.mirror:
            head_x = (
                self.left
                + (self.rig.canvas_w - self.rig.head_anchor[0]) * self.scale
                - head_w
            )
        else:
            head_x = self.left + self.rig.head_anchor[0] * self.scale
        head_y = self.top + self.rig.head_anchor[1] * self.scale
        return head_x, head_y, head_w, head_h

    # -- frame composition ------------------------------------------------
    def draw(self, frame: Image.Image, state: CharState, t: float, mirror: float = 0.0) -> None:
        breath = math.sin(2 * math.pi * 0.27 * t + self.breath_phase) * 1.7 * self.scale
        talk = 0.0
        if state.speaking:
            talk = math.sin(2 * math.pi * 4.3 * t) * 2.6 * self.scale
        # Breathing and talking move the head only.  Offsetting the body layer
        # lifted the measured soles off the floor line on every beat.
        body_dy = 0.0
        head_dy = breath * 1.5 + talk

        canvas = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        composite_clipped(canvas, self._scaled(self.rig.body(), "body"), (0, int(round(body_dy))))

        arm_dy = state.arm_bob * 5.0 * self.scale
        weight = state.gesture_weight if state.gesture_weight > 0.02 else 0.0
        for side, pose in (("left", state.left_pose), ("right", state.right_pose)):
            idle = self._scaled(self.rig.arm(side, "idle"), f"{side}_idle")
            if pose == "idle" or weight <= 0.02:
                arm_image = idle
            else:
                gesture = self._scaled(self.rig.arm(side, pose), f"{side}_{pose}")
                arm_image = self.rig.blended(
                    idle,
                    gesture,
                    weight,
                    (self.name, f"{side}_{pose}", round(self.scale, 5)),
                )
            composite_clipped(canvas, arm_image, (0, int(round(arm_dy))))

        hair = self.rig.hair()
        if hair is not None:
            composite_clipped(canvas, self._scaled(hair, "hair"), (0, int(round(head_dy))))

        head_dy += state.nod * 5.0 * self.scale
        head = Image.new(
            "RGBA",
            (
                max(1, int(round(self.rig.head_size[0] * self.scale))),
                max(1, int(round(self.rig.head_size[1] * self.scale))),
            ),
            (0, 0, 0, 0),
        )
        composite_clipped(head, self._scaled(self.rig.head(), "head"), (0, 0))
        composite_clipped(
            head,
            self._scaled(self.rig.eyes(state.blink), "eyes_closed" if state.blink else "eyes_open"),
            (0, 0),
        )
        composite_clipped(head, self._scaled(self.rig.mouth(state.mouth), f"mouth_{state.mouth}"), (0, 0))
        head_pos = (
            int(round(self.rig.head_anchor[0] * self.scale)),
            int(round(self.rig.head_anchor[1] * self.scale + head_dy)),
        )
        composite_clipped(canvas, head, head_pos)

        if mirror > 0.001:
            # Squash the cutout through its own edge and come back mirrored:
            # a flat puppet turning, rather than a ghostly cross-fade.
            width = canvas.width
            squash = max(0.02, abs(math.cos(math.pi * mirror)))
            new_w = max(1, int(round(width * squash)))
            canvas = canvas.resize((new_w, canvas.height), Image.Resampling.BILINEAR)
            if mirror >= 0.5:
                canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            left = self.left + (width - new_w) / 2.0
        else:
            left = self.left
        composite_clipped(frame, canvas, (int(round(left)), int(round(self.top))))

    def draw_shadow(self, frame: Image.Image) -> None:
        if self.shadow is not None:
            composite_clipped(frame, self.shadow, self.shadow_pos)


def _make_shadow(w: int, h: int) -> Image.Image | None:
    if w < 8 or h < 6:
        return None
    size = (w, h)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    dist = np.sqrt(((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2)
    alpha = np.clip(1.0 - dist, 0.0, 1.0) ** 1.6 * 105
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0:3] = 28
    arr[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


# ---------------------------------------------------------------------------
# Story props on stage
# ---------------------------------------------------------------------------
class PropInstance:
    """A cached story-object sprite placed on the painted ground."""

    def __init__(self, placement, base_size: tuple[int, int]) -> None:
        self.placement = placement
        self.kind = str(placement.kind)
        sprite = prop_sprite(self.kind)
        if sprite is None:
            raise FileNotFoundError(f"Unknown prop kind: {self.kind}")
        target_h = (
            config.CHARACTER_BASE_HEIGHT
            * float(placement.scale)
            * PROP_HEIGHT.get(self.kind, 0.6)
        )
        scale = target_h / max(1, sprite.height)
        self.image = sprite.resize(
            (
                max(1, int(round(sprite.width * scale))),
                max(1, int(round(sprite.height * scale))),
            ),
            Image.Resampling.LANCZOS,
        )
        if placement.flip:
            self.image = self.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.width, self.height = self.image.size
        base_w, base_h = base_size
        top_margin = (base_h - config.VIDEO_HEIGHT) / 2
        self.foot_y = top_margin + float(placement.y_pos) * config.VIDEO_HEIGHT
        self.foot_y = min(self.foot_y, top_margin + 0.985 * config.VIDEO_HEIGHT)
        self.left = float(placement.x_pos) * base_w - self.width / 2.0
        self.top = self.foot_y - self.height

    def draw(self, frame: Image.Image) -> None:
        composite_clipped(
            frame, self.image, (int(round(self.left)), int(round(self.top)))
        )


@dataclass
class Shot:
    """One camera setup inside a scene."""

    start: float
    end: float
    kind: str
    focus: tuple[str, ...]


# ---------------------------------------------------------------------------
# Scene renderer
# ---------------------------------------------------------------------------
class SceneRenderer:
    def __init__(self, scene: SceneTimeline) -> None:
        self.scene = scene
        self.storytime = bool(getattr(scene, "storytime", False))
        self.logger = get_logger()
        self.base_w = int(round(config.VIDEO_WIDTH * OVERSCAN))
        self.base_h = int(round(config.VIDEO_HEIGHT * OVERSCAN))
        self.bg = self._load_background(
            scene.scene.background, Path(scene.background_image) if scene.background_image else None
        )
        self.fg = (
            self._load_overlay_background(f"{scene.scene.background}_fg.png")
            if not scene.background_image
            else None
        )
        self.overlay = self._build_overlay(scene)
        self.characters = self._build_cast(scene)
        self.char_by_name = {instance.name: instance for instance in self.characters}
        self.facing = self._build_facing()
        self.props_back, self.props_front = self._build_props(scene)
        self.shots = self._build_shots(scene)
        self.particles = self._build_particles(scene)
        # The hook shot forces one held expression (open mouth, no blink) so the
        # poster frame and the first second of video match exactly.
        self.force_states: dict[str, CharState] = {}
        self.frame_count = max(1, int(round(scene.duration * config.FPS)))

    # -- assets -----------------------------------------------------------
    def _load_background(self, stem: str, override: Path | None = None) -> Image.Image:
        path = override if override is not None else config.BACKGROUNDS_DIR / f"{stem}.png"
        if not path.exists():
            # AI plate missing -> fall back to the drawn plate if it exists.
            fallback = config.BACKGROUNDS_DIR / f"{stem}.png"
            if fallback.exists():
                path = fallback
            else:
                raise FileNotFoundError(f"Missing background: {path}")
        image = Image.open(path).convert("RGB")
        return image.resize((self.base_w, self.base_h), Image.Resampling.LANCZOS).convert("RGBA")

    def _load_overlay_background(self, name: str) -> Image.Image | None:
        path = config.BACKGROUNDS_DIR / name
        if not path.exists():
            return None
        image = Image.open(path).convert("RGBA")
        return image.resize((self.base_w, self.base_h), Image.Resampling.LANCZOS)

    def _build_overlay(self, scene: SceneTimeline) -> Image.Image | None:
        """Pre-composite warm grade + vignette (one alpha blend per frame)."""
        layers: list[Image.Image] = []
        warm = Image.new("RGBA", (self.base_w, self.base_h), (0, 0, 0, 0))
        top = Image.new("RGBA", (self.base_w, int(self.base_h * 0.45)), (255, 214, 150, 0))
        if scene.bgm_mood in {"evening", "night", "festival"} or scene.scene.camera_motion == "static":
            top = Image.new(
                "RGBA", (self.base_w, int(self.base_h * 0.45)), (255, 196, 128, 0)
            )
        gradient = np.zeros((top.height, top.width, 4), dtype=np.uint8)
        alpha = np.linspace(26, 0, top.height)[:, None]
        gradient[..., 0] = 255
        gradient[..., 1] = 206
        gradient[..., 2] = 148
        gradient[..., 3] = alpha.astype(np.uint8)
        warm.alpha_composite(Image.fromarray(gradient, "RGBA"), (0, 0))
        layers.append(warm)

        vignette_path = config.BACKGROUNDS_DIR / "vignette.png"
        if vignette_path.exists():
            vignette = Image.open(vignette_path).convert("RGBA")
            if vignette.size != (self.base_w, self.base_h):
                vignette = vignette.resize((self.base_w, self.base_h), Image.Resampling.LANCZOS)
            layers.append(vignette)

        if not layers:
            return None
        overlay = layers[0]
        for extra in layers[1:]:
            overlay = Image.alpha_composite(overlay, extra)
        return overlay

    def _storytime_cast(self, scene: SceneTimeline) -> list[str]:
        """Speakers in first-appearance order, capped at four."""
        order: list[str] = []
        for clip in scene.clips:
            if clip.is_narration:
                continue
            if clip.speaker not in order:
                order.append(clip.speaker)
        return order[:4]

    def _build_cast(self, scene: SceneTimeline) -> list[CharInstance]:
        placements = sorted(
            scene.scene.characters_on_stage, key=lambda p: (p.y_pos, p.x_pos)
        )
        if self.storytime:
            # A waist-up frame only holds a few people comfortably, so keep the
            # scene's speakers and gather them on a tight central stage.
            names = self._storytime_cast(scene)
            by_name = {placement.name: placement for placement in placements}
            chosen = [by_name[name] for name in names if name in by_name]
            if chosen:
                placements = chosen
            count = len(placements)
            step = min(0.16, 0.30 / max(1, count - 1))
            slots = [0.5 + (index - (count - 1) / 2.0) * step for index in range(count)]
            placements = [
                placement.model_copy(update={"x_pos": x, "y_pos": 0.95})
                for placement, x in zip(placements, slots)
            ]
        instances = []
        for placement in placements:
            try:
                rig = Rig(placement.name)
            except FileNotFoundError as exc:
                self.logger.warning("%s", exc)
                continue
            instances.append(
                CharInstance(placement, rig, scene, (self.base_w, self.base_h))
            )
        return instances

    def _build_props(self, scene: SceneTimeline) -> tuple[list[PropInstance], list[PropInstance]]:
        behind: list[PropInstance] = []
        front: list[PropInstance] = []
        for placement in scene.scene.props:
            try:
                instance = PropInstance(placement, (self.base_w, self.base_h))
            except FileNotFoundError as exc:
                self.logger.warning("%s", exc)
                continue
            (behind if placement.behind else front).append(instance)
        return behind, front

    def _build_particles(self, scene: SceneTimeline) -> list[tuple[float, float, float, float, float]]:
        rng = np.random.default_rng(int(_hash01("particles", scene.scene_id) * 100000))
        count = 22
        particles = []
        for _ in range(count):
            particles.append(
                (
                    float(rng.uniform(0, self.base_w)),
                    float(rng.uniform(0.2, 0.95) * self.base_h),
                    float(rng.uniform(1.6, 4.2)),
                    float(rng.uniform(0, math.tau)),
                    float(rng.uniform(0.08, 0.24)),
                )
            )
        return particles

    # -- shot direction ---------------------------------------------------
    def _partner(self, index: int, speaker: str, cast_names: list[str]) -> str:
        clips = [clip for clip in self.scene.clips if not clip.is_narration]
        candidates = []
        if index > 0:
            candidates.append(clips[index - 1].speaker)
        if index + 1 < len(clips):
            candidates.append(clips[index + 1].speaker)
        for candidate in candidates:
            if candidate != speaker and candidate in cast_names:
                return candidate
        for name in cast_names:
            if name != speaker:
                return name
        return speaker

    def _shot_choice(
        self, index: int, total: int, speaker: str, cast_names: list[str]
    ) -> tuple[str, tuple[str, ...]]:
        if total <= 1 or len(cast_names) == 1:
            return "close", (speaker,)
        if index == 0:
            # The short intro segment already establishes the full stage, so
            # the first line opens on the speaker's face.
            return "close", (speaker,)
        partner = self._partner(index, speaker, cast_names)
        if index == total - 1:
            # Alternate the closing beat between a reaction two-shot and a
            # second close-up so consecutive scenes do not feel identical.
            if total >= 4 or self.scene.index % 2 == 0:
                return "two", (speaker, partner)
            return "close", (speaker,)
        if index % 2 == 1:
            return "close", (speaker,)
        return "two", (speaker, partner)

    def _build_facing(self) -> dict[str, list[tuple[float, float]]]:
        """Keyframed turn direction for every character, in scene time.

        The art is drawn looking to the right, so mirroring a character turns
        them to the left.  A speaker looks at the person they are talking to
        and every listener looks at the speaker, which keeps a conversation
        turned inward instead of both people staring off the same edge.
        """
        names = [instance.name for instance in self.characters]
        xs = {instance.name: instance.placement.x_pos for instance in self.characters}
        tracks: dict[str, list[tuple[float, float]]] = {}
        for instance in self.characters:
            default = 1.0 if instance.placement.facing == "left" else 0.0
            tracks[instance.name] = [(0.0, default)]
        clips = [clip for clip in self.scene.clips if not clip.is_narration]
        for index, clip in enumerate(clips):
            speaker = clip.speaker
            if speaker not in xs:
                continue
            partner = None
            neighbours = []
            if index > 0:
                neighbours.append(clips[index - 1].speaker)
            if index + 1 < len(clips):
                neighbours.append(clips[index + 1].speaker)
            for other in neighbours:
                if other != speaker and other in xs:
                    partner = other
                    break
            if partner is None:
                others = [name for name in names if name != speaker]
                if others:
                    partner = min(others, key=lambda name: abs(xs[name] - xs[speaker]))
            for name in names:
                target = xs.get(partner) if name == speaker else xs[speaker]
                if target is None or abs(target - xs[name]) < 0.02:
                    continue
                value = 1.0 if target < xs[name] else 0.0
                if tracks[name][-1][1] != value:
                    tracks[name].append((float(clip.start), value))
        return tracks

    def _mirror_at(self, name: str, t: float) -> float:
        """Flip amount 0..1 for one character, eased across a turn."""
        track = self.facing.get(name)
        if not track:
            return 0.0
        value = track[0][1]
        changed_at = None
        for start, target in track[1:]:
            if start > t + 1e-6:
                break
            if target != value:
                changed_at = start
            value = target
        if changed_at is None:
            return value
        progress = smoothstep(max(0.0, min(1.0, (t - changed_at) / TURN_SECONDS)))
        return (1.0 - value) + (value - (1.0 - value)) * progress

    def _build_shots(self, scene: SceneTimeline) -> list[Shot]:
        """Cut the scene into wide / close / two-shot camera setups."""
        duration = max(0.1, float(scene.duration))
        cast_names = [instance.name for instance in self.characters]
        if not cast_names:
            return [Shot(0.0, duration, "establishing", ())]
        if self.storytime:
            # One locked waist-up stage for the whole scene; the cast was
            # already trimmed to this scene's speakers.
            return [Shot(0.0, duration, "waist", tuple(cast_names))]
        clips = [clip for clip in scene.clips if not clip.is_narration]
        if not clips:
            return [Shot(0.0, duration, "wide", tuple(cast_names))]

        bounds = [0.0]
        for clip in clips:
            cut = float(clip.start) - 0.10
            if cut - bounds[-1] >= 0.45 and cut <= duration - 0.30:
                bounds.append(cut)
        if duration - bounds[-1] < 0.30:
            bounds[-1] = duration
        else:
            bounds.append(duration)

        # Give the closing beat a clean wide shot when there is room.
        outro_split = False
        if len(bounds) >= 3 and bounds[-1] - bounds[-2] > 1.0:
            outro = duration - 0.85
            if outro - bounds[-2] > 0.65:
                bounds[-1] = outro
                bounds.append(duration)
                outro_split = True

        shots: list[Shot] = []
        for index in range(len(bounds) - 1):
            start, end = bounds[index], bounds[index + 1]
            if end - start < 0.05:
                continue
            if index == 0:
                kind, focus = "wide", tuple(cast_names)
            elif outro_split and index == len(bounds) - 2:
                kind, focus = "wide", tuple(cast_names)
            else:
                active = None
                for clip_index, clip in enumerate(clips):
                    if clip.start - 0.20 <= start <= clip.end + 0.25:
                        active = (clip_index, clip)
                        break
                if active is None:
                    clip_index = min(index - 1, len(clips) - 1)
                    active = (clip_index, clips[clip_index])
                clip_index, clip = active
                kind, focus = self._shot_choice(
                    clip_index, len(clips), clip.speaker, cast_names
                )
            shots.append(Shot(start, end, kind, focus))

        if not shots:
            return [Shot(0.0, duration, "wide", tuple(cast_names))]
        shots[0].start = 0.0
        shots[-1].end = duration
        return shots

    def _shot_at(self, t: float) -> Shot:
        for shot in self.shots:
            if shot.start <= t < shot.end:
                return shot
        return self.shots[-1]

    def _clamp_box(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = box
        width = min(max(1.0, x1 - x0), self.base_w)
        height = min(max(1.0, y1 - y0), self.base_h)
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        cx = max(width / 2.0, min(self.base_w - width / 2.0, cx))
        cy = max(height / 2.0, min(self.base_h - height / 2.0, cy))
        return (cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0)

    def _wide_box(self, progress: float) -> tuple[float, float, float, float]:
        zoom, pan = self._camera(progress)
        win_w = self.base_w / zoom
        win_h = self.base_h / zoom
        margin_x = (self.base_w - win_w) / 2
        cx = self.base_w / 2 + pan * margin_x
        # Bias the crop slightly downwards as it tightens so shoes stay framed.
        cy = self.base_h / 2 + (self.base_h - win_h) * 0.10
        return (cx - win_w / 2, cy - win_h / 2, cx + win_w / 2, cy + win_h / 2)

    def _shot_box(self, shot: Shot, t: float) -> tuple[float, float, float, float]:
        span = max(1e-3, shot.end - shot.start)
        progress = smoothstep((t - shot.start) / span)
        if shot.kind in {"wide", "establishing"}:
            return self._wide_box(progress)

        focus = [
            self.char_by_name[name]
            for name in shot.focus
            if name in self.char_by_name
        ]
        if not focus:
            return self._wide_box(progress)

        if shot.kind == "close":
            head_x, head_y, head_w, head_h = focus[0].head_box()
            box_h = max(0.46 * self.base_h, head_h * 2.15)
            box_w = box_h * 16.0 / 9.0
            cx = head_x + head_w / 2.0
            cy = head_y + head_h * 0.56 + box_h * 0.10
            box = (cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2)
            box = self._include_story_prop(box, focus[0])
        elif shot.kind == "waist":
            # Waist-up staging: frame from just above the head down to the
            # hip line, wide enough that a two-shot still fits side by side.
            boxes = [instance.head_box() for instance in focus]
            head_top = min(b[1] for b in boxes)
            head_h = max(b[3] for b in boxes)
            waist = max(
                instance.top + instance.visible_h * 0.64 for instance in focus
            )
            box_h = max(waist - head_top + 0.06 * head_h, 2.3 * head_h)
            box_h = min(box_h, 0.48 * self.base_h)
            box_w = box_h * 16.0 / 9.0
            span_w = (
                max(b[0] + b[2] for b in boxes)
                - min(b[0] for b in boxes)
                + 0.55 * head_h
            )
            if span_w > box_w:
                box_w = span_w
                box_h = min(box_w * 9.0 / 16.0, 0.58 * self.base_h)
            cx = sum(b[0] + b[2] / 2.0 for b in boxes) / len(boxes)
            y0 = head_top - 0.10 * head_h
            box = (cx - box_w / 2.0, y0, cx + box_w / 2.0, y0 + box_h)
            box = self._include_story_prop(box, focus[0])
        else:
            boxes = [instance.head_box() for instance in focus]
            x0 = min(b[0] for b in boxes) - 0.10 * self.base_w
            x1 = max(b[0] + b[2] for b in boxes) + 0.10 * self.base_w
            y0 = min(b[1] for b in boxes) - 0.10 * self.base_h
            y1 = max(b[1] + b[3] for b in boxes) + 0.30 * self.base_h
            width, height = x1 - x0, y1 - y0
            min_h = 0.60 * self.base_h
            if height < min_h:
                cy = (y0 + y1) / 2.0
                y0, y1, height = cy - min_h / 2.0, cy + min_h / 2.0, min_h
            if width / max(1e-3, height) < 16.0 / 9.0:
                new_w = height * 16.0 / 9.0
                cx = (x0 + x1) / 2.0
                x0, x1 = cx - new_w / 2.0, cx + new_w / 2.0
            else:
                new_h = width * 9.0 / 16.0
                cy = (y0 + y1) / 2.0
                y0, y1 = cy - new_h / 2.0, cy + new_h / 2.0
            box = (x0, y0, x1, y1)

        # A slow push-in keeps the close-up from feeling like a freeze frame.
        shrink = lerp(1.0, 0.94, progress)
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        width, height = (x1 - x0) * shrink, (y1 - y0) * shrink
        return self._clamp_box(
            (cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0)
        )

    def _include_story_prop(
        self,
        box: tuple[float, float, float, float],
        speaker: "CharInstance",
    ) -> tuple[float, float, float, float]:
        """Tilt a close-up down into a medium shot when a story animal is cut.

        The magical elephant should still read as present while someone talks,
        so when its head straddles the bottom edge of a close-up we lower the
        frame just enough to include it.  The speaker stays in the upper third,
        which keeps the shot feeling like a portrait rather than a group shot.
        """
        x0, y0, x1, y1 = box
        head_x, _, head_w, _ = speaker.head_box()
        speaker_cx = head_x + head_w / 2.0
        bottom = y1
        for prop in self.props_back:
            if prop.kind not in {"elephant", "cow"}:
                continue
            px0, px1 = prop.left, prop.left + prop.width
            if px1 <= x0 + 0.02 * self.base_w or px0 >= x1 - 0.02 * self.base_w:
                continue
            head_bottom = prop.top + prop.height * 0.62
            if prop.top < y1 and head_bottom > y1:
                bottom = max(bottom, head_bottom + 0.03 * self.base_h)
        if bottom <= y1 + 1.0:
            return box
        new_h = min(bottom - y0, 0.70 * self.base_h)
        new_w = new_h * 16.0 / 9.0
        return self._clamp_box(
            (speaker_cx - new_w / 2, y0, speaker_cx + new_w / 2, y0 + new_h)
        )

    # -- camera -----------------------------------------------------------
    def _camera(self, progress: float) -> tuple[float, float]:
        motion = self.scene.scene.camera_motion
        p = smoothstep(progress)
        if motion == "slow_zoom_in":
            return lerp(1.0, MAX_ZOOM, p), 0.0
        if motion == "slow_zoom_out":
            return lerp(MAX_ZOOM, 1.02, p), 0.0
        if motion == "pan_left":
            return 1.08, lerp(1.0, -1.0, p)
        if motion == "pan_right":
            return 1.08, lerp(-1.0, 1.0, p)
        return 1.03, 0.0

    # -- frame composition ------------------------------------------------
    def frame(self, t: float) -> Image.Image:
        t = max(0.0, min(self.scene.duration, t))
        shot = self._shot_at(t)
        active = [
            self.char_by_name[name]
            for name in shot.focus
            if name in self.char_by_name
        ]

        frame = self.bg.copy()

        # Story props sit behind the cast (a magical elephant) or in front
        # (pots, lamps) depending on how the scene staged them.
        for prop in self.props_back:
            prop.draw(frame)

        for instance in active:
            instance.draw_shadow(frame)
        for instance in active:
            state = self.force_states.get(instance.name) or _state_for(
                instance.name,
                self.scene.clips,
                t,
                instance.phase,
                instance.blink_offset,
            )
            instance.draw(frame, state, t, self._mirror_at(instance.name, t))

        for prop in self.props_front:
            prop.draw(frame)

        if self.fg is not None:
            composite_clipped(frame, self.fg, (0, 0))

        self._draw_particles(frame, t)

        if self.overlay is not None:
            frame.alpha_composite(self.overlay, (0, 0))

        box = self._shot_box(shot, t)
        cropped = frame.crop(tuple(int(round(v)) for v in box))
        return cropped.resize(
            (config.VIDEO_WIDTH, config.VIDEO_HEIGHT), Image.Resampling.LANCZOS
        ).convert("RGB")

    def _draw_particles(self, frame: Image.Image, t: float) -> None:
        if not self.particles:
            return
        draw = ImageDraw.Draw(frame, "RGBA")
        for base_x, base_y, radius, phase, speed in self.particles:
            x = (base_x + math.sin(t * speed * 6 + phase) * 34 + t * 12) % self.base_w
            y = base_y + math.sin(t * speed * 4 + phase * 1.7) * 22 - (t * 9) % 60
            alpha = int(52 + 38 * (0.5 + 0.5 * math.sin(t * 1.4 + phase)))
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(255, 247, 214, alpha),
            )


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def _intermediate_args() -> list[str]:
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "60",
        "-keyint_min",
        "30",
        "-sc_threshold",
        "0",
    ]


def render_scene_video(
    scene: SceneTimeline,
    out_path: Path,
    *,
    force: bool = False,
    progress_every: int = 120,
) -> Path:
    logger = get_logger()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force and out_path.stat().st_size > 4096:
        logger.info("Reusing rendered scene: %s", out_path.name)
        return out_path

    renderer = SceneRenderer(scene)
    logger.info(
        "Rendering %s: %d frames (%.2fs, %s)",
        scene.scene_id,
        renderer.frame_count,
        scene.duration,
        scene.scene.camera_motion,
    )

    with tempfile.NamedTemporaryFile(
        "w+", suffix=".log", delete=False, encoding="utf-8"
    ) as log_handle:
        log_path = Path(log_handle.name)

    command = [
        config.FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostats",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}",
        "-r",
        str(config.FPS),
        "-i",
        "-",
        "-an",
        *_intermediate_args(),
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
        )
        assert process.stdin is not None
        try:
            for index in range(renderer.frame_count):
                t = index / config.FPS
                image = renderer.frame(t)
                process.stdin.write(image.tobytes())
                if progress_every and index and index % progress_every == 0:
                    logger.info(
                        "  %s frame %d/%d (%.0f%%)",
                        scene.scene_id,
                        index,
                        renderer.frame_count,
                        100 * index / renderer.frame_count,
                    )
        except BrokenPipeError as exc:
            raise RuntimeError(
                "FFmpeg closed the frame pipe early:\n"
                + log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            ) from exc
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
        returncode = process.wait()
        if returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"Scene encode failed ({returncode}):\n{tail}")

    log_path.unlink(missing_ok=True)
    logger.info("Scene ready: %s", out_path.name)
    return out_path


def render_still(scene: SceneTimeline, t: float, out_path: Path) -> Path:
    renderer = SceneRenderer(scene)
    image = renderer.frame(t)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "PNG")
    return out_path
