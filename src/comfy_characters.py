"""AI character rigs built with the local ComfyUI + Flux.2 Klein model.

This is the character counterpart of :mod:`src.comfy_backgrounds`.  It asks the
local ComfyUI for a single full-body 3/4-view Indian cartoon character on a
plain chroma-green sheet, keys the background out, normalises the figure onto
the pipeline's 900x1350 stage and slices it into the exact layer set the
animator already understands::

    body.png            900x1350  torso + legs, no arms, no head
    head.png            480x480  head + hair, vector face features repainted
    eyes_open.png       480x480
    eyes_closed.png     480x480
    mouth_A..X.png      480x480  nine visemes
    arm_<side>_<pose>.png  900x1350  idle / wave / point / explain
    rig.json

Why the repaint: a diffusion model cannot be trusted to draw the same mouth
nine times, so the face features (brows, eyes, mouths) are drawn with the same
vector routines the hand-drawn starters use, colour-matched to the generated
skin.  The generated art supplies the silhouette, hair, clothing and shading;
the pipeline supplies the rig-exact facial controls.

Everything is optional.  When ComfyUI is unavailable, the caller can keep the
hand-drawn rig (:func:`src.asset_generator.build_character`).  When the model
returns a figure whose head is not roughly one third of its height the slicer
refuses the sheet instead of producing a broken puppet.

CLI
---
    python -m src.comfy_characters --self-test
    python -m src.comfy_characters --sheet output/sheets/vikram.png \
        --name vikram --display "Vikram" --desc "plump merchant, red turban"
    python -m src.comfy_characters --name vikram --desc "plump merchant"
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import config
from .asset_generator import (
    CENTER_X,
    CHAR_H,
    CHAR_W,
    FOOT_Y,
    HEAD_ANCHOR,
    HEAD_SIZE,
    MOUTH_SHAPES,
    CharacterSpec,
    draw_eyes,
    draw_mouth,
)
from .comfy_backgrounds import ComfyClient, ComfyUnavailable
from .utils import get_logger, save_json

CLIENT_ID = "cartoon-story-pipeline"

# The head layer is a 480x480 square.  Inside it the drawn starters put the
# hairline at y=56 and the chin at y=415, which is the contract the animator
# and the hand-drawn rigs share.
HEAD_TOP_IN_BOX = 56
HEAD_BOTTOM_IN_BOX = 415
HEAD_CONTENT_H = HEAD_BOTTOM_IN_BOX - HEAD_TOP_IN_BOX
HEAD_CONTENT_W = 368

ARM_POSES = ("idle", "wave", "point", "explain")
# Degrees for PIL's counter-clockwise rotation.  The sheet is generated in a
# relaxed A-pose; idle pulls the arm in, the gestures lift it away.
ARM_ANGLES = {
    "left": {"idle": 4, "explain": -20, "point": -42, "wave": -62},
    "right": {"idle": -4, "explain": 20, "point": 42, "wave": 62},
}

# A generated figure must be close to the show's ~3.2-heads-tall look or the
# fixed 480px head box would have to stretch it into a caricature.
MIN_HEAD_RATIO = 0.20
MAX_HEAD_RATIO = 0.45

DEFAULT_STYLE = (
    "flat 2D vector cartoon character for a family-friendly Indian animated "
    "series, clean dark-brown linework, soft cel shading, warm brown skin, "
    "stylised cartoon proportions with the head about one third of the total "
    "body height, large expressive eyes, full body standing straight, "
    "three-quarter view turned slightly to the right, arms held clearly away "
    "from the torso with a visible gap between each arm and the body, hands "
    "clear of the hips, both feet visible, neutral expression, "
    "single character, plain solid chroma green background, no cast shadow, "
    "no text, no watermark"
)


class RigIncompatible(RuntimeError):
    """The generated sheet cannot be sliced into the rig format."""


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = str(value or "").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        return (198, 134, 66)
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (198, 134, 66)


def _rgb_to_hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(max(0, min(255, int(round(c)))) for c in rgb[:3])


def _shade(value: str, factor: float) -> str:
    return _rgb_to_hex(tuple(c * factor for c in _hex_to_rgb(value)))


def _mix(first: str, second: str, t: float) -> str:
    a, b = _hex_to_rgb(first), _hex_to_rgb(second)
    return _rgb_to_hex(tuple(a[i] + (b[i] - a[i]) * t for i in range(3)))


def _median_colour(
    image: Image.Image,
    box: tuple[int, int, int, int],
    *,
    alpha_min: int = 200,
    fallback: str = "#C68642",
) -> str:
    """Median colour of the opaque pixels inside ``box`` (clamped)."""
    left, top, right, bottom = box
    left = max(0, min(image.width - 1, left))
    top = max(0, min(image.height - 1, top))
    right = max(left + 1, min(image.width, right))
    bottom = max(top + 1, min(image.height, bottom))
    arr = np.array(image.crop((left, top, right, bottom)).convert("RGBA"))
    mask = arr[..., 3] > alpha_min
    if int(mask.sum()) < 12:
        return fallback
    return _rgb_to_hex(np.median(arr[..., :3][mask], axis=0))


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
_AGE_WORDS = {
    "child": "child",
    "young": "young adult",
    "middle": "middle-aged",
    "elder": "elderly",
}
_BEARD_WORDS = {
    "elder": "a full white beard and moustache",
    "moustache": "a neat moustache",
    "none": "clean shaven",
}


def character_prompt(description: str, spec: CharacterSpec) -> str:
    """English prompt describing one rig-compatible character sheet."""
    gender = "Indian woman" if spec.gender == "female" else "Indian man"
    age = _AGE_WORDS.get(str(spec.age).lower(), "middle-aged")
    bits = [f"{age} {gender}"]
    desc = " ".join(str(description or "").split())
    if desc:
        bits.append(desc)
    else:
        bits.append(spec.display_name)

    outfit = str(getattr(spec, "outfit", "") or "").lower()
    if spec.gender == "female" and outfit in {"", "saree"}:
        bits.append(f"wearing a {spec.saree or spec.kurta} saree with a matching blouse")
    else:
        bits.append(f"wearing a {spec.kurta} kurta and {spec.dhoti} dhoti")

    beard = _BEARD_WORDS.get(str(spec.beard_style).lower())
    if beard and spec.gender != "female":
        bits.append(beard)
    if spec.gender != "female" and str(spec.turban_style).lower() not in {"", "none"}:
        bits.append(f"wearing a {spec.turban} turban")

    return f"{', '.join(bits)}. {DEFAULT_STYLE}."


# ---------------------------------------------------------------------------
# ComfyUI graph
# ---------------------------------------------------------------------------
def build_character_workflow(
    prompt: str,
    *,
    width: int,
    height: int,
    seed: int,
    steps: int,
    filename_prefix: str = "csp_char",
    init_image: str | None = None,
    denoise: float = 1.0,
    control_image: str | None = None,
    controlnet: str | None = None,
    control_strength: float = 0.85,
) -> dict:
    """Flux.2 Klein GGUF txt2img / img2img graph for one character sheet."""
    workflow: dict = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": config.COMFY_UNET}},
        "2": {
            "class_type": "CLIPLoaderGGUF",
            "inputs": {"clip_name": config.COMFY_CLIP, "type": config.COMFY_CLIP_TYPE},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": config.COMFY_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
        },
    }

    positive: list = ["4", 0]
    negative: list = ["7", 0]

    if init_image:
        workflow["10"] = {"class_type": "LoadImage", "inputs": {"image": init_image}}
        workflow["11"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["10", 0], "vae": ["3", 0]},
        }
        latent: list = ["11", 0]
    else:
        workflow["5"] = {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        }
        latent = ["5", 0]

    if controlnet and control_image:
        workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": control_image}}
        workflow["21"] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": controlnet},
        }
        workflow["22"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["7", 0],
                "control_net": ["21", 0],
                "image": ["20", 0],
                "strength": float(control_strength),
                "start_percent": 0.0,
                "end_percent": 0.85,
            },
        }
        positive, negative = ["22", 0], ["22", 1]

    workflow["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": positive,
            "negative": negative,
            "latent_image": latent,
            "seed": int(seed),
            "steps": int(steps),
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": float(denoise),
        },
    }
    return workflow


class CharacterComfyClient(ComfyClient):
    """ComfyUI client that knows how to upload reference images."""

    def upload_image(self, path: Path, *, timeout: int = 30) -> str:
        path = Path(path)
        with path.open("rb") as handle:
            response = self.session.post(
                f"{self.url}/upload/image",
                files={"image": (path.name, handle, "image/png")},
                data={"overwrite": "true"},
                timeout=timeout,
            )
        response.raise_for_status()
        payload = response.json() or {}
        name = payload.get("name") or path.name
        subfolder = payload.get("subfolder")
        return f"{subfolder}/{name}" if subfolder else name

    def generate_sheet(
        self,
        prompt: str,
        out_path: Path,
        *,
        width: int,
        height: int,
        seed: int,
        steps: int,
        init_image: Path | None = None,
        denoise: float = 1.0,
        control_image: Path | None = None,
        controlnet: str | None = None,
        timeout: int | None = None,
    ) -> Path:
        if not self.ensure_server():
            raise ComfyUnavailable(f"ComfyUI is not reachable at {self.url}")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timeout = int(timeout or config.COMFYUI_TIMEOUT)

        init_name = self.upload_image(init_image) if init_image else None
        control_name = self.upload_image(control_image) if control_image else None
        prefix = f"csp_char_{out_path.stem}_{uuid.uuid4().hex[:6]}"
        workflow = build_character_workflow(
            prompt,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            filename_prefix=prefix,
            init_image=init_name,
            denoise=denoise,
            control_image=control_name,
            controlnet=controlnet,
        )
        payload = {"prompt": workflow, "client_id": CLIENT_ID}
        try:
            response = self.session.post(f"{self.url}/prompt", json=payload, timeout=30)
            response.raise_for_status()
        except Exception as exc:  # requests.RequestException
            raise ComfyUnavailable(f"ComfyUI rejected the character prompt: {exc}") from exc
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            raise ComfyUnavailable("ComfyUI returned no prompt_id")

        image_name = self._wait_for_image(prompt_id, timeout=timeout)
        source = config.COMFYUI_DIR / "output" / image_name if config.COMFYUI_DIR else None
        if source is None or not source.is_file():
            raise ComfyUnavailable(f"ComfyUI output missing: {image_name}")
        shutil.copyfile(source, out_path)
        self.logger.info("Character sheet saved: %s", out_path.name)
        try:
            source.unlink()
        except OSError:
            pass
        return out_path


# ---------------------------------------------------------------------------
# Background removal
# ---------------------------------------------------------------------------
def _border_labels(labels: np.ndarray) -> set[int]:
    return (
        set(np.unique(labels[0]).tolist())
        | set(np.unique(labels[-1]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )


def _key_background(image: Image.Image) -> Image.Image:
    """Turn a green/white studio sheet into a clean RGBA cutout."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    if int(arr[..., 3].min()) < 250:
        # ComfyUI sometimes hands back a genuinely transparent PNG.
        arr[..., 3] = _clean_alpha(arr[..., 3])
        _bleed_colours(arr)
        return Image.fromarray(arr)

    rgb = arr[..., :3].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    height, width = r.shape

    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    background = np.median(border, axis=0)
    distance = np.sqrt(((rgb - background) ** 2).sum(axis=-1))

    green = (g > 60) & (g > r + 22) & (g > b + 22)
    near_bg = distance < 30
    candidate = (green | near_bg).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Remove every region that is the screen colour, whether or not it reaches
    # the border: the gap between an A-pose arm and the torso is enclosed by
    # the figure but is still background.  Green clothing is a different shade
    # and survives the tight tolerance.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    border_labels = _border_labels(labels)
    removable: set[int] = set()
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < width * height * 0.00035:
            continue
        if index in border_labels:
            removable.add(index)
            continue
        region = labels == index
        mean = rgb[region].mean(axis=0)
        if float(np.linalg.norm(mean - background)) < 34:
            removable.add(index)
    bg_mask = np.isin(labels, list(removable))

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)
    alpha = _clean_alpha(alpha, rgb, background)

    # De-spill only the fringe, not green clothing inside the silhouette.
    edge = cv2.dilate(bg_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    spill = edge & (g > np.maximum(r, b))
    arr[..., 1] = np.where(spill, np.maximum(arr[..., 0], arr[..., 2]), arr[..., 1])
    arr[..., 3] = alpha
    _bleed_colours(arr)
    return Image.fromarray(arr)


def _clean_alpha(
    alpha: np.ndarray,
    rgb: np.ndarray | None = None,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Remove specks, fill real holes and soften the matte."""
    mask = (alpha > 96).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    min_area = mask.size * 0.0007
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == index] = 255

    inverse = cv2.bitwise_not(cleaned)
    count, labels, _, _ = cv2.connectedComponentsWithStats(inverse, 8)
    border = _border_labels(labels)
    for index in range(1, count):
        if index in border:
            continue
        region = labels == index
        # A gap between an arm and the torso is background-coloured: keep it
        # transparent instead of filling it with green.  Eyes and teeth are
        # small holes in the skin and get filled normally.
        if rgb is not None and background is not None:
            colours = rgb[region].astype(np.float32)
            if colours.size and np.linalg.norm(colours.mean(axis=0) - background) < 52:
                continue
        cleaned[region] = 255

    cleaned = cv2.erode(cleaned, kernel, iterations=1)
    return np.array(
        Image.fromarray(cleaned).filter(ImageFilter.GaussianBlur(0.7)),
        dtype=np.uint8,
    )


def _bleed_colours(arr: np.ndarray) -> None:
    """Push edge colours into transparent pixels to kill resize halos."""
    known = arr[..., 3] > 8
    rgb = arr[..., :3].astype(np.float32)
    kernel = np.ones((3, 3), np.float32)
    for _ in range(8):
        if bool(known.all()):
            break
        weight = cv2.filter2D(known.astype(np.float32), -1, kernel)
        colour = cv2.filter2D(rgb * known[..., None], -1, kernel)
        grow = (~known) & (weight > 0.5)
        if not bool(grow.any()):
            break
        rgb[grow] = colour[grow] / weight[grow][:, None]
        known = known | grow
    arr[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
# ---------------------------------------------------------------------------
# Silhouette analysis
# ---------------------------------------------------------------------------
@dataclass
class Geometry:
    """Measurements of one keyed character sheet, in sheet pixels."""

    bbox: tuple[int, int, int, int]
    head: tuple[int, int, int, int]
    head_h: int
    fig_h: int
    neck_y: int
    shoulder_y: int
    hip_y: int
    center_x: float
    torso_half: float
    arms: dict[str, np.ndarray]


def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([0], row.astype(np.int8), [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _centre_run_width(row: np.ndarray, centre: float) -> int:
    best: tuple[float, int] | None = None
    for start, end in _row_runs(row):
        if start <= centre < end:
            return end - start
        distance = min(abs(centre - start), abs(centre - end))
        if best is None or distance < best[0]:
            best = (distance, end - start)
    return best[1] if best else 0


def analyse(alpha: np.ndarray) -> Geometry:
    """Find the head, neck, shoulders and separated arms in a cutout."""
    mask = alpha > 128
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise RigIncompatible("The sheet contains no character")
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    fig_h = bottom - top
    if fig_h < 200:
        raise RigIncompatible(f"Character is too small ({fig_h}px tall)")

    profile = mask.sum(axis=1).astype(np.float64)
    lo = top + int(fig_h * 0.06)
    hi = top + int(fig_h * 0.42)
    band = profile[lo:hi]
    smooth = np.convolve(band, np.ones(5) / 5.0, mode="same") if band.size >= 5 else band
    neck_y = lo + int(np.argmin(smooth))
    neck_w = float(profile[neck_y])

    head_top = top
    head_h = neck_y - head_top
    if not (fig_h * 0.14 <= head_h <= fig_h * 0.48):
        # The width profile is noisy (hat, hair, open arms); fall back to the
        # show's standard one-third head.
        head_h = int(round(fig_h * 0.30))
        neck_y = head_top + head_h
        neck_w = float(profile[min(neck_y, bottom - 1)])

    head_rows = mask[head_top:neck_y]
    head_cols = np.flatnonzero(head_rows.any(axis=0))
    if head_cols.size:
        head_left, head_right = int(head_cols[0]), int(head_cols[-1]) + 1
    else:
        head_left, head_right = left, right
    head_cx = (head_left + head_right) / 2.0
    head_box = (head_left, head_top, head_right, neck_y)

    peak = float(profile[top:bottom].max())
    threshold = max(neck_w * 1.45, peak * 0.30)
    shoulder_y = neck_y
    for y in range(neck_y, min(bottom, neck_y + int(fig_h * 0.22))):
        if profile[y] > threshold:
            shoulder_y = y
            break

    widths: list[int] = []
    for y in range(
        min(bottom - 1, shoulder_y + int(fig_h * 0.06)),
        min(bottom, shoulder_y + int(fig_h * 0.30)),
    ):
        widths.append(_centre_run_width(mask[y], head_cx))
    torso_half = float(np.median(widths)) / 2.0 if widths else fig_h * 0.11
    torso_half = max(torso_half, fig_h * 0.055)
    hip_y = min(bottom, shoulder_y + int(fig_h * 0.36))

    # Arms generated in an A-pose are separate connected components.
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    if count > 1:
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    else:
        main = 0
    arms: dict[str, np.ndarray] = {}
    for index in range(1, count):
        if index == main:
            continue
        area = int(stats[index, cv2.CC_STAT_AREA])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        if area < fig_h * fig_h * 0.002:
            continue
        if height < fig_h * 0.10 or height > fig_h * 0.55:
            continue
        if width > fig_h * 0.30:
            continue
        centre = float(centroids[index][0])
        if centre < head_cx - torso_half * 0.5:
            side = "left"
        elif centre > head_cx + torso_half * 0.5:
            side = "right"
        else:
            continue
        if side in arms:
            continue
        arms[side] = (labels == index)[top:bottom, left:right]

    return Geometry(
        bbox=(left, top, right, bottom),
        head=head_box,
        head_h=head_h,
        fig_h=fig_h,
        neck_y=neck_y,
        shoulder_y=shoulder_y,
        hip_y=hip_y,
        center_x=head_cx,
        torso_half=torso_half,
        arms=arms,
    )


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------
def _anchor_y(spec: CharacterSpec) -> int:
    """The y of the 480px head box on the 900x1350 stage."""
    if spec.gender == "female" and str(spec.age).lower() != "child":
        return HEAD_ANCHOR[1] + 40
    return HEAD_ANCHOR[1]


def _alignment(geom: Geometry, spec: CharacterSpec) -> tuple[float, int, int]:
    """Scale and top-left position that put the figure on the stage."""
    left, top, right, bottom = geom.bbox
    fig_w, fig_h = right - left, bottom - top
    stage_top = _anchor_y(spec) + HEAD_TOP_IN_BOX
    stage_bottom = FOOT_Y + 4
    scale = (stage_bottom - stage_top) / float(fig_h)
    max_width = CHAR_W - 52
    if fig_w * scale > max_width:
        scale = max_width / float(fig_w)
        stage_top = stage_bottom - fig_h * scale
    x = CENTER_X - (geom.center_x - left) * scale
    y = stage_bottom - fig_h * scale
    return scale, int(round(x)), int(round(y))


def _paste_scaled(
    source: Image.Image,
    scale: float,
    position: tuple[int, int],
) -> Image.Image:
    canvas = Image.new("RGBA", (CHAR_W, CHAR_H), (0, 0, 0, 0))
    size = (
        max(1, int(round(source.width * scale))),
        max(1, int(round(source.height * scale))),
    )
    resized = source.resize(size, Image.Resampling.LANCZOS)
    canvas.alpha_composite(resized, position)
    return canvas


# ---------------------------------------------------------------------------
# Head, face and eyes
# ---------------------------------------------------------------------------
def _sample_skin(head: Image.Image, content_top: int, content_h: int, fallback: str) -> str:
    """Pick the face's base tone, ignoring turban, hair and moustache."""
    arr = np.array(head)
    top = max(0, content_top + int(content_h * 0.34))
    bottom = min(HEAD_SIZE, content_top + int(content_h * 0.96))
    left = max(0, HEAD_SIZE // 2 - int(content_h * 0.30))
    right = min(HEAD_SIZE, HEAD_SIZE // 2 + int(content_h * 0.30))
    region = arr[top:bottom, left:right]
    if region.size == 0:
        return fallback
    rgb = region[..., :3].astype(np.float32) / 255.0
    alpha = region[..., 3] > 190
    high = rgb.max(axis=-1)
    low = rgb.min(axis=-1)
    sat = np.where(high > 1e-5, (high - low) / np.maximum(high, 1e-5), 0.0)
    mask = alpha & (high > 0.26) & (high < 0.90) & (sat > 0.10) & (sat < 0.62)
    if int(mask.sum()) < 80:
        return fallback
    colours = region[..., :3][mask]
    return _rgb_to_hex(np.percentile(colours, 50, axis=0))


def _face_region(
    head: Image.Image, content_top: int, content_h: int
) -> tuple[float, int, int, int, str] | None:
    """Locate the visible face inside the generated head crop.

    The face is the largest skin-coloured blob near the centre of the head.
    Turbans, hair, jewellery and clothing fall outside the hue/saturation
    window, so the blob's width profile yields the hairline, the cheekbones
    and the chin.  Trusting that over the model's own features keeps the
    repainted eyes and mouth in the same place for every character, which is
    what makes lip-sync and blinks line up across the cast.
    """
    arr = np.array(head)
    alpha = arr[..., 3] > 200
    hsv = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.int32)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0

    for sat_max, val_min in ((0.62, 0.32), (0.68, 0.26), (0.74, 0.18), (0.80, 0.10)):
        mask = (
            alpha
            & (hue >= 4)
            & (hue <= 36)
            & (sat >= 0.14)
            & (sat <= sat_max)
            & (val >= val_min)
            & (val <= 0.97)
        ).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

        best, score = 0, 0.0
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < 2500:
                continue
            centred = abs(float(centroids[index][0]) - HEAD_SIZE / 2) < 100
            weighted = area * (1.0 if centred else 0.15)
            if weighted > score:
                best, score = index, weighted
        if not best:
            continue

        blob = (labels == best).astype(np.uint8)
        widths = blob.sum(axis=1)
        widest = int(np.argmax(widths))
        peak = int(widths[widest])
        if peak <= 0:
            continue
        rows = np.nonzero(widths >= peak * 0.30)[0]
        top = int(rows[0])
        bottom = int(rows[-1])
        # The blob runs on into the neck; the face ends where it narrows.
        for y in range(widest, len(widths)):
            if widths[y] < peak * 0.55:
                bottom = int(y)
                break
        cols = np.nonzero(blob[top:bottom].sum(axis=0))[0]
        left, right = int(cols[0]), int(cols[-1])
        height, width = bottom - top, right - left
        if not (0.16 * content_h <= height <= 0.62 * content_h):
            continue
        if not (0.26 * HEAD_SIZE <= width <= 0.94 * HEAD_SIZE):
            continue
        centre = (left + right) / 2.0
        if abs(centre - HEAD_SIZE / 2) > 96:
            continue

        colours = arr[..., :3][blob > 0]
        skin = _rgb_to_hex(np.percentile(colours, 55, axis=0))
        return centre, top, bottom, width, skin
    return None


def _head_layer(
    keyed: Image.Image,
    geom: Geometry,
    spec: CharacterSpec,
    *,
    turn: int,
) -> tuple[Image.Image, int, Image.Image, Image.Image, dict[str, Image.Image], str, str]:
    """Crop the generated head into the 480px box and animate its face."""
    left, top, right, bottom = geom.head
    crop = keyed.crop((left, top, right, max(top + 1, bottom)))
    if crop.width < 8 or crop.height < 8:
        raise RigIncompatible("Generated head is empty")
    fit = min(HEAD_CONTENT_H / crop.height, HEAD_CONTENT_W / crop.width)
    size = (
        max(1, int(round(crop.width * fit))),
        max(1, int(round(crop.height * fit))),
    )
    crop = crop.resize(size, Image.Resampling.LANCZOS)

    head = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (0, 0, 0, 0))
    head.alpha_composite(crop, (HEAD_SIZE // 2 - size[0] // 2, HEAD_BOTTOM_IN_BOX - size[1]))

    content_h = size[1]
    content_top = HEAD_BOTTOM_IN_BOX - content_h
    turn_shift = int(round(turn * HEAD_SIZE * 0.040))

    face = _face_region(head, content_top, content_h)
    if face is None:
        centre = HEAD_SIZE / 2.0 + turn_shift
        face_top = content_top + int(round(0.30 * content_h))
        face_bottom = HEAD_BOTTOM_IN_BOX - int(round(0.04 * content_h))
        face_width = int(round(0.54 * HEAD_SIZE))
        skin = _sample_skin(head, content_top, content_h, spec.skin)
    else:
        centre, face_top, face_bottom, face_width, skin = face

    # The skin blob stops at a moustache, beard or the lip shadow, so the chin
    # sits lower than the blob's bottom edge.  A beard hides much more of the
    # jaw than a clean-shaven face, so extend it further there; overshooting on
    # a bare face pushes the mouth down onto the chin.
    extension = 0.45 if str(spec.beard_style).lower() in {"moustache", "elder"} else 0.28
    chin_y = min(
        HEAD_BOTTOM_IN_BOX - max(20, int(round(0.09 * content_h))),
        face_bottom + int(round(extension * max(1, face_bottom - face_top))),
    )

    hair = _median_colour(
        head,
        (
            HEAD_SIZE // 2 - 80,
            content_top + 4,
            HEAD_SIZE // 2 + 80,
            content_top + 40,
        ),
        fallback=spec.hair,
    )
    skin_shadow = _shade(skin, 0.84)

    # The model already painted a face with a nose, brows and (often) a
    # moustache.  Keep it: find the features it drew, then only add the
    # blink and mouth layers on top.  Repainting the face threw all of that
    # away and replaced it with a flat oval, which is what made the first
    # AI rigs look broken.
    marks = _detect_face_marks(
        head,
        (centre, face_top, face_bottom, face_width, skin),
        content_top,
        content_h,
        bearded=str(spec.beard_style).lower() in {"moustache", "elder"},
        chin_y=chin_y,
    )
    if marks is not None:
        if marks.get("patch") is not None:
            _patch_mouth(head, marks["patch"], skin)
        eyes_open = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (0, 0, 0, 0))
        eyes_closed = _closed_eyes(head, marks["eyes"], skin)
        mouths = _model_mouths(head, marks, spec, skin, skin_shadow)
        return head, content_h, eyes_open, eyes_closed, mouths, skin, hair

    # No readable eyes: fall back to a fully repainted, rig-standard face so
    # the character still blinks and talks.
    face_h = max(48, chin_y - face_top)
    spacing = float(max(72, min(108, int(round(face_width * 0.46)))))
    eye_y = face_top + int(round(0.42 * face_h))
    mouth_y = face_top + int(round(0.76 * face_h))
    mouth_y = min(mouth_y, chin_y - int(round(0.06 * face_h)))
    mouth_y = max(mouth_y, eye_y + 44)
    eye_cx = centre
    x_shift = int(round(eye_cx - HEAD_SIZE / 2))
    x_scale = max(0.80, min(1.18, spacing / 90.0))

    bearded = str(spec.beard_style).lower() in {"moustache", "elder"}
    _paint_face(head, eye_cx, face_top, chin_y, face_width, skin)
    _draw_brows(head, eye_y, eye_cx, spacing, hair)
    _draw_nose(head, eye_y, mouth_y, eye_cx + 0.12 * spacing, skin, skin_shadow)
    if bearded:
        _draw_moustache(head, mouth_y, eye_cx, spacing, spec.beard or hair)

    feature_spec = replace(
        spec,
        skin=skin,
        skin_shadow=skin_shadow,
        lip=_mix(skin, "#B0524A", 0.55),
        eye="#2B1A12",
        hair=hair,
    )
    mouth_shift = x_shift + int(round(0.10 * spacing))
    eyes_open = _place_feature(draw_eyes(feature_spec, False), x_scale, x_shift, eye_y - 266)
    eyes_closed = _place_feature(draw_eyes(feature_spec, True), x_scale, x_shift, eye_y - 266)
    mouths = {
        shape: _place_feature(
            draw_mouth(feature_spec, shape), x_scale, mouth_shift, mouth_y - 352
        )
        for shape in MOUTH_SHAPES
    }
    return head, content_h, eyes_open, eyes_closed, mouths, skin, hair


def _paint_face(
    head: Image.Image,
    centre: float,
    top: int,
    bottom: int,
    width: int,
    skin: str,
) -> None:
    """Flat-vector skin over the model's face, softly feathered at the edge.

    The generated face is replaced rather than patched so that every rig has
    the same eye/mouth geometry: the model supplies hair, turban and skin
    tone, the pipeline supplies the animatable features.
    """
    mask = Image.new("L", (HEAD_SIZE, HEAD_SIZE), 0)
    half = max(60.0, width / 2.0 * 0.90)
    ImageDraw.Draw(mask).ellipse(
        (centre - half, top, centre + half, bottom + (bottom - top) * 0.06),
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(7))
    # Never spill past the head silhouette: the feathered oval would otherwise
    # wash over the turban, the saree and the background.
    silhouette = head.getchannel("A").filter(ImageFilter.GaussianBlur(3.0))
    mask = ImageChops.multiply(mask, silhouette)
    patch = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (*_hex_to_rgb(skin), 255))
    patch.putalpha(mask)
    head.alpha_composite(patch)


def _draw_moustache(
    head: Image.Image,
    mouth_y: int,
    centre: float,
    spacing: float,
    colour: str,
) -> None:
    """A simple handlebar moustache, sized to the repainted face."""
    draw = ImageDraw.Draw(head)
    y = mouth_y - int(round(spacing * 0.26))
    s = spacing
    left = [
        (centre - 0.02 * s, y),
        (centre - 0.30 * s, y - 0.10 * s),
        (centre - 0.60 * s, y - 0.02 * s),
        (centre - 0.34 * s, y + 0.10 * s),
        (centre - 0.04 * s, y + 0.07 * s),
    ]
    right = [(2 * centre - x, yy) for x, yy in left]
    outline = _shade(colour, 0.72)
    for poly in (left, right):
        draw.polygon(poly, fill=colour, outline=outline, width=2)


def _draw_brows(
    head: Image.Image, eye_y: int, eye_cx: float, spacing: float, hair: str
) -> None:
    draw = ImageDraw.Draw(head)
    brow = _shade(hair, 0.78)
    half = spacing / 2.0
    for centre in (eye_cx - half, eye_cx + half):
        draw.arc(
            (centre - 40, eye_y - 34, centre + 40, eye_y - 4),
            200,
            338,
            fill=brow,
            width=5,
        )


def _draw_nose(
    head: Image.Image,
    eye_y: int,
    mouth_y: int,
    eye_cx: float,
    skin: str,
    skin_shadow: str,
) -> None:
    draw = ImageDraw.Draw(head)
    x = int(round(eye_cx + 6))
    top = eye_y + 30
    bottom = mouth_y - 30
    draw.line([(x, top), (x + 6, bottom)], fill=_shade(skin_shadow, 1.02), width=3)
    draw.ellipse((x - 3, bottom - 5, x + 11, bottom + 3), fill=_shade(skin_shadow, 0.98))
    draw.arc((x - 12, bottom - 2, x + 18, bottom + 12), 200, 340, fill=skin_shadow, width=2)


def _place_feature(
    layer: Image.Image, x_scale: float, x_shift: int, y_shift: int
) -> Image.Image:
    """Squeeze and offset a front-facing feature layer into a 3/4 placement."""
    width = max(1, int(round(HEAD_SIZE * x_scale)))
    resized = layer.resize((width, HEAD_SIZE), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (0, 0, 0, 0))
    out.alpha_composite(resized, ((HEAD_SIZE - width) // 2 + x_shift, y_shift))
    return out


def _composite_at(
    dst: Image.Image, src: Image.Image, x: float, y: float
) -> None:
    """Alpha-composite ``src`` at a (possibly negative) offset, clipping edges."""
    x, y = int(round(x)), int(round(y))
    if x < 0:
        src = src.crop((-x, 0, src.width, src.height))
        x = 0
    if y < 0:
        src = src.crop((0, -y, src.width, src.height))
        y = 0
    if x + src.width > dst.width:
        src = src.crop((0, 0, dst.width - x, src.height))
    if y + src.height > dst.height:
        src = src.crop((0, 0, src.width, dst.height - y))
    if src.width > 0 and src.height > 0:
        dst.alpha_composite(src, (x, y))


def _place_feature_at(
    layer: Image.Image, scale: float, dx: float, dy: float
) -> Image.Image:
    """Scale a feature layer around the head centre and move it into place."""
    size = max(1, int(round(HEAD_SIZE * scale)))
    resized = layer.resize((size, size), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (0, 0, 0, 0))
    _composite_at(out, resized, dx, dy)
    return out


def _pair_eyes(
    candidates: list[tuple[float, float, int, int]],
    content_h: int,
) -> list[tuple[float, float, int, int]] | None:
    """Pick the most eye-like left/right pair out of the candidates.

    Eyes are level, sit on either side of the head centre and are roughly the
    same size.  Lower pairs win, which is what keeps white eyebrows from being
    mistaken for eyes on an elderly face.
    """
    best: tuple[float, tuple, tuple] | None = None
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            first, second = candidates[i], candidates[j]
            gap = abs(first[0] - second[0])
            if gap < HEAD_SIZE * 0.11 or gap > HEAD_SIZE * 0.58:
                continue
            if abs(first[1] - second[1]) > content_h * 0.08:
                continue
            mid = (first[0] + second[0]) / 2.0
            if abs(mid - HEAD_SIZE / 2.0) > HEAD_SIZE * 0.26:
                continue
            area_first = first[2] * first[3]
            area_second = second[2] * second[3]
            if min(area_first, area_second) < 0.50 * max(area_first, area_second):
                continue
            score = (first[1] + second[1]) / 2.0 - abs(mid - HEAD_SIZE / 2.0) * 0.10
            if best is None or score > best[0]:
                best = (score, first, second)
    if best is None:
        return None
    return sorted([best[1], best[2]], key=lambda eye: eye[0])


def _find_mouth_line(
    alpha: np.ndarray,
    val: np.ndarray,
    eye_cx: float,
    top_y: int,
    chin_y: int,
    face_w: float,
) -> tuple[float, float, int, int] | None:
    """Find the painted smile line between ``top_y`` and the chin.

    The lip line is far darker than skin, and it is the only wide, thin,
    horizontally centred dark shape in that band — hair is wider, the nostrils
    are narrower, the eyes are higher.  Proportions alone got this wrong on
    every generated face, so the drawn smile wins when present.  On a bearded
    face ``top_y`` is pushed below the moustache: its top shadow is dark too
    and would otherwise drag the mouth back up under the nose.
    """
    x0 = int(max(0, eye_cx - 0.30 * face_w))
    x1 = int(min(HEAD_SIZE, eye_cx + 0.30 * face_w))
    y0 = int(max(0, top_y + 3))
    y1 = int(min(HEAD_SIZE, chin_y + 0.02 * max(1.0, chin_y - top_y)))
    if x1 - x0 < 20 or y1 - y0 < 8:
        return None
    dark = ((alpha > 0) & (val < 0.32)).astype(np.uint8)
    dark[:y0] = 0
    dark[y1:] = 0
    dark[:, :x0] = 0
    dark[:, x1:] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(dark, 8)
    best: tuple[float, float, float, int, int] | None = None
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 18 or w < 14:
            continue
        if w > 0.40 * face_w:
            continue
        if h > max(14.0, 0.15 * (y1 - y0)):
            continue
        if w / float(max(h, 1)) < 1.8:
            continue
        cx, cy = float(centroids[index][0]), float(centroids[index][1])
        if abs(cx - eye_cx) > 0.20 * face_w:
            continue
        score = float(w) - 0.8 * abs(cx - eye_cx)
        if best is None or score > best[0]:
            best = (score, cx, cy, int(w), int(h))
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _detect_face_marks(
    head: Image.Image,
    face: tuple[float, int, int, int, str],
    content_top: int,
    content_h: int,
    *,
    bearded: bool = False,
    chin_y: int | None = None,
) -> dict | None:
    """Locate the eyes and mouth the model actually drew.

    The generated face is kept as art, so the animator needs real coordinates
    for the blink patch and the mouth.  Dark pupils that sit inside a white
    eye are the first choice; if a pupil is fused with the hair, the whites are
    paired instead.  The chin comes from the skin blob (extended under a
    beard), and the mouth from a grin's teeth or, failing that, from face
    proportions.
    """
    _centre, face_top, face_bottom, _face_width, _skin = face
    arr = np.array(head)
    alpha = arr[..., 3] > 200
    hsv = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0

    # Eyes first: big dark pupils are the clearest landmark on a cartoon face
    # and give the blink patch a natural size.  When a pupil is fused with the
    # hair (common on long-haired characters) fall back to the white of the eye.
    eye_top = max(0, int(content_top + 0.04 * content_h))
    eye_bottom = min(HEAD_SIZE, int(content_top + 0.70 * content_h))
    eyes: list[tuple[float, float, int, int]] | None = None
    bright = (alpha & (val >= 0.68) & (sat <= 0.36)).astype(np.uint8)

    dark = (alpha & (val <= 0.42)).astype(np.uint8)
    dark[:eye_top] = 0
    dark[eye_bottom:] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dcount, dlabels, dstats, dcent = cv2.connectedComponentsWithStats(dark, 8)
    pupils: list[tuple[float, float, int, int]] = []
    for index in range(1, dcount):
        area = int(dstats[index, cv2.CC_STAT_AREA])
        width = int(dstats[index, cv2.CC_STAT_WIDTH])
        height = int(dstats[index, cv2.CC_STAT_HEIGHT])
        if area < 300 or area > 5200 or height < 16 or width < 12:
            continue
        if not (0.55 <= width / float(height) <= 1.95):
            continue
        # A pupil sits in the white of an eye.  Hair, earrings and shadows do
        # not, which is what keeps the braid out of the eye search.
        blob = (dlabels == index).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((11, 11), np.uint8)) - cv2.dilate(
            blob, np.ones((3, 3), np.uint8)
        )
        if float(bright[ring > 0].mean()) < 0.10:
            continue
        pupils.append(
            (float(dcent[index][0]), float(dcent[index][1]), width, height)
        )
    eyes = _pair_eyes(pupils, content_h)

    if eyes is None:
        cols = np.nonzero(alpha[eye_top:eye_bottom].any(axis=0))[0]
        if cols.size:
            span = int(cols[-1] - cols[0])
            left = int(cols[0] + span * 0.06)
            right = int(cols[-1] - span * 0.06)
        else:
            left, right = int(HEAD_SIZE * 0.12), int(HEAD_SIZE * 0.88)

        bright[:eye_top] = 0
        bright[eye_bottom:] = 0
        bright[:, :left] = 0
        bright[:, right:] = 0
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(bright, 8)
        blobs: list[tuple[float, float, int, int]] = []
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            width = int(stats[index, cv2.CC_STAT_WIDTH])
            height = int(stats[index, cv2.CC_STAT_HEIGHT])
            if area < 60 or width < 6 or height < 6:
                continue
            if not (0.40 <= width / float(height) <= 2.2):
                continue
            blobs.append((float(centroids[index][0]), float(centroids[index][1]), width, height))
        eyes = _pair_eyes(blobs, content_h)
        if eyes is not None:
            # A sclera sliver is only part of the eye; round the blink box out.
            eyes = [
                (cx, cy, max(width, int(round(height * 1.05))), max(height, int(round(width * 0.95))))
                for cx, cy, width, height in eyes
            ]

    if eyes is None:
        return None

    eye_gap = eyes[1][0] - eyes[0][0]
    eye_y = (eyes[0][1] + eyes[1][1]) / 2.0
    eye_cx = (eyes[0][0] + eyes[1][0]) / 2.0

    # Prefer the caller's chin: _head_layer extends it under beards and stops
    # it above the collar, which the skin blob alone gets wrong (the blob can
    # end at the lips, which used to drag the mouth up onto the nose).
    if chin_y is None:
        silhouette_chin = HEAD_BOTTOM_IN_BOX - int(round(0.10 * content_h))
        lowest_chin = HEAD_BOTTOM_IN_BOX - int(round(0.02 * content_h))
        chin_y = silhouette_chin
        if face_bottom >= eye_y + 0.14 * content_h:
            if bearded:
                chin_y = face_bottom + int(round(0.45 * max(1, face_bottom - face_top)))
            else:
                chin_y = face_bottom + int(round(0.03 * content_h))
        chin_y = int(min(chin_y, lowest_chin))
    chin_y = int(chin_y)
    face_h = max(48.0, chin_y - eye_y)
    face_w = float(max(eye_gap * 1.9, 120.0))

    # The nose sits between the eyes and the mouth.  The closed-lip seam is
    # about 42% of the way from the nostril line down to the chin; the old
    # 0.60-of-eye-to-chin guess sat too high, so wide visemes opened upward
    # into the nose.  Derive it from the nose and chin instead.
    nose_y = int(round(eye_y + 0.40 * face_h))
    mouth_y = nose_y + 0.42 * max(1.0, chin_y - nose_y)
    mouth_y = min(mouth_y, chin_y - 0.08 * face_h)
    mouth_y = max(mouth_y, eye_y + 0.50 * face_h)
    mouth_w = float(max(50, min(92, eye_gap * 0.80)))

    moustache = None
    if bearded:
        found = _moustache_layer(head, alpha, val, eye_cx, eye_y, chin_y, face_w)
        # Only lift the mouth if the moustache really ends above it; a beard
        # outline can otherwise drag the mouth down onto the collar.
        if found is not None and found[1] < mouth_y - 4:
            moustache = found
            mouth_y = max(mouth_y, found[1] + 3)
    mouth_y = min(mouth_y, chin_y - 0.06 * face_h)
    mouth_y = max(mouth_y, eye_y + 0.34 * face_h)

    # The model's own smile line beats any proportion guess.  On a bearded face
    # start the search below the moustache, where the real mouth gap is.
    line_floor = nose_y + (
        (0.50 if bearded else 0.0) * max(1.0, chin_y - nose_y)
    )
    line_anchor = _find_mouth_line(
        alpha, val, eye_cx, int(round(line_floor)), chin_y, face_w
    )
    if line_anchor is not None:
        mouth_y = line_anchor[1]
        growth = 1.22 if bearded else 1.45
        mouth_w = float(max(48, min(92, line_anchor[2] * growth)))
        mouth_y = min(mouth_y, chin_y - 0.05 * face_h)
        mouth_y = max(mouth_y, eye_y + 0.30 * face_h)

    # A drawn grin leaves white teeth between dark lips.  A white moustache or
    # beard is also bright, so a candidate must be a single wide blob centred
    # on the face, with dark pixels above and below it.
    teeth = (alpha & (val >= 0.82) & (sat <= 0.24)).astype(np.uint8)
    teeth[: int(mouth_y - 0.10 * face_h)] = 0
    teeth[int(chin_y) :] = 0
    teeth[:, : int(eye_cx - face_w * 0.42)] = 0
    teeth[:, int(eye_cx + face_w * 0.42) :] = 0
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    tcount, tlabels, tstats, tcent = cv2.connectedComponentsWithStats(teeth, 8)
    grin: tuple[int, int, int, int, float, float] | None = None
    for index in range(1, tcount):
        area = int(tstats[index, cv2.CC_STAT_AREA])
        tw = int(tstats[index, cv2.CC_STAT_WIDTH])
        th = int(tstats[index, cv2.CC_STAT_HEIGHT])
        tx, ty = float(tcent[index][0]), float(tcent[index][1])
        if area < 40 or area > 2600:
            continue
        if tw < 1.5 * th or tw > 0.42 * face_w:
            continue
        if abs(tx - eye_cx) > 0.10 * face_w:
            continue
        blob = (tlabels == index).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((9, 9), np.uint8)) - cv2.dilate(
            blob, np.ones((3, 3), np.uint8)
        )
        ry, rx = np.nonzero(ring)
        above = ry < ty
        below = ry > ty
        dark_above = (
            float((val[ry[above], rx[above]] < 0.45).mean()) if above.any() else 0.0
        )
        dark_below = (
            float((val[ry[below], rx[below]] < 0.45).mean()) if below.any() else 0.0
        )
        if dark_above < 0.35 or dark_below < 0.15:
            continue
        if grin is None or area > grin[0]:
            grin = (area, tw, th, index, tx, ty)

    patch = None
    erase = False
    mouth_cx = eye_cx if line_anchor is None else line_anchor[0]
    if line_anchor is not None and bearded:
        # A bearded face's dark gap runs between two moustache curls, so its
        # centroid pulls sideways; keep it closer to the face's centre axis.
        mouth_cx = 0.5 * (line_anchor[0] + eye_cx)
    if grin is not None:
        _area, tw, th, _index, tx, ty = grin
        mouth_w = float(max(mouth_w, min(96, int(round(tw * 1.25)))))
        # On a 3/4 head the painted mouth is not on the eye midpoint, so follow
        # the grin horizontally.  Vertically keep the nose-to-chin anchor: the
        # teeth centroid is the middle of the old grin, not the lip seam, and
        # trusting it would lift the mouth again.
        mouth_cx = tx
        grin_seam = ty + th * 0.55
        if abs(grin_seam - mouth_y) <= 0.10 * face_h:
            mouth_y = grin_seam
        # The painted grin is wider than its white teeth strip, so size the
        # skin patch from the finished mouth width.  Otherwise the old smile
        # corners survive as tiny dark hooks beside the new mouth.
        patch = (mouth_cx, mouth_y, mouth_w * 0.75, max(10.0, mouth_w * 0.22))
        erase = True
        # The grin's own outline would come back with the moustache mask.
        moustache = None
    elif not bearded or moustache is not None:
        # Closed-mouth models leave no white teeth to detect, but they still
        # painted a smile.  If it is not erased, its upturned corners peek out
        # beside every open viseme.  Bearded faces are only patched when the
        # moustache layer is available to composite back over the mouths.
        erase = True
        patch = (mouth_cx, mouth_y, mouth_w * 0.75, max(10.0, mouth_w * 0.22))

    return {
        "eyes": [(e[0], e[1], e[2], e[3]) for e in eyes],
        "eye_cx": eye_cx,
        "eye_y": eye_y,
        "mouth": (mouth_cx, mouth_y, mouth_w),
        "nose_y": nose_y,
        "moustache": moustache[0] if moustache is not None else None,
        "patch": patch,
        "erase_mouth": erase,
    }


def _patch_mouth(
    head: Image.Image, patch: tuple[float, float, float, float], skin: str
) -> None:
    """Soft skin pad over a drawn mouth, so the mouth layers own the mouth.

    A flat colour never matches a shaded jaw, so the tone is sampled from the
    lit cheeks beside the mouth and painted through a rounded-rectangle mask:
    the thin smile line and its upturned corners are gone, the cheek shading
    survives, and the feathered edge leaves no visible oval.
    """
    cx, cy, rx, ry = patch
    arr = np.array(head)
    ys, xs = np.mgrid[0:HEAD_SIZE, 0:HEAD_SIZE]
    dx = np.abs(xs - cx) / max(rx, 1.0)
    dy = np.abs(ys - cy) / max(ry, 1.0)
    # Rounded-rectangle falloff: a plain ellipse misses the upturned corners
    # of a smile, a hard box leaves a visible edge.
    radius = (dx ** 4 + dy ** 4) ** 0.25
    mask = np.clip((1.0 - radius) / 0.30, 0.0, 1.0) ** 1.3
    mask *= (arr[..., 3] > 200).astype(np.float32)
    mask_image = Image.fromarray((mask * 255.0).astype(np.uint8), "L")

    # Sample the cheeks on either side of the mouth, at the same height, so the
    # fill carries the lit skin tone instead of the shadow under the lower lip
    # or the dark hair at the face edge.  Bias to the brighter cheek.
    skin_rgb = np.array(_hex_to_rgb(skin), dtype=np.float32)
    samples = []
    for side in (-1.0, 1.0):
        x0 = int(round(cx + side * (rx + 7)))
        y0, y1 = int(round(cy - ry)), int(round(cy + ry))
        xa, xb = max(0, x0 - 7), min(HEAD_SIZE, x0 + 8)
        window = arr[max(0, y0):max(0, y1), xa:xb]
        if window.size:
            colours = window[..., :3][window[..., 3] > 200].astype(np.float32)
            if colours.size:
                keep = colours[np.linalg.norm(colours - skin_rgb, axis=1) < 70.0]
                if keep.shape[0] >= 12:
                    samples.append(keep)
    fill_colour = skin
    if samples:
        pooled = np.concatenate(samples, axis=0)
        brightness = pooled.mean(axis=1)
        cut = np.percentile(brightness, 62)
        lit = pooled[brightness >= cut]
        if lit.shape[0] >= 10:
            fill_colour = _rgb_to_hex(np.median(lit, axis=0))

    fill = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (*_hex_to_rgb(fill_colour), 255))
    fill.putalpha(mask_image)
    head.alpha_composite(fill)


def _moustache_layer(
    head: Image.Image,
    alpha: np.ndarray,
    val: np.ndarray,
    eye_cx: float,
    eye_y: float,
    chin_y: int,
    face_width: float,
) -> tuple[Image.Image, int] | None:
    """Cut the moustache out of the face so open mouths can slide under it."""
    dist = cv2.distanceTransform(alpha.astype(np.uint8), cv2.DIST_L2, 5)
    y0 = int(max(0, eye_y + 0.28 * (chin_y - eye_y)))
    y1 = int(min(HEAD_SIZE, chin_y + 8))
    x0 = int(max(0, eye_cx - face_width * 0.55))
    x1 = int(min(HEAD_SIZE, eye_cx + face_width * 0.55))
    mask = np.zeros(val.shape, np.uint8)
    if y1 <= y0 or x1 <= x0:
        return None
    mask[y0:y1, x0:x1] = (
        (val[y0:y1, x0:x1] < 0.46) & (dist[y0:y1, x0:x1] > 4.0)
    ).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int(mask.sum()) < 150:
        return None
    rows = np.nonzero(mask.sum(axis=1) > 2)[0]
    if rows.size == 0:
        return None
    layer = head.copy()
    layer.putalpha(
        ImageChops.multiply(head.getchannel("A"), Image.fromarray(mask * 255))
    )
    return layer, int(rows[-1])


def _closed_eyes(
    head: Image.Image,
    eyes: list[tuple[float, float, int, int]],
    skin: str,
) -> Image.Image:
    """A skin patch plus lash line over the model's open eyes."""
    layer = head.copy()
    mask = Image.new("L", (HEAD_SIZE, HEAD_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    for cx, cy, width, height in eyes:
        rx = width * 0.62 + max(6.0, width * 0.10)
        ry = height * 0.62 + max(5.0, height * 0.10)
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(2.5))
    mask = ImageChops.multiply(
        mask, head.getchannel("A").filter(ImageFilter.GaussianBlur(2.0))
    )
    patch = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (*_hex_to_rgb(skin), 255))
    patch.putalpha(mask)
    layer.alpha_composite(patch)

    draw = ImageDraw.Draw(layer)
    lash = "#2B1A12"
    for cx, cy, width, height in eyes:
        half = max(8.0, width * 0.52)
        draw.arc(
            (cx - half, cy - height * 0.42, cx + half, cy + height * 0.34),
            18,
            162,
            fill=lash,
            width=max(3, int(round(height * 0.12))),
        )
        for dx in (-0.55, 0.55):
            draw.line(
                [
                    (cx + half * dx, cy + height * 0.10),
                    (cx + half * dx * 1.22, cy + height * 0.30),
                ],
                fill=lash,
                width=max(2, int(round(height * 0.06))),
            )
    return layer


def _model_mouths(
    head: Image.Image,
    marks: dict,
    spec: CharacterSpec,
    skin: str,
    skin_shadow: str,
) -> dict[str, Image.Image]:
    """Mouth layers placed on the model's mouth; A/X stay transparent."""
    feature_spec = replace(
        spec,
        skin=skin,
        skin_shadow=skin_shadow,
        lip=_mix(skin, "#B0524A", 0.55),
        eye="#2B1A12",
    )
    mx, my, mouth_w = marks["mouth"]
    scale = max(0.60, min(1.20, mouth_w / 70.0))
    moustache = marks.get("moustache")
    erase = bool(marks.get("erase_mouth"))
    # Visemes are drawn around the neutral centre and tall ones (D/H) grow in
    # both directions.  Keep the neutral alignment, but never let a tall
    # viseme's upper lip climb over the nose: clamp its top edge below the
    # detected nose and let the jaw drop downward instead.
    base_dy = my - 352.0 * scale
    nose_y = marks.get("nose_y")
    lip_limit = float(nose_y) + 5.0 if nose_y is not None else None
    layers: dict[str, Image.Image] = {}
    for shape in MOUTH_SHAPES:
        if shape in ("A", "X") and not erase:
            layers[shape] = Image.new("RGBA", (HEAD_SIZE, HEAD_SIZE), (0, 0, 0, 0))
            continue
        feature = draw_mouth(feature_spec, shape)
        bbox = feature.getbbox()
        top = bbox[1] if bbox else 352
        dy = base_dy
        if lip_limit is not None:
            dy = max(dy, lip_limit - top * scale)
        layer = _place_feature_at(
            feature,
            scale,
            mx - 240.0 * scale,
            dy,
        )
        if moustache is not None:
            _composite_at(layer, moustache, 0, 0)
        layers[shape] = layer
    return layers



# ---------------------------------------------------------------------------
# Body and arms
# ---------------------------------------------------------------------------
def _remove_arms(
    alpha: np.ndarray,
    geom: Geometry,
    *,
    sides: tuple[str, ...] = ("left", "right"),
) -> np.ndarray:
    """Clear the arm components that were cut into their own layers.

    Only real, separated arm components are removed.  When the arms are painted
    into the torso they stay on the body (and the arm layers are empty), so the
    kurta is never punched through with a rectangular hole.
    """
    out = alpha.copy()
    for side in sides:
        mask = geom.arms.get(side)
        if mask is not None:
            out[mask] = 0
    return out


def _body_layer(
    cutout: Image.Image,
    geom: Geometry,
    scale: float,
    position: tuple[int, int],
) -> Image.Image:
    """Torso + legs, with the head and arms taken out."""
    left, top, right, bottom = geom.bbox
    arr = np.array(cutout)
    arr[..., 3] = _remove_arms(arr[..., 3], geom)

    # Keep a little neck under the chin so a bobbing head never opens a gap.
    chin_src = geom.head[3] - top
    cut = chin_src - int(round(34 / max(scale, 1e-6)))
    ramp = np.clip(
        (np.arange(arr.shape[0]) - cut) / max(1.0, 14 / max(scale, 1e-6)),
        0.0,
        1.0,
    )
    arr[..., 3] = (arr[..., 3].astype(np.float32) * ramp[:, None]).astype(np.uint8)
    # The retained band still carries the model's hair and sheet background.
    # Repaint it with the chin's own tone so no dark sliver peeks out beside
    # the neck when the head layer does not cover it exactly.
    chin_row = min(arr.shape[0] - 1, chin_src + int(round(6 / max(scale, 1e-6))))
    if chin_row > 0:
        arr[: max(0, chin_src), :, :3] = arr[chin_row, :, :3][None, :, :]

    body = _paste_scaled(Image.fromarray(arr), scale, position)
    return body


def _arm_layers(
    cutout: Image.Image,
    geom: Geometry,
    scale: float,
    position: tuple[int, int],
    spec: CharacterSpec,
    body: Image.Image | None = None,
) -> dict[str, dict[str, Image.Image]]:
    """Build the four gesture layers per side by rotating the arm at the shoulder."""
    left, top, right, bottom = geom.bbox
    source = np.array(cutout)
    base_alpha = source[..., 3]
    body_alpha = np.array(body)[..., 3] if body is not None else None
    layers: dict[str, dict[str, Image.Image]] = {}

    for side in ("left", "right"):
        mask = geom.arms.get(side)
        if mask is None:
            # The generated figure has its arms painted into the torso.  Cutting
            # a band out of the kurta and rotating it tears the outfit, so keep
            # the baked arms on the body and emit empty gesture layers: the
            # animator's pose blends then stay invisible instead of flinging a
            # sleeve into the background.
            blank = Image.new("RGBA", (CHAR_W, CHAR_H), (0, 0, 0, 0))
            layers[side] = {pose: blank.copy() for pose in ARM_POSES}
            continue

        arm_alpha = np.where(mask, base_alpha, 0).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        pivot_x = float(np.median(xs[ys <= ys.min() + max(4, int(geom.fig_h * 0.02))]))
        pivot_y = float(ys.min())
        # Pull the joint in from the outer edge of the sleeve to the actual
        # shoulder socket, so the cap sits on the body.
        pivot_x += ((geom.center_x - left) - pivot_x) * 0.14
        arm_width = int(stats_width(mask))

        arm_rgba = source.copy()
        arm_rgba[..., 3] = arm_alpha
        arm_image = _paste_scaled(Image.fromarray(arm_rgba), scale, position)

        pivot = (
            position[0] + pivot_x * scale,
            position[1] + pivot_y * scale,
        )
        sleeve = _median_colour(
            arm_image,
            (
                int(pivot[0] - 40),
                int(pivot[1] - 10),
                int(pivot[0] + 40),
                int(pivot[1] + 55),
            ),
            fallback=spec.kurta,
        )
        cap_radius = max(20, min(34, int(arm_width * scale * 0.30)))

        variants: dict[str, Image.Image] = {}
        for pose in ARM_POSES:
            angle = ARM_ANGLES[side][pose]
            rotated = (
                arm_image
                if abs(angle) < 0.01
                else arm_image.rotate(
                    angle,
                    resample=Image.Resampling.BICUBIC,
                    center=pivot,
                )
            )
            cap = Image.new("RGBA", rotated.size, (0, 0, 0, 0))
            ImageDraw.Draw(cap).ellipse(
                (
                    pivot[0] - cap_radius,
                    pivot[1] - cap_radius,
                    pivot[0] + cap_radius,
                    pivot[1] + cap_radius,
                ),
                fill=(*_hex_to_rgb(sleeve), 255),
            )
            cap = cap.filter(ImageFilter.GaussianBlur(1.1))
            if body_alpha is not None:
                cap_array = np.array(cap)
                cap_array[..., 3] = (
                    cap_array[..., 3].astype(np.float32) * (body_alpha > 0)
                ).astype(np.uint8)
                cap = Image.fromarray(cap_array)
            rotated.alpha_composite(cap)
            variants[pose] = rotated
        layers[side] = variants
    return layers


def stats_width(mask: np.ndarray) -> int:
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[-1] - cols[0] + 1) if cols.size else 0


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
def _palette(
    body: Image.Image, head: Image.Image, spec: CharacterSpec, hair: str, skin: str
) -> dict:
    kurta = _median_colour(
        body,
        (CENTER_X - 90, _anchor_y(spec) + 560, CENTER_X + 90, _anchor_y(spec) + 720),
        fallback=spec.kurta,
    )
    dhoti = _median_colour(
        body,
        (CENTER_X - 90, 1120, CENTER_X + 90, 1280),
        fallback=spec.dhoti,
    )
    return {
        "skin": skin,
        "kurta": kurta,
        "dhoti": dhoti,
        "turban": _mix(hair, spec.turban, 0.5),
        "saree": kurta,
        "blouse": kurta,
        "pallu": _shade(kurta, 1.12),
    }
# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------
def _inherited_voice(spec: CharacterSpec) -> dict:
    """Borrow a cloned reference voice from a starter rig of the same gender.

    The cast manager can only hand Chatterbox a reference WAV when the rig
    carries one; without it the line silently falls back to a stock XTTS
    speaker.  Reusing an existing clone keeps the new character in the same
    voice family as the rest of the cast.
    """
    starters = (
        ("anita_behen", "didi_gangabai", "kamla_bua")
        if str(spec.gender).lower() == "female"
        else ("viraj_kisan", "dadaji_kaka", "elder_vishnu")
    )
    for name in starters:
        rig_path = config.CHARACTERS_DIR / name / "rig.json"
        if not rig_path.exists():
            continue
        try:
            rig = json.loads(rig_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        voice = rig.get("voice") or {}
        if voice.get("xtts_speaker_wav"):
            return {
                "xtts_speaker": voice.get("xtts_speaker", ""),
                "xtts_speaker_wav": voice["xtts_speaker_wav"],
            }
    return {}


def slice_sheet(
    sheet_path: Path,
    out_dir: Path,
    spec: CharacterSpec,
    *,
    description: str = "",
    face_turn: int = 1,
    allow_any: bool = False,
    prompt: str = "",
    seed: int = 0,
) -> Path:
    """Cut one generated sheet into the pipeline's layer set + rig.json."""
    logger = get_logger()
    sheet_path = Path(sheet_path)
    out_dir = Path(out_dir)
    sheet = Image.open(sheet_path).convert("RGBA")
    keyed = _key_background(sheet)
    alpha = np.array(keyed)[..., 3]
    geom = analyse(alpha)

    left, top, right, bottom = geom.bbox
    if left <= 1 or top <= 1 or right >= sheet.width - 1 or bottom >= sheet.height - 1:
        raise RigIncompatible(
            "The character touches the sheet edge; regenerate with a full-body "
            "framing and some margin"
        )
    ratio = geom.head_h / float(geom.fig_h)
    if not allow_any and not (MIN_HEAD_RATIO <= ratio <= MAX_HEAD_RATIO):
        raise RigIncompatible(
            f"Head is {ratio:.0%} of the figure (expected "
            f"{MIN_HEAD_RATIO:.0%}-{MAX_HEAD_RATIO:.0%}); the model ignored the "
            "cartoon proportions"
        )

    scale, position_x, position_y = _alignment(geom, spec)
    position = (position_x, position_y)
    cutout = keyed.crop(geom.bbox)

    body = _body_layer(cutout, geom, scale, position)
    head, content_h, eyes_open, eyes_closed, mouths, skin, hair = _head_layer(
        keyed, geom, spec, turn=face_turn
    )
    arms = _arm_layers(cutout, geom, scale, position, spec, body=body)
    palette = _palette(body, head, spec, hair, skin)

    out_dir.mkdir(parents=True, exist_ok=True)
    body.save(out_dir / "body.png", compress_level=6)
    head.save(out_dir / "head.png", compress_level=6)
    eyes_open.save(out_dir / "eyes_open.png", compress_level=6)
    eyes_closed.save(out_dir / "eyes_closed.png", compress_level=6)
    for shape, layer in mouths.items():
        layer.save(out_dir / f"mouth_{shape}.png", compress_level=6)
    for side, variants in arms.items():
        for pose, layer in variants.items():
            layer.save(out_dir / f"arm_{side}_{pose}.png", compress_level=6)

    anchor_y = _anchor_y(spec)
    rig = {
        "name": spec.name,
        "display_name": spec.display_name,
        "display_hi": spec.display_hi,
        "canvas": [CHAR_W, CHAR_H],
        "head_anchor": [HEAD_ANCHOR[0], anchor_y],
        "head_size": [HEAD_SIZE, HEAD_SIZE],
        "center_x": CENTER_X,
        "foot_y": FOOT_Y,
        "visible_top": 40,
        "body": "body.png",
        "head": "head.png",
        "eyes": {"open": "eyes_open.png", "closed": "eyes_closed.png"},
        "mouths": {shape: f"mouth_{shape}.png" for shape in MOUTH_SHAPES},
        "arms": {
            side: {pose: f"arm_{side}_{pose}.png" for pose in ARM_POSES}
            for side in ("left", "right")
        },
        "voice": {
            "en": spec.voice_en,
            "hi": spec.voice_hi,
            "speed": spec.speed,
            "pitch": spec.pitch,
            **_inherited_voice(spec),
        },
        "accent": spec.accent,
        "palette": palette,
        "gender": spec.gender,
        "age": spec.age,
        "ai_generated": True,
        "arms_separable": all(geom.arms.get(side) is not None for side in ("left", "right")),
        "description": description.strip(),
        "source": {
            "engine": "comfyui-flux2",
            "sheet": str(sheet_path),
            "prompt": prompt,
            "seed": int(seed),
            "head_ratio": round(ratio, 4),
            "head_px": int(content_h),
        },
    }
    rig_path = out_dir / "rig.json"
    save_json(rig_path, rig)
    logger.info(
        "AI rig ready: %s (head %.0f%%, %d arm layers)",
        out_dir.name,
        ratio * 100,
        len(arms) * len(ARM_POSES),
    )
    return rig_path


# ---------------------------------------------------------------------------
# Generation + fallback
# ---------------------------------------------------------------------------
def _pose_reference(path: Path, spec: CharacterSpec) -> Path:
    """A mannequin in the exact stage pose, for img2img / ControlNet."""
    width, height = config.AI_CHARACTER_WIDTH, config.AI_CHARACTER_HEIGHT
    canvas = Image.new("RGB", (width, height), (0, 176, 64))
    draw = ImageDraw.Draw(canvas)
    unit = height / 1350.0
    anchor = _anchor_y(spec)
    head_top = (anchor + HEAD_TOP_IN_BOX) * unit
    head_bottom = (anchor + HEAD_BOTTOM_IN_BOX) * unit
    centre = width / 2
    head_w = HEAD_CONTENT_W * unit
    draw.ellipse(
        (centre - head_w / 2, head_top, centre + head_w / 2, head_bottom),
        fill=(245, 214, 180),
    )
    neck_w = 70 * unit
    draw.rectangle(
        (centre - neck_w / 2, head_bottom - 20 * unit, centre + neck_w / 2, head_bottom + 60 * unit),
        fill=(235, 198, 162),
    )
    shoulder_y = (anchor + 520) * unit
    hip_y = 980 * unit
    draw.polygon(
        [
            (centre - 210 * unit, shoulder_y),
            (centre + 210 * unit, shoulder_y),
            (centre + 170 * unit, hip_y),
            (centre - 170 * unit, hip_y),
        ],
        fill=(120, 150, 180),
    )
    for sign in (-1, 1):
        shoulder = (centre + sign * 195 * unit, shoulder_y + 10 * unit)
        elbow = (centre + sign * 275 * unit, shoulder_y + 230 * unit)
        wrist = (centre + sign * 300 * unit, shoulder_y + 430 * unit)
        draw.line([shoulder, elbow], fill=(120, 150, 180), width=int(62 * unit))
        draw.line([elbow, wrist], fill=(235, 198, 162), width=int(46 * unit))
        draw.ellipse(
            (wrist[0] - 26 * unit, wrist[1] - 10 * unit, wrist[0] + 26 * unit, wrist[1] + 52 * unit),
            fill=(235, 198, 162),
        )
    for sign in (-1, 1):
        draw.rectangle(
            (centre + sign * 20 * unit - (55 * unit if sign < 0 else 0), hip_y, centre + sign * 20 * unit + 55 * unit, 1325 * unit),
            fill=(200, 190, 170),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def create_ai_character(
    spec: CharacterSpec,
    out_dir: Path,
    description: str = "",
    *,
    force: bool = False,
    sheet: Path | None = None,
    client: CharacterComfyClient | None = None,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    use_init_image: bool = False,
    control_image: Path | None = None,
    controlnet: str | None = None,
    allow_any: bool = False,
    fallback: bool = False,
) -> Path:
    """Generate (or slice) one AI character rig.

    ``sheet`` skips ComfyUI entirely and slices an existing image, which is how
    the self-test and offline re-slices work.
    """
    logger = get_logger()
    out_dir = Path(out_dir)
    rig_path = out_dir / "rig.json"
    if (
        rig_path.exists()
        and (out_dir / "body.png").exists()
        and (out_dir / "head.png").exists()
        and not force
    ):
        return rig_path

    prompt = ""
    used_seed = int(seed if seed is not None else config.AI_CHARACTER_SEED)
    sheet_path = Path(sheet) if sheet else None

    try:
        if sheet_path is None:
            prompt = character_prompt(description, spec)
            sheet_dir = config.OUTPUT_DIR / "character_sheets"
            sheet_dir.mkdir(parents=True, exist_ok=True)
            sheet_path = sheet_dir / f"{spec.name}.png"
            width = int(width or config.AI_CHARACTER_WIDTH)
            height = int(height or config.AI_CHARACTER_HEIGHT)
            steps = int(steps or config.AI_CHARACTER_STEPS)

            own_client = client is None
            client = client or CharacterComfyClient()
            try:
                if not client.ensure_server():
                    raise ComfyUnavailable(f"ComfyUI is not reachable at {client.url}")
                control = controlnet or config.COMFY_CHAR_CONTROLNET or None
                init_path = None
                if use_init_image:
                    init_path = _pose_reference(
                        config.OUTPUT_DIR / "character_sheets" / "_pose_ref.png", spec
                    )
                retries = max(1, config.AI_CHARACTER_RETRIES)
                last_error: Exception | None = None
                for attempt in range(1, retries + 1):
                    logger.info(
                        "Generating AI character %s (%d/%d)", spec.name, attempt, retries
                    )
                    client.generate_sheet(
                        prompt,
                        sheet_path,
                        width=width,
                        height=height,
                        seed=used_seed + attempt * 977,
                        steps=steps,
                        init_image=init_path,
                        denoise=config.AI_CHARACTER_DENOISE if init_path else 1.0,
                        control_image=control_image,
                        controlnet=control,
                    )
                    try:
                        rig_path = slice_sheet(
                            sheet_path,
                            out_dir,
                            spec,
                            description=description,
                            allow_any=allow_any,
                            prompt=prompt,
                            seed=used_seed + attempt * 977,
                        )
                        break
                    except RigIncompatible as exc:
                        last_error = exc
                        logger.warning("Sheet rejected: %s", exc)
                else:
                    raise RigIncompatible(str(last_error or "no usable sheet"))
            finally:
                if own_client:
                    client.close()
        else:
            rig_path = slice_sheet(
                sheet_path,
                out_dir,
                spec,
                description=description,
                allow_any=allow_any,
                prompt=prompt,
                seed=used_seed,
            )

        rig = json.loads(Path(rig_path).read_text(encoding="utf-8"))
        rig["description"] = description.strip()
        rig["custom"] = True
        save_json(Path(rig_path), rig)
        return Path(rig_path)
    except Exception as exc:
        if not fallback:
            raise
        logger.warning("AI rig failed for %s (%s); drawing the fallback", spec.name, exc)
        from .asset_generator import build_character

        return build_character(spec, out_dir, force=True)


# ---------------------------------------------------------------------------
# Preview + self test
# ---------------------------------------------------------------------------
def compose_preview(rig_dir: Path, out_path: Path) -> Path:
    """Composite one frame of the rig so a human can eyeball it."""
    rig_dir = Path(rig_dir)
    rig = json.loads((rig_dir / "rig.json").read_text(encoding="utf-8"))
    canvas = Image.new("RGBA", (CHAR_W, CHAR_H), (0, 0, 0, 0))
    canvas.alpha_composite(Image.open(rig_dir / rig["body"]).convert("RGBA"))
    for side in ("left", "right"):
        canvas.alpha_composite(
            Image.open(rig_dir / rig["arms"][side]["idle"]).convert("RGBA")
        )
    if rig.get("hair"):
        canvas.alpha_composite(Image.open(rig_dir / rig["hair"]).convert("RGBA"))
    head = Image.new("RGBA", tuple(rig["head_size"]), (0, 0, 0, 0))
    head.alpha_composite(Image.open(rig_dir / rig["head"]).convert("RGBA"))
    head.alpha_composite(Image.open(rig_dir / rig["eyes"]["open"]).convert("RGBA"))
    head.alpha_composite(Image.open(rig_dir / rig["mouths"]["A"]).convert("RGBA"))
    canvas.alpha_composite(head, tuple(rig["head_anchor"]))

    background = Image.new("RGB", (CHAR_W, CHAR_H), (244, 232, 208))
    draw = ImageDraw.Draw(background)
    for y in range(CHAR_H):
        shade = 244 - int(28 * y / CHAR_H)
        draw.line([(0, y), (CHAR_W, y)], fill=(shade, shade - 12, shade - 34))
    background.paste(canvas, (0, 0), canvas)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    background.save(out_path)
    return out_path


def _synthetic_sheet(spec: CharacterSpec, path: Path, *, gap: int = 24) -> Path:
    """Composite a starter rig on green so the slicer can be tested offline."""
    source_name = "anita_behen" if spec.gender == "female" else "viraj_kisan"
    folder = config.CHARACTERS_DIR / source_name
    rig = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
    canvas = Image.new("RGBA", (CHAR_W, CHAR_H), (0, 0, 0, 0))
    canvas.alpha_composite(Image.open(folder / rig["body"]).convert("RGBA"))
    for side in ("left", "right"):
        arm = Image.open(folder / rig["arms"][side]["idle"]).convert("RGBA")
        canvas.alpha_composite(arm, (-gap if side == "left" else gap, 0))
    if rig.get("hair"):
        canvas.alpha_composite(Image.open(folder / rig["hair"]).convert("RGBA"))
    head = Image.new("RGBA", tuple(rig["head_size"]), (0, 0, 0, 0))
    head.alpha_composite(Image.open(folder / rig["head"]).convert("RGBA"))
    head.alpha_composite(Image.open(folder / rig["eyes"]["open"]).convert("RGBA"))
    head.alpha_composite(Image.open(folder / rig["mouths"]["A"]).convert("RGBA"))
    canvas.alpha_composite(head, tuple(rig["head_anchor"]))

    sheet = Image.new("RGB", (1024, 1536), (0, 176, 64))
    width, height = int(CHAR_W * 0.95), int(CHAR_H * 0.95)
    figure = canvas.resize((width, height), Image.Resampling.LANCZOS)
    sheet.paste(figure, ((1024 - width) // 2, (1536 - height) // 2), figure)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def _self_test() -> int:
    from .character_factory import make_spec

    config.ensure_directories()
    spec = make_spec(
        "AI Self Test",
        "kind woman, green saree, bun and bindi",
        name="ai_selftest",
        gender_hint="female",
        age_hint="middle",
    )
    root = config.OUTPUT_DIR / "selftest"
    sheet = _synthetic_sheet(spec, root / "sheet.png")
    out_dir = root / "rig"
    rig_path = slice_sheet(
        sheet,
        out_dir,
        spec,
        description="synthetic slicer test",
        allow_any=True,
    )
    preview = compose_preview(out_dir, root / "preview.png")
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    checks = {
        "body": (out_dir / "body.png", (CHAR_W, CHAR_H)),
        "head": (out_dir / "head.png", (HEAD_SIZE, HEAD_SIZE)),
        # eyes_open is transparent on purpose: the model's own eyes show
        # through, and only the blink patch needs pixels.
        "eyes_open": (out_dir / "eyes_open.png", (HEAD_SIZE, HEAD_SIZE)),
        "eyes": (out_dir / "eyes_closed.png", (HEAD_SIZE, HEAD_SIZE)),
        "mouth": (out_dir / "mouth_D.png", (HEAD_SIZE, HEAD_SIZE)),
        "arm": (out_dir / "arm_left_wave.png", (CHAR_W, CHAR_H)),
    }
    for name, (file, expected) in checks.items():
        with Image.open(file) as image:
            if image.size != expected:
                raise SystemExit(f"{name}: {image.size} != {expected}")
            # Arm layers stay empty when the generated arms are painted into
            # the torso; the files must still exist and match the canvas.
            if image.getbbox() is None and name not in ("arm", "eyes_open"):
                raise SystemExit(f"{name}: layer is empty")
    print(f"sheet    {sheet}")
    print(f"rig      {rig_path}")
    print(f"preview  {preview}")
    print(
        "head     %.0f%% of figure, %dpx content"
        % (
            rig["source"]["head_ratio"] * 100,
            rig["source"]["head_px"],
        )
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    from .character_factory import create_character, make_spec

    parser = argparse.ArgumentParser(
        description="Generate AI character rigs with the local ComfyUI"
    )
    parser.add_argument("--name", help="rig folder name")
    parser.add_argument("--display", help="display name")
    parser.add_argument("--desc", default="", help="short visual description")
    parser.add_argument("--gender", choices=("male", "female"))
    parser.add_argument("--age", choices=("child", "young", "middle", "elder"))
    parser.add_argument("--sheet", type=Path, help="slice this PNG instead of generating")
    parser.add_argument("--out", type=Path, help="output folder (defaults to assets/characters)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-any", action="store_true", help="accept odd head ratios")
    parser.add_argument("--init-image", action="store_true", help="use the pose guide for img2img")
    parser.add_argument("--fallback", action="store_true", help="draw a rig if AI fails")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()

    if args.sheet:
        if not args.name:
            parser.error("--sheet needs --name")
        spec = make_spec(
            args.display or args.name,
            args.desc,
            name=args.name,
            gender_hint=args.gender,
            age_hint=args.age,
        )
        out_dir = args.out or (config.CHARACTERS_DIR / spec.name)
        rig_path = slice_sheet(
            args.sheet,
            out_dir,
            spec,
            description=args.desc,
            allow_any=args.allow_any,
        )
        print(rig_path)
        return 0

    if not args.name:
        parser.error("--name is required")
    result = create_character(
        args.display or args.name,
        args.desc,
        name=args.name,
        force=args.force,
        gender=args.gender,
        age=args.age,
        prefer_ai=True,
        ai_allow_any=args.allow_any,
        ai_init_image=args.init_image,
        ai_strict=not args.fallback,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


