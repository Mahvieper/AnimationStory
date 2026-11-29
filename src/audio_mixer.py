"""Per-scene audio mixing: dialogue, music bed with ducking, and SFX.

Everything is rendered to one 48 kHz stereo WAV per scene so the final
assembly can crossfade audio and video with identical durations.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .timeline import SceneTimeline
from .utils import get_logger

SR = 48000


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _resample(samples: np.ndarray, src_sr: int, dst_sr: int = SR) -> np.ndarray:
    if src_sr == dst_sr:
        return samples
    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(src_sr), int(dst_sr))
        return resample_poly(samples, dst_sr // divisor, int(src_sr) // divisor)
    except Exception:
        times = np.arange(0, len(samples) / src_sr, 1.0 / dst_sr)
        return np.interp(times, np.arange(len(samples)) / src_sr, samples)


def load_stereo(path: Path, *, duration: float | None = None) -> np.ndarray:
    """Load any local audio file as float32 stereo at 48 kHz."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != SR:
        data = np.stack([_resample(data[:, ch], sr) for ch in range(2)], axis=1)
    if duration is not None:
        target = int(round(duration * SR))
        if len(data) < target:
            data = np.pad(data, ((0, target - len(data)), (0, 0)))
        else:
            data = data[:target]
    return data.astype(np.float32)


def _loop_to_length(data: np.ndarray, length: int) -> np.ndarray:
    if len(data) >= length:
        return data[:length]
    repeats = int(math.ceil(length / max(1, len(data))))
    tiled = np.tile(data, (repeats, 1))
    return tiled[:length]


def _place(target: np.ndarray, clip: np.ndarray, start: float, gain: float, pan: float) -> None:
    index = int(round(start * SR))
    if index >= len(target) or len(clip) == 0:
        return
    end = min(len(target), index + len(clip))
    chunk = clip[: end - index] * gain
    left = math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    right = math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    target[index:end, 0] += chunk[:, 0] * left
    target[index:end, 1] += chunk[:, 1] * right


# ---------------------------------------------------------------------------
# Mixing
# ---------------------------------------------------------------------------
def build_scene_audio(
    scene: SceneTimeline,
    out_path: Path,
    *,
    force: bool = False,
) -> Path:
    logger = get_logger()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force and out_path.stat().st_size > 4096:
        return out_path

    length = int(round(scene.duration * SR))
    mix = np.zeros((length, 2), dtype=np.float32)

    # --- music bed ------------------------------------------------------
    bgm_path = config.BGM_DIR / f"{scene.bgm}.wav"
    if bgm_path.exists():
        bed = load_stereo(bgm_path)
        bed = _loop_to_length(bed, length)

        envelope = np.ones(length, dtype=np.float32)
        for clip in scene.clips:
            start = max(0, int((clip.start - 0.14) * SR))
            end = min(length, int((clip.end + 0.30) * SR))
            if end > start:
                envelope[start:end] = 0.20
        # Smooth attack/release so ducking is inaudible.
        window = max(1, int(0.22 * SR))
        kernel = np.ones(window, dtype=np.float32) / window
        envelope = np.convolve(envelope, kernel, mode="same")
        envelope = np.clip(envelope, 0.18, 1.0)

        fade = int(0.9 * SR)
        if fade * 2 < length:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            envelope[:fade] *= ramp
            envelope[-fade:] *= ramp[::-1]

        mix += bed * (envelope * 0.22)[:, None]

    # --- ambience bed ---------------------------------------------------
    ambience_name = scene.ambience or "birds"
    ambience_path = config.AMBIENCE_DIR / f"{ambience_name}.wav"
    if not ambience_path.exists():
        ambience_path = config.AMBIENCE_DIR / "birds.wav"
    if ambience_path.exists():
        amb = load_stereo(ambience_path)
        amb = _loop_to_length(amb, length)
        # Duck the birds/street bed under dialogue so consonants stay crisp.
        amb_env = np.ones(length, dtype=np.float32)
        for clip in scene.clips:
            start = max(0, int((clip.start - 0.10) * SR))
            end = min(length, int((clip.end + 0.20) * SR))
            if end > start:
                amb_env[start:end] = 0.45
        window = max(1, int(0.30 * SR))
        kernel = np.ones(window, dtype=np.float32) / window
        amb_env = np.convolve(amb_env, kernel, mode="same")
        mix += amb * (amb_env * 0.075)[:, None]

    # --- dialogue -------------------------------------------------------
    for clip in scene.clips:
        if not clip.audio_path.exists():
            logger.warning("Missing dialogue audio: %s", clip.audio_path)
            continue
        voice = load_stereo(clip.audio_path)
        pan = 0.0
        for placement in scene.scene.characters_on_stage:
            if placement.name == clip.speaker:
                pan = max(-0.5, min(0.5, (placement.x_pos - 0.5) * 0.85))
                break
        _place(mix, voice, clip.start, 1.0, pan)

    # --- transition + story SFX -----------------------------------------
    if scene.index > 1:
        whoosh = config.SFX_DIR / "whoosh.wav"
        if whoosh.exists():
            _place(mix, load_stereo(whoosh), 0.02, 0.16, 0.0)
    if scene.index == 1:
        twinkle = config.SFX_DIR / "twinkle.wav"
        if twinkle.exists():
            _place(mix, load_stereo(twinkle), 0.15, 0.10, -0.15)

    _bgm, _amb, mood_sfx = config.MOOD_PALETTE.get(
        scene.bgm_mood, ("village_day", "birds", "whoosh")
    )
    mood_path = config.SFX_DIR / f"{mood_sfx}.wav"
    if mood_sfx not in {"whoosh", "twinkle"} and mood_path.exists():
        _place(mix, load_stereo(mood_path), 0.10, 0.12, 0.25)
    # A soft signature hit on the final beat of dramatic/joyful scenes.
    if scene.bgm_mood in {"festival", "celebration", "tense", "sad"} and scene.duration > 2.5:
        tail_path = config.SFX_DIR / f"{mood_sfx}.wav"
        if tail_path.exists():
            _place(mix, load_stereo(tail_path), max(0.0, scene.duration - 1.2), 0.09, -0.25)

    # --- finalisation ---------------------------------------------------
    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.95:
        mix *= 0.95 / peak

    fade_in = int(0.18 * SR)
    fade_out = int(0.55 * SR)
    if fade_in < length:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out < length:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    sf.write(out_path, np.clip(mix, -1.0, 1.0), SR, subtype="PCM_16")
    logger.info("Scene audio ready: %s (%.2fs)", out_path.name, scene.duration)
    return out_path
