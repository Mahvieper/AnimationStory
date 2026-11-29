"""Frame-accurate mouth-shape extraction.

Primary backend: Rhubarb Lip Sync 1.14 (phonetic recognizer, JSON export).
Fallback backend: a local energy/spectral-centroid viseme estimator so the
pipeline still animates if Rhubarb is missing or fails on a clip.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .utils import get_logger, run_command

VALID_SHAPES = set("ABCDEFGHX")
OPEN_SHAPES = set("CDEFGH")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _clean_shape(value: str) -> str:
    value = str(value).strip().upper()
    return value if value in VALID_SHAPES else "X"


def _ensure_coverage(cues: list[dict], duration: float) -> list[dict]:
    """Fill leading/trailing gaps and clamp to the audio duration."""
    if not cues:
        return [{"start": 0.0, "end": round(max(duration, 0.04), 3), "value": "X"}]
    cleaned = []
    for cue in cues:
        start = max(0.0, min(float(cue.get("start", 0.0)), duration))
        end = max(start, min(float(cue.get("end", start)), duration))
        if end - start < 0.01:
            continue
        cleaned.append(
            {"start": round(start, 3), "end": round(end, 3), "value": _clean_shape(cue.get("value", "X"))}
        )
    if not cleaned:
        return [{"start": 0.0, "end": round(max(duration, 0.04), 3), "value": "X"}]
    cleaned.sort(key=lambda c: (c["start"], c["end"]))
    if cleaned[0]["start"] > 0.02:
        cleaned.insert(0, {"start": 0.0, "end": cleaned[0]["start"], "value": "X"})
    if cleaned[-1]["end"] < duration - 0.02:
        cleaned.append({"start": cleaned[-1]["end"], "end": round(duration, 3), "value": "X"})
    return cleaned


class LipSyncEngine:
    def __init__(self, rhubarb_path: Path | None = None) -> None:
        self.logger = get_logger()
        self.rhubarb = Path(rhubarb_path or config.RHUBARB or "")
        self.available = bool(self.rhubarb and self.rhubarb.exists())

    def analyze(
        self,
        wav_path: Path,
        out_json: Path,
        *,
        force: bool = False,
        text: str | None = None,
        language: str | None = None,
        storytime: bool = False,
    ) -> dict:
        wav_path = Path(wav_path)
        out_json = Path(out_json)
        if out_json.exists() and not force:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            if data.get("mouthCues") and bool(
                data.get("metadata", {}).get("storytime", False)
            ) == bool(storytime):
                return data

        duration = self._duration(wav_path)
        cues: list[dict] | None = None
        backend = "energy"
        hindi = bool(
            (language or "").lower().startswith("hi")
            or DEVANAGARI_RE.search(text or "")
        )

        if hindi:
            # Rhubarb's phonetic recogniser is trained on English; on Hindi it
            # produces cues that do not follow the waveform.  The energy
            # visemes are language-agnostic and stay locked to the audio.
            cues = self._energy_visemes(wav_path, storytime=storytime)
        elif self.available:
            cues = self._run_rhubarb(wav_path, out_json, text=text)
            if cues and not self._cues_follow_audio(cues, wav_path):
                self.logger.warning(
                    "Rhubarb cues did not follow %s; using energy visemes",
                    wav_path.name,
                )
                cues = None
            if cues and storytime:
                # The cutout look needs three shapes on a slow cycle; phonetic
                # cues from Rhubarb are too fine-grained to read that way.
                cues = self._energy_visemes(wav_path, storytime=True)
            if cues:
                backend = "rhubarb"
        if not cues:
            cues = self._energy_visemes(wav_path, storytime=storytime)

        cues = _ensure_coverage(cues, duration)
        data = {
            "metadata": {
                "soundFile": str(wav_path),
                "duration": round(duration, 3),
                "backend": backend,
                "storytime": bool(storytime),
                "rhubarb": str(self.rhubarb) if backend == "rhubarb" else None,
            },
            "mouthCues": cues,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    # ------------------------------------------------------------------
    # Rhubarb
    # ------------------------------------------------------------------
    def _run_rhubarb(
        self, wav_path: Path, out_json: Path, *, text: str | None = None
    ) -> list[dict] | None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.rhubarb),
            "-r",
            "phonetic",
            "-f",
            "json",
            "-q",
            "-o",
            str(out_json),
        ]
        if text:
            dialog_file = out_json.with_suffix(".dialog.txt")
            dialog_file.write_text(text, encoding="utf-8")
            command.extend(["-d", str(dialog_file)])
        command.append(str(wav_path))
        proc = run_command(command, timeout=180)
        if proc.returncode != 0 or not out_json.exists():
            self.logger.warning(
                "Rhubarb failed (%s): %s", proc.returncode, (proc.stderr or "")[-500:]
            )
            return None
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            raw = data.get("mouthCues") or []
            cues = [
                {
                    "start": float(cue["start"]),
                    "end": float(cue["end"]),
                    "value": _clean_shape(cue["value"]),
                }
                for cue in raw
                if "start" in cue and "end" in cue
            ]
            return cues or None
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Could not parse Rhubarb JSON: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------
    @staticmethod
    def _duration(path: Path) -> float:
        try:
            info = sf.info(str(path))
            return float(info.frames) / float(info.samplerate or 1)
        except Exception:
            return 0.0

    def _rms_envelope(
        self, wav_path: Path, fps: int = 30
    ) -> tuple[np.ndarray, float]:
        """Return a robust 0..1 loudness envelope plus the clip duration."""
        samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        samples = np.asarray(samples).reshape(-1)
        if samples.size == 0:
            return np.zeros(1, dtype=np.float32), 0.0
        hop = max(1, int(round(sr / fps)))
        half = max(1, hop // 2)
        count = max(1, int(math.ceil(len(samples) / hop)))
        rms = np.zeros(count, dtype=np.float32)
        for i in range(count):
            center = i * hop + half
            chunk = samples[max(0, center - half) : center + half]
            if chunk.size:
                rms[i] = float(np.sqrt(np.mean(chunk**2)))
        floor = float(np.percentile(rms, 20))
        scale = float(np.percentile(rms, 95)) - floor
        if scale <= 1e-6:
            scale = float(rms.max()) or 1.0
            floor = 0.0
        return np.clip((rms - floor) / scale, 0.0, 1.6), len(samples) / float(sr)

    def _cues_follow_audio(self, cues: list[dict], wav_path: Path) -> bool:
        """Reject mouth cues that are not correlated with the actual speech."""
        if not cues:
            return False
        rms, _ = self._rms_envelope(wav_path)
        count = len(rms)
        mouth = np.zeros(count, dtype=np.float32)
        for cue in cues:
            start = max(0, int(float(cue["start"]) * 30))
            end = min(count, int(float(cue["end"]) * 30))
            if end > start and str(cue["value"]) in OPEN_SHAPES:
                mouth[start:end] = 1.0
        if mouth.sum() < 3 or (1.0 - mouth).sum() < 3:
            return False
        corr = float(np.corrcoef(rms[:count], mouth)[0, 1])
        return corr >= config.LIPSYNC_MIN_CORRELATION

    def _energy_visemes(
        self, wav_path: Path, fps: int = 30, storytime: bool = False
    ) -> list[dict]:
        samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        samples = np.asarray(samples).reshape(-1)
        if samples.size == 0:
            return []
        if sr != 16000:
            try:
                from scipy.signal import resample_poly

                g = math.gcd(int(sr), 16000)
                samples = resample_poly(samples, 16000 // g, int(sr) // g)
                sr = 16000
            except Exception:
                pass

        # 25 ms analysis window centred on each video frame: a forward window
        # would delay every viseme by ~1 frame and read as "out of sync".
        hop = max(1, int(round(sr / fps)))
        frame = max(64, hop)
        half = frame // 2
        count = max(1, int(math.ceil(len(samples) / hop)))
        rms_values = []
        centroids = []
        freqs = np.fft.rfftfreq(frame, 1.0 / sr)
        window = np.hanning(frame)
        for i in range(count):
            center = i * hop
            start = center - half
            chunk = samples[max(0, start) : max(0, start) + frame]
            if len(chunk) < frame:
                chunk = np.pad(chunk, (0, frame - len(chunk)))
            rms_values.append(float(np.sqrt(np.mean(chunk**2))))
            spectrum = np.abs(np.fft.rfft(chunk * window))
            total = float(spectrum.sum())
            centroids.append(
                float((spectrum * freqs).sum() / total) if total > 1e-9 else 0.0
            )

        rms = np.asarray(rms_values, dtype=np.float32)
        floor = float(np.percentile(rms, 20))
        scale = float(np.percentile(rms, 95)) - floor
        if scale <= 1e-6:
            scale = float(rms.max()) or 1.0
            floor = 0.0
        level = np.clip((rms - floor) / scale, 0.0, 1.6)

        # Fast attack / slower release mirrors how a jaw actually moves, but
        # a real pause must close the mouth immediately.
        envelope = np.zeros_like(level)
        previous = 0.0
        for index, value in enumerate(level):
            if value < 0.06:
                envelope[index] = 0.0
                previous = 0.0
                continue
            coeff = 0.70 if value > previous else 0.35
            previous += (value - previous) * coeff
            envelope[index] = previous

        shapes: list[str] = []
        for value, centroid in zip(envelope, centroids):
            if value < 0.06:
                shape = "X"
            elif centroid > 2800 and value > 0.24:
                shape = "F"
            elif centroid > 2350 and value > 0.18:
                shape = "G"
            elif value > 0.62:
                shape = "H"
            elif value > 0.46:
                shape = "D"
            elif value > 0.30:
                shape = "C"
            elif value > 0.16:
                shape = "E"
            else:
                shape = "B"
            shapes.append(shape)

        if storytime:
            # Flat cutout mouths read best as three shapes changing 2-4 times a
            # second, not a new shape every frame.  Quantise to closed / mid /
            # wide and hold each pose long enough to be seen.
            cutout = {
                "X": "X",
                "B": "C",
                "C": "C",
                "E": "C",
                "G": "C",
                "D": "H",
                "F": "H",
                "H": "H",
            }
            shapes = [cutout.get(shape, "X") for shape in shapes]
            step = max(2, int(round(fps / 3.2)))
            windows = [shapes[i : i + step] for i in range(0, len(shapes), step)]
            levels = [envelope[i : i + step].mean() for i in range(0, len(shapes), step)]
            voiced_levels = [lv for lv, w in zip(levels, windows) if any(s != "X" for s in w)]
            mid = 0.5 * (sum(voiced_levels) / len(voiced_levels)) if voiced_levels else 0.3
            sampled: list[str] = []
            previous = "X"
            for window, level in zip(windows, levels):
                if level < 0.06:
                    winner = "X"
                else:
                    winner = "H" if level > mid else "C"
                # The cutout look changes mouth 2-4 times a second even on a
                # held vowel, so alternate mid/wide instead of freezing.
                if winner == previous and winner != "X":
                    winner = "C" if winner == "H" else "H"
                sampled.extend([winner] * len(window))
                previous = winner
            shapes = sampled

        cues: list[dict] = []
        duration = len(samples) / float(sr)
        # A ~20 ms lead cancels the remaining analysis delay so the mouth
        # leads the waveform instead of trailing it.
        lead = 0.02
        for index, shape in enumerate(shapes):
            start = max(0.0, index / fps - lead)
            end = min(duration, (index + 1) / fps - lead)
            if end <= start:
                continue
            if cues and cues[-1]["value"] == shape:
                cues[-1]["end"] = round(end, 3)
            else:
                cues.append({"start": round(start, 3), "end": round(end, 3), "value": shape})

        # Merge very short cues into their neighbour so the mouth holds a
        # shape for at least two frames.
        merged: list[dict] = []
        for cue in cues:
            if cue["end"] - cue["start"] < 0.055 and merged:
                merged[-1]["end"] = cue["end"]
            else:
                merged.append(cue)
        return merged


def mouth_at(cues: list[dict], t: float, default: str = "X") -> str:
    """Return the mouth shape active at scene-local time t."""
    if not cues:
        return default
    # Cues are short; a linear scan is fine for a few hundred entries.
    for cue in cues:
        if cue["start"] <= t < cue["end"]:
            return cue["value"]
    if t >= cues[-1]["end"]:
        return default
    return cues[0]["value"] if t < cues[0]["start"] else default
