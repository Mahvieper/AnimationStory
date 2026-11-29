"""Multi-character local TTS.

Two local backends are supported:

* **XTTS v2** (preferred) — a resident worker inside the XTTS-WebUI venv gives
  every character a natural, distinct Hindi/English voice from the 58 built-in
  speaker latents.
* **Kokoro 82M ONNX** — the offline fallback with pitch/speed variants.

Audio is trimmed, peak-normalised and written as 16-bit mono WAV at 24 kHz,
ready for Rhubarb.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .utils import get_logger, run_command

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Emotion -> (exaggeration, cfg_weight) for Chatterbox's delivery controls.
CHATTERBOX_STYLE = {
    "neutral": (0.50, 0.50),
    "happy": (0.65, 0.40),
    "excited": (0.75, 0.35),
    "sad": (0.40, 0.55),
    "angry": (0.70, 0.35),
    "wise": (0.40, 0.55),
    "worried": (0.45, 0.50),
    "surprised": (0.70, 0.40),
    "calm": (0.40, 0.55),
    "playful": (0.65, 0.40),
}


@dataclass
class AudioLine:
    path: Path
    duration: float
    sample_rate: int
    voice: str
    language: str
    text: str
    emotion: str
    speed: float
    pitch: float


class VoiceEngine:
    def __init__(
        self,
        model_path: Path | None = None,
        voices_path: Path | None = None,
        *,
        allow_sapi_fallback: bool = True,
    ) -> None:
        self.logger = get_logger()
        self.model_path = Path(model_path or config.KOKORO_MODEL or "")
        self.voices_path = Path(voices_path or config.KOKORO_VOICES or "")
        self.allow_sapi_fallback = allow_sapi_fallback
        self._kokoro = None
        self._load_error: str | None = None
        self._rubberband = self._detect_rubberband()
        self._xtts = None
        self._xtts_error: str | None = None
        self._chatterbox = None
        self._chatterbox_error: str | None = None
        self.last_backend = "auto"

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _load(self):
        if self._kokoro is not None:
            return self._kokoro
        if self._load_error:
            return None
        if not self.model_path.exists():
            self._load_error = f"Kokoro model not found: {self.model_path}"
            self.logger.error(self._load_error)
            return None
        if not self.voices_path.exists():
            self._load_error = f"Kokoro voices not found: {self.voices_path}"
            self.logger.error(self._load_error)
            return None
        try:
            from kokoro_onnx import Kokoro

            self.logger.info("Loading Kokoro ONNX: %s", self.model_path)
            self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            self.logger.info("Kokoro ready (voices: %s)", self.voices_path.name)
        except Exception as exc:  # noqa: BLE001
            self._load_error = f"Kokoro failed to load: {exc}"
            self.logger.exception(self._load_error)
            return None
        return self._kokoro

    def _detect_rubberband(self) -> bool:
        proc = run_command(
            [config.FFMPEG, "-hide_banner", "-filters"], timeout=60
        )
        return "rubberband" in (proc.stdout or "")

    # ------------------------------------------------------------------
    # XTTS backend (resident worker in the XTTS-WebUI venv)
    # ------------------------------------------------------------------
    def _get_xtts(self):
        if not config.XTTS_ENABLED or config.TTS_MODE == "kokoro":
            return None
        if self._xtts is not None:
            return self._xtts
        if self._xtts_error:
            return None
        try:
            from .xtts_engine import XttsClient

            client = XttsClient()
            if not client.available:
                self._xtts_error = "XTTS paths are not available"
                return None
            client.start()
            self._xtts = client
            return client
        except Exception as exc:  # noqa: BLE001
            self._xtts_error = str(exc)
            self.logger.warning(
                "XTTS unavailable, using Kokoro for natural fallback: %s", exc
            )
            return None

    def close(self) -> None:
        """Release the TTS workers and their VRAM at the end of a run."""
        client, self._xtts = self._xtts, None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        chatterbox, self._chatterbox = self._chatterbox, None
        if chatterbox is not None:
            try:
                chatterbox.close()
            except Exception:  # noqa: BLE001
                pass

    def _get_chatterbox(self):
        if not config.CHATTERBOX_ENABLED or config.TTS_MODE in {"kokoro", "xtts"}:
            return None
        if self._chatterbox is not None:
            return self._chatterbox
        if self._chatterbox_error:
            return None
        try:
            from .chatterbox_engine import ChatterboxClient

            client = ChatterboxClient()
            if not client.available:
                self._chatterbox_error = "Chatterbox is not installed"
                return None
            client.start()
            self._chatterbox = client
            return client
        except Exception as exc:  # noqa: BLE001
            self._chatterbox_error = str(exc)
            self.logger.warning("Chatterbox unavailable: %s", exc)
            return None

    def _engine_for(self, profile: dict) -> str:
        requested = str(profile.get("voice_engine") or "auto").strip().lower()
        mode = config.TTS_MODE
        # Explicit per-character engine (used when one role needs a voice the
        # preferred backend cannot clone, e.g. a mature female MIL).
        override = str(profile.get("engine_override") or "").strip().lower()
        if override == "xtts" and self._get_xtts() is not None:
            return "xtts"
        if override == "chatterbox" and self._get_chatterbox() is not None:
            return "chatterbox"
        if override == "kokoro":
            return "kokoro"
        if requested == "kokoro" or mode == "kokoro":
            return "kokoro"
        if mode == "xtts":
            return "xtts" if self._get_xtts() is not None else "kokoro"
        if mode == "chatterbox":
            return "chatterbox" if self._get_chatterbox() is not None else "kokoro"
        # auto: Chatterbox Multilingual is markedly clearer on Hindi than
        # XTTS v2, so it wins whenever it is installed and healthy.  Both
        # engines clone from the same reference WAV, so the cast is unchanged.
        if self._get_chatterbox() is not None:
            return "chatterbox"
        if self._get_xtts() is not None:
            return "xtts"
        return "kokoro"

    # ------------------------------------------------------------------
    # DSP helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _trim_silence(
        samples: np.ndarray, sr: int, threshold_db: float = -35.0, pad: float = 0.04
    ) -> np.ndarray:
        """Trim leading/trailing non-speech and fade the edges.

        A plain peak-relative threshold leaves the low-level breath/click that
        zero-shot models sometimes append.  Measuring short-frame RMS against
        the loud part of the line finds the real last phoneme, so the tail is
        cut cleanly instead of carrying that noise into the scene mix.
        """
        if samples.size == 0:
            return samples
        peak = float(np.max(np.abs(samples))) or 1.0
        frame = max(1, int(0.020 * sr))
        hop = max(1, frame // 2)
        if len(samples) <= frame:
            return samples
        count = 1 + (len(samples) - frame) // hop
        rms = np.empty(count, dtype=np.float32)
        for i in range(count):
            chunk = samples[i * hop : i * hop + frame]
            rms[i] = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0

        loud = float(np.percentile(rms, 90)) or peak
        threshold = max(loud * (10 ** (threshold_db / 20.0)), peak * 1e-4, 1e-6)

        # If the final 80 ms is clearly quieter than the body of the line, it is
        # room tone / model tail noise.  Lift the threshold above it so the trim
        # lands on the last real phoneme rather than the artefact after it.
        tail_count = max(3, int(0.080 * sr / hop))
        floor = float(np.median(rms[-tail_count:]))
        if floor < loud * 0.15:
            threshold = max(threshold, floor * 1.8)

        active = np.flatnonzero(rms > threshold)
        if active.size == 0:
            return samples

        # A short isolated burst at the very end is a click or plosive artefact,
        # not a phoneme: drop it when it is separated from speech by a gap.
        if active.size >= 2:
            end_index = int(active.size - 1)
            burst_start = end_index
            while burst_start > 0 and active[burst_start] - active[burst_start - 1] <= 2:
                burst_start -= 1
            gap_frames = (
                int(active[burst_start] - active[burst_start - 1])
                if burst_start > 0
                else 0
            )
            burst_frames = end_index - burst_start + 1
            if gap_frames * hop > 0.060 * sr and burst_frames * hop < 0.050 * sr:
                active = active[:burst_start]
                if active.size == 0:
                    return samples

        start = max(0, int(active[0] * hop - pad * sr))
        end = min(len(samples), int(active[-1] * hop + frame + pad * sr))

        # A loud hiss or breath can sit at speech level, where an RMS threshold
        # cannot see it.  Spectral flatness separates noise from voiced speech,
        # so cut a long noise-like run that is glued to the end of the line.
        window = np.hanning(frame).astype(np.float32)
        look = min(count, max(1, int(2.5 * sr / hop)))
        flat = np.empty(look, dtype=np.float32)
        for j in range(look):
            idx = count - look + j
            chunk = samples[idx * hop : idx * hop + frame]
            if chunk.size < frame:
                chunk = np.pad(chunk, (0, frame - chunk.size))
            spec = np.abs(np.fft.rfft(chunk * window)) + 1e-10
            flat[j] = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
        # Single noise frames can dip below the speech threshold, so smooth
        # before deciding where the last voiced frame really is.
        smooth = np.array(
            [np.median(flat[max(0, j - 2) : j + 3]) for j in range(look)],
            dtype=np.float32,
        )
        voiced = np.flatnonzero((smooth < 0.30) & (rms[count - look :] > threshold))
        if voiced.size:
            last_voiced = count - look + int(voiced[-1])
            rel = last_voiced - (count - look)
            tail_flat = smooth[rel + 1 :]
            tail_rms = rms[last_voiced + 1 :]
            run_frames = count - 1 - last_voiced
            if (
                run_frames * hop > 0.35 * sr
                and tail_flat.size
                and float(np.mean(tail_flat)) > 0.30
                and float(np.mean(tail_rms)) > 1e-3
            ):
                limit = int(last_voiced * hop + frame + 0.02 * sr)
                if limit - start > int(0.10 * sr):
                    end = min(end, limit)

        out = np.array(samples[start:end], dtype=np.float32, copy=True)

        fade_in = min(int(0.010 * sr), len(out) // 4)
        fade_out = min(int(0.028 * sr), len(out) // 4)
        if fade_in > 0:
            out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        return out

    @staticmethod
    def _normalize(samples: np.ndarray, target_db: float = -3.0) -> np.ndarray:
        peak = float(np.max(np.abs(samples))) or 1.0
        target = 10 ** (target_db / 20.0)
        return np.clip(samples * (target / peak), -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _normalize_rms(
        samples: np.ndarray,
        target_db: float = -18.0,
        peak_db: float = -1.5,
    ) -> np.ndarray:
        """Give every line the same perceived level without clipping.

        Peak normalisation alone makes short/loud lines much hotter than calm
        ones; matching RMS keeps dialogue intelligible under the music bed.
        """
        rms = float(np.sqrt(np.mean(samples**2))) or 1e-9
        gain = 10 ** ((target_db - 20.0 * math.log10(rms)) / 20.0)
        samples = samples * gain
        ceiling = 10 ** (peak_db / 20.0)
        # Soft-knee limiting: hard-capping the gain made dynamic lines (Viraj)
        # sit 3 dB under the rest of the cast.  Apply the full level gain and
        # round off only the peaks.
        knee = 0.75 * ceiling
        magnitude = np.abs(samples)
        over = magnitude > knee
        if over.any():
            span = max(1e-6, ceiling - knee)
            samples = np.where(
                over,
                np.sign(samples) * (knee + span * np.tanh((magnitude - knee) / span)),
                samples,
            )
        return np.clip(samples, -ceiling, ceiling).astype(np.float32)

    def _polish(self, path: Path, sr: int) -> None:
        """Clean and lift the cloned voice so it stays clear over the mix.

        XTTS is bandwidth-limited and can sound dull; a high-pass, a small
        de-mud dip, a presence lift and gentle compression make the dialogue
        read much closer to a studio voice without changing the timbre.
        """
        if not config.VOICE_POLISH:
            return
        tmp = path.with_name(path.stem + "_polish.wav")
        filt = (
            f"highpass=f={config.VOICE_HIGHPASS_HZ},"
            "equalizer=f=280:t=q:w=1.0:g=-2.0,"
            "equalizer=f=3200:t=q:w=1.1:g=2.5,"
            "equalizer=f=9000:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=0.10:ratio=2.5:attack=8:release=140:makeup=1.0,"
            "alimiter=limit=0.95"
        )
        proc = run_command(
            [
                config.FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-af",
                filt,
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp),
            ],
            timeout=120,
        )
        if proc.returncode == 0 and tmp.exists():
            tmp.replace(path)
        else:
            self.logger.warning(
                "Voice polish failed; keeping raw TTS. %s", (proc.stderr or "")[-300:]
            )
            tmp.unlink(missing_ok=True)

    def _pitch_shift(self, path: Path, pitch: float, sr: int) -> None:
        if abs(pitch - 1.0) < 0.005:
            return
        tmp = path.with_name(path.stem + "_pitch.wav")
        if self._rubberband:
            # Preserve formants: without this an older voice sounds muffled
            # and "underwater" instead of simply deeper.
            filt = (
                f"rubberband=pitch={pitch:.5f}:formant=preserved:"
                "pitchq=quality:channels=together"
            )
        else:
            # Fallback: change sample rate then restore duration.
            filt = (
                f"asetrate={int(sr * pitch)},aresample={sr},"
                f"atempo={1.0 / max(0.5, min(2.0, pitch)):.5f}"
            )
        proc = run_command(
            [
                config.FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-af",
                filt,
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp),
            ],
            timeout=120,
        )
        if proc.returncode == 0 and tmp.exists():
            tmp.replace(path)
        else:
            self.logger.warning("Pitch shift failed; keeping original. %s", proc.stderr[-300:])
            tmp.unlink(missing_ok=True)

    def _time_stretch(self, path: Path, tempo: float, sr: int) -> None:
        """Adjust pacing without changing pitch (Chatterbox has no speed knob)."""
        if abs(tempo - 1.0) < 0.02:
            return
        tmp = path.with_name(path.stem + "_tempo.wav")
        filt = f"atempo={max(0.5, min(2.0, tempo)):.5f}"
        proc = run_command(
            [
                config.FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-af",
                filt,
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp),
            ],
            timeout=120,
        )
        if proc.returncode == 0 and tmp.exists():
            tmp.replace(path)
        else:
            self.logger.warning("Time stretch failed; keeping original. %s", proc.stderr[-300:])
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def _voice_for(self, profile: dict, text: str, language: str) -> tuple[str, str]:
        has_devanagari = bool(DEVANAGARI_RE.search(text))
        if language == "hi" or has_devanagari:
            return profile.get("voice_hi", "hm_omega"), "hi"
        return profile.get("voice_en", "am_onyx"), "en-us"

    def synthesize(
        self,
        text: str,
        profile: dict,
        out_path: Path,
        *,
        language: str = "en",
        emotion: str = "neutral",
        speed_override: float | None = None,
    ) -> AudioLine:
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("Cannot synthesize empty text")

        voice, lang = self._voice_for(profile, text, language)
        emo_speed, emo_pitch = config.EMOTION_STYLE.get(emotion, (1.0, 1.0))
        speed = float(profile.get("speed", 1.0)) * emo_speed
        if speed_override is not None:
            speed *= float(speed_override)
        speed = max(0.6, min(1.5, speed))
        pitch = float(profile.get("pitch", 1.0)) * emo_pitch
        # Extreme shifts smear consonants; the reference voice already carries
        # most of the age/gender character.
        pitch = max(0.90, min(1.10, pitch))

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        backend = self._engine_for(profile)
        if backend == "chatterbox":
            client = self._chatterbox
            speaker_wav = str(profile.get("xtts_speaker_wav") or "").strip()
            exaggeration, cfg_weight = CHATTERBOX_STYLE.get(
                emotion, CHATTERBOX_STYLE["neutral"]
            )
            clang = "hi" if lang.startswith("hi") or DEVANAGARI_RE.search(text) else "en"
            try:
                if not speaker_wav or not Path(speaker_wav).is_file():
                    raise RuntimeError(f"reference voice missing: {speaker_wav}")
                client.synthesize(
                    text,
                    out_path,
                    speaker_wav=speaker_wav,
                    language=clang,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                )
                voice = Path(speaker_wav).stem
                # Chatterbox's prosody is already natural; a small global lift
                # keeps Hindi from dragging, then the profile's speed nudges it.
                tempo = max(
                    0.85,
                    min(1.25, speed * float(getattr(config, "CHATTERBOX_TEMPO", 1.0))),
                )
                self._time_stretch(out_path, tempo, client.sample_rate)
                # The clone already carries the character's age; a large
                # rubberband shift would only smear consonants.
                pitch = 1.0 + (pitch - 1.0) * 0.4
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "Chatterbox line failed (%s); retrying with XTTS", exc
                )
                self._chatterbox_error = str(exc)
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
                self._chatterbox = None
                backend = "xtts" if self._get_xtts() is not None else "kokoro"

        if backend == "xtts":
            xtts = self._xtts
            speaker = str(profile.get("xtts_speaker") or "").strip()
            speaker_wav = str(profile.get("xtts_speaker_wav") or "").strip()
            xlang = "hi" if lang.startswith("hi") or DEVANAGARI_RE.search(text) else "en"
            try:
                if not speaker and not speaker_wav:
                    raise RuntimeError("no xtts speaker assigned")
                if speaker_wav and not Path(speaker_wav).is_file():
                    raise RuntimeError(f"reference voice missing: {speaker_wav}")
                xtts.synthesize(
                    text,
                    out_path,
                    speaker=speaker or Path(speaker_wav).stem,
                    speaker_wav=speaker_wav or None,
                    language=xlang,
                    speed=speed,
                )
                voice = speaker or Path(speaker_wav).stem
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "XTTS line failed (%s); falling back to Kokoro", exc
                )
                backend = "kokoro"
                self._xtts_error = str(exc)
                self.close()

        if backend == "kokoro":
            kokoro = self._load()
            if kokoro is not None:
                try:
                    samples, sr = kokoro.create(
                        text, voice=voice, speed=speed, lang=lang
                    )
                    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
                    samples = self._trim_silence(samples, sr)
                    samples = self._normalize(samples, -3.0)
                    sf.write(out_path, samples, sr, subtype="PCM_16")
                except Exception as exc:  # noqa: BLE001
                    self.logger.exception(
                        "Kokoro synthesis failed for %r: %s", text[:60], exc
                    )
                    if not self._sapi_fallback(text, profile, out_path):
                        raise
            else:
                if not self._sapi_fallback(text, profile, out_path):
                    raise RuntimeError(
                        self._load_error or "No local TTS backend available"
                    )

        self.last_backend = backend

        # Pitch shifting is applied after the backend so age styling carries
        # across XTTS/Kokoro/SAPI.
        self._pitch_shift(out_path, pitch, config.KOKORO_SAMPLE_RATE)

        # Clean up, then match every line to the same dialogue level.
        samples, sr = sf.read(out_path, dtype="float32", always_2d=False)
        samples = np.asarray(samples).reshape(-1)
        samples = self._trim_silence(samples, sr)
        sf.write(out_path, samples, sr, subtype="PCM_16")
        self._polish(out_path, sr)

        samples, sr = sf.read(out_path, dtype="float32", always_2d=False)
        samples = np.asarray(samples).reshape(-1)
        samples = self._trim_silence(samples, sr)
        samples = self._normalize_rms(
            samples,
            config.VOICE_TARGET_RMS_DB,
            config.VOICE_PEAK_DB,
        )
        sf.write(out_path, samples, sr, subtype="PCM_16")

        duration = len(samples) / float(sr)
        self.logger.debug(
            "TTS %-16s voice=%-10s lang=%-5s %.2fs  %s",
            profile.get("display_name", "?"),
            voice,
            lang,
            duration,
            out_path.name,
        )
        return AudioLine(
            path=out_path,
            duration=duration,
            sample_rate=sr,
            voice=voice,
            language=lang,
            text=text,
            emotion=emotion,
            speed=speed,
            pitch=pitch,
        )

    # ------------------------------------------------------------------
    # Last-resort local fallback (Windows SAPI, English only)
    # ------------------------------------------------------------------
    def _sapi_fallback(self, text: str, profile: dict, out_path: Path) -> bool:
        if not self.allow_sapi_fallback or DEVANAGARI_RE.search(text):
            return False
        try:
            import subprocess

            voice_name = "Microsoft David Desktop"
            if profile.get("voice_en", "").startswith("af_"):
                voice_name = "Microsoft Zira Desktop"
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"try {{ $s.SelectVoice('{voice_name}') }} catch {{}}; "
                "$s.Rate = 0; "
                f"$s.SetOutputToWaveFile('{str(out_path).replace(chr(39), chr(39)*2)}'); "
                f"$s.Speak('{text.replace(chr(39), chr(39)*2)}'); "
                "$s.Dispose();"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000:
                self.logger.warning("Used Windows SAPI fallback for TTS")
                return True
            self.logger.error("SAPI fallback failed: %s", proc.stderr[-500:])
        except Exception as exc:  # noqa: BLE001
            self.logger.error("SAPI fallback exception: %s", exc)
        return False


def synthesize_lines(
    engine: VoiceEngine,
    lines: list[dict],
    out_dir: Path,
    *,
    language: str,
) -> list[AudioLine]:
    """Synthesize a list of {text, profile, emotion, name} entries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[AudioLine] = []
    for index, line in enumerate(lines, start=1):
        path = out_dir / f"line_{index:03d}.wav"
        results.append(
            engine.synthesize(
                line["text"],
                line["profile"],
                path,
                language=language,
                emotion=line.get("emotion", "neutral"),
            )
        )
    return results
