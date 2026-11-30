"""Voice check: find and remove artefacts left by the local TTS engines.

Every dialogue and narration line is synthesised on this machine, but the
engines are not studio clean.  Chatterbox can leave a low hiss under a cloned
line, XTTS occasionally carries a faint mains tone, and a hot pitch/shift chain
can push a sample into clipping.  Those defects are not scripted noise: they
are artefacts of the voiceover itself, so they should never reach the mix.

``check_and_clean`` measures a finished WAV and only rebuilds it when one of a
small set of *measurable* defects is present:

* **broadband noise** - the noise floor (ffmpeg ``astats``) is above
  ``config.VOICE_NOISE_FLOOR_DB``.  A clean local line has a digital floor, so
  an audible hiss stands out.
* **mains hum** - a phase-coherent sine at exactly 50/60 Hz.  Speech is not a
  steady tone, so a least-squares projection over the whole clip separates hum
  from a deep voice.
* **DC offset** - the waveform does not sit on zero, which eats headroom.
* **clipping** - samples pinned near full scale.  This one is *reported* (the
  original waveform cannot be reconstructed), and the line is rebuilt louder
  cleanly on the next synthesis.  ffmpeg's ``adeclip`` was measured on purpose-
  clipped lines and left the flat tops intact, so it is not used.

Breaths, plosives and fricatives are deliberately *not* touched: they are part
of the performance, and past a certain point "denoising" speech only hollows
it out.  A clean line is left byte-for-byte untouched (no re-encode), repairs
keep the exact sample count and restore the original dialogue level, and a
repair that does not measurably improve the file is rolled back.

Run it over a finished workdir with::

    python -m src.audio_qc output/dashboard_story_work/audio/*.wav
"""
from __future__ import annotations

import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .utils import get_logger, run_command

# 50 Hz covers most of Europe/Asia; 60 Hz North America.  Both are checked and
# the louder one wins.
_HUM_CANDIDATES = (50.0, 60.0)
_FFMPEG_TIMEOUT = 120


@dataclass
class Metrics:
    """The handful of numbers the check needs, in human units."""

    duration: float
    sample_rate: int
    rms_db: float
    noise_db: float
    snr_db: float
    hum_hz: float
    hum_db: float
    dc: float
    clip_pct: float

    def as_dict(self) -> dict:
        return {
            key: round(value, 2) if isinstance(value, float) else value
            for key, value in asdict(self).items()
        }


def _read(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    return np.asarray(mono, dtype=np.float64), int(sr)


def _astats(path: Path) -> dict:
    """Parse the overall block of ffmpeg's ``astats`` (noise floor, RMS, DC)."""
    proc = run_command(
        [
            config.FFMPEG,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "astats=metadata=1:reset=0",
            "-f",
            "null",
            "-",
        ],
        timeout=_FFMPEG_TIMEOUT,
    )
    values: dict[str, str] = {}
    for line in (proc.stderr or "").splitlines():
        match = re.search(
            r"(DC offset|Peak level dB|RMS level dB|Noise floor dB):\s*(\S+)", line
        )
        if match and match.group(1) not in values:
            values[match.group(1)] = match.group(2)
    return values


def _number(raw: str | None, fallback: float) -> float:
    if raw is None:
        return fallback
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return fallback  # ffmpeg prints "-inf" for a digital silence floor
    if not np.isfinite(value):
        return fallback
    return value


def _hum(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Strongest steady mains tone, as ``(frequency, dB relative to RMS)``.

    A hum is a pure sine for the whole clip; projecting the signal onto sin and
    cos at the *exact* frequency measures only that component, so ordinary
    speech at 50-60 Hz does not register.
    """
    if len(x) < sr // 2:
        return 0.0, -120.0
    rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    t = np.arange(len(x), dtype=np.float64) / sr
    best_hz, best_db = 0.0, -120.0
    for freq in _HUM_CANDIDATES:
        omega = 2.0 * np.pi * freq * t
        cosine = float(np.dot(x, np.cos(omega)))
        sine = float(np.dot(x, np.sin(omega)))
        amplitude = 2.0 * float(np.hypot(cosine, sine)) / len(x)
        level = 20.0 * np.log10(amplitude / rms + 1e-12)
        if level > best_db:
            best_hz, best_db = freq, level
    return best_hz, best_db


def measure(path: Path) -> Metrics:
    x, sr = _read(path)
    stats = _astats(path)
    rms_db = _number(stats.get("RMS level dB"), -60.0)
    noise_db = _number(stats.get("Noise floor dB"), -120.0)
    dc = _number(stats.get("DC offset"), 0.0)
    hum_hz, hum_db = _hum(x, sr)
    clip_ratio = float(np.mean(np.abs(x) >= 0.985)) if len(x) else 0.0
    return Metrics(
        duration=len(x) / float(sr) if sr else 0.0,
        sample_rate=sr,
        rms_db=rms_db,
        noise_db=noise_db,
        snr_db=rms_db - noise_db,
        hum_hz=hum_hz,
        hum_db=hum_db,
        dc=abs(dc),
        clip_pct=clip_ratio * 100.0,
    )


def _issues(metrics: Metrics) -> list[str]:
    """Only defects this module can actually repair, in the order to fix them."""
    found: list[str] = []
    if metrics.rms_db < -50:
        found.append("silent")
    if metrics.clip_pct / 100.0 > config.VOICE_CLIP_RATIO:
        found.append("clip")
    if metrics.dc > config.VOICE_DC_OFFSET:
        found.append("dc")
    if metrics.hum_db > config.VOICE_HUM_DB:
        found.append("hum")
    # A DC offset inflates the measured noise floor, so judge broadband noise
    # after the DC blocker has run (the caller re-measures).
    if "dc" not in found and metrics.noise_db > config.VOICE_NOISE_FLOOR_DB:
        found.append("noise")
    return found


def _chain(metrics: Metrics, issues: list[str]) -> tuple[list[str], list[str]]:
    filters: list[str] = []
    actions: list[str] = []
    # "clip" is report-only: reconstructing a clipped waveform is guesswork, and
    # ffmpeg's adeclip left the flat tops in place when measured against
    # deliberately clipped lines.
    if "dc" in issues:
        filters.append("highpass=f=35")
        actions.append("dc block")
    if "hum" in issues:
        hz = metrics.hum_hz or 50.0
        filters.append(f"bandreject=f={hz:.1f}:width_type=h:w=3")
        filters.append(f"bandreject=f={hz * 2:.1f}:width_type=h:w=4")
        actions.append(f"notch {hz:.0f} Hz")
    if "noise" in issues:
        floor = max(-80.0, min(-20.0, metrics.noise_db))
        # Ask for the reduction needed to reach ~30 dB SNR, within safe limits.
        reduction = max(6.0, min(18.0, 30.0 - metrics.snr_db))
        filters.append(f"afftdn=nr={reduction:.1f}:nf={floor:.1f}:tn=1")
        actions.append(f"denoise {floor:.0f} dB floor")
    return filters, actions


def _apply(path: Path, filters: list[str], sr: int) -> bool:
    tmp = path.with_name(path.stem + "_qc.wav")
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
            ",".join(filters),
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp),
        ],
        timeout=_FFMPEG_TIMEOUT,
    )
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 100:
        tmp.unlink(missing_ok=True)
        return False
    try:
        cleaned, clean_sr = _read(tmp)
        original, original_sr = _read(path)
        if clean_sr != original_sr or len(cleaned) != len(original):
            tmp.unlink(missing_ok=True)
            return False
        # Noise reduction can shave a few tenths of a dB; put the line back at
        # the level the mixer was tuned for so dialogue stays consistent.
        target = float(np.sqrt(np.mean(original * original))) + 1e-12
        level = float(np.sqrt(np.mean(cleaned * cleaned))) + 1e-12
        gain = max(0.5, min(2.0, target / level))
        if abs(gain - 1.0) > 0.005:
            cleaned = np.clip(cleaned * gain, -0.999, 0.999)
        sf.write(tmp, cleaned.astype(np.float32), clean_sr, subtype="PCM_16")
    except Exception:  # noqa: BLE001 - a bad temp file must never replace good audio
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(path)
    return True


def _improved(before: Metrics, after: Metrics) -> bool:
    better = False
    if after.noise_db < before.noise_db - 1.5:
        better = True
    if after.hum_db < before.hum_db - 4.0:
        better = True
    if after.dc < before.dc * 0.5 and after.dc < config.VOICE_DC_OFFSET:
        better = True
    if after.clip_pct < before.clip_pct * 0.5:
        better = True
    # Do not trade noise for a damaged voice.
    if abs(after.rms_db - before.rms_db) > 2.0:
        return False
    return better


def check_and_clean(path: Path, *, logger=None) -> dict:
    """Measure one voiceover WAV and repair it in place when needed.

    Returns a report dict; ``status`` is ``clean``, ``cleaned``, ``detected``
    (a defect such as clipping that cannot be repaired in place) or
    ``restored`` (a repair made things worse, original kept).
    """
    log = logger or get_logger()
    path = Path(path)
    report: dict = {
        "file": path.name,
        "status": "skipped",
        "issues": [],
        "actions": [],
        "before": {},
        "after": {},
        "seconds": 0.0,
    }
    if not config.VOICE_NOISE_CHECK or not path.is_file():
        return report

    started = time.time()
    original = path.with_name(path.stem + "_qc_original.wav")
    try:
        before = measure(path)
        issues = _issues(before)
        report["before"] = before.as_dict()
        if not issues:
            report["status"] = "clean"
            report["after"] = report["before"]
            return report
        if issues == ["silent"]:
            report["status"] = "skipped"
            report["issues"] = issues
            report["after"] = report["before"]
            return report

        shutil.copy2(path, original)
        metrics = before
        actions: list[str] = []
        fixed = list(issues)
        for _attempt in range(2):
            filters, step_actions = _chain(metrics, fixed)
            if not filters:
                break
            if not _apply(path, filters, metrics.sample_rate):
                break
            after = measure(path)
            if not _improved(metrics, after):
                break
            actions.extend(step_actions)
            metrics = after
            fixed = [issue for issue in _issues(after) if issue != "silent"]
            if not fixed:
                break

        after = measure(path)
        report["after"] = after.as_dict()
        report["actions"] = actions
        report["issues"] = issues
        if actions and _improved(before, after):
            report["status"] = "cleaned"
            log.info(
                "Voice check: cleaned %s (%s)",
                path.name,
                ", ".join(actions),
            )
        else:
            original.replace(path)
            report["status"] = "restored" if actions else "detected"
            report["after"] = report["before"]
            if not actions and "clip" in issues:
                log.warning(
                    "Voice check: %s is clipped; kept as recorded (re-synthesise "
                    "the line at a lower level)",
                    path.name,
                )
            else:
                log.debug("Voice check: no clear defect in %s", path.name)
    except Exception as exc:  # noqa: BLE001 - QC must never break a render
        if original.exists() and not path.exists():
            original.replace(path)
        report["status"] = "skipped"
        log.warning("Voice check skipped for %s: %s", path.name, exc)
    finally:
        original.unlink(missing_ok=True)
        report["seconds"] = round(time.time() - started, 2)
    return report


def summarise(reports: list[dict]) -> dict:
    """Count the run for the report file and the one-line log message."""
    cleaned = [row for row in reports if row.get("status") == "cleaned"]
    issues: dict[str, int] = {}
    for row in cleaned:
        for issue in row.get("issues", []):
            issues[issue] = issues.get(issue, 0) + 1
    return {
        "checked": len(reports),
        "cleaned": len(cleaned),
        "issues": issues,
        "lines": reports,
    }


def _main(argv: list[str]) -> int:
    targets: list[Path] = []
    for item in argv:
        candidate = Path(item)
        if candidate.is_dir():
            targets.extend(sorted(candidate.rglob("*.wav")))
        else:
            targets.append(candidate)
    if not targets:
        print("usage: python -m src.audio_qc <wav|folder> [...]", flush=True)
        return 2
    reports = [check_and_clean(path) for path in targets]
    summary = summarise(reports)
    for row in reports:
        before = row.get("before") or {}
        after = row.get("after") or {}
        print(
            f"{row['status']:9} {row['file']:38} "
            f"floor {before.get('noise_db', '?')}->{after.get('noise_db', '?')} dB  "
            f"hum {before.get('hum_db', '?')}->{after.get('hum_db', '?')} dB  "
            f"{', '.join(row.get('actions') or [])}",
            flush=True,
        )
    print(
        f"\n{summary['checked']} checked, {summary['cleaned']} cleaned "
        f"{summary['issues'] or ''}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
