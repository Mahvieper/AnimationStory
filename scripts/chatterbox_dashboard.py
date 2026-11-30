"""Local Chatterbox TTS playground for the cartoon pipeline.

Run it with the Chatterbox environment (the main ``.venv`` has no torch):

    .venv-chatterbox\\Scripts\\python.exe scripts\\chatterbox_dashboard.py --open
    # or double-click Start-Chatterbox.bat

It opens http://127.0.0.1:7861/ with a small page: type a line, pick a
reference voice, choose the language, and shape the delivery with exaggeration
and cfg weight.

The page talks to the *same* resident worker the film renderer uses
(``src/chatterbox_worker.py``), with the same reference conditioning, so what
you hear here is what a scene will sound like.  Nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import subprocess
import threading
import time
import webbrowser
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.chatterbox_engine import ChatterboxClient, ChatterboxUnavailable  # noqa: E402

OUT_DIR = config.OUTPUT_DIR / "chatterbox_preview"
UPLOAD_DIR = config.VOICES_DIR / "uploads"
MAX_REFERENCE_BYTES = 30 * 1024 * 1024
MAX_REQUEST_BYTES = int(MAX_REFERENCE_BYTES * 4 / 3) + 2 * 1024 * 1024
PREVIEW_LINES = {
    "hi": "नमस्ते! यह मेरी नई आवाज़ है… कैसी लगी?",
    "en": "Hello! This is my new voice… how does it sound?",
    "hinglish": "Hello! यह मेरी नई आवाज़ है… कैसी लगी?",
}

LANGUAGE_LABELS = {
    "hi": "Hindi",
    "en": "English",
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

DEFAULT_TEXT = "रुको! उस कमरे में कोई है… मैंने खुद उसकी आवाज़ सुनी है।"

_CLIENT: ChatterboxClient | None = None
_SPEAK_LOCK = threading.Lock()
_STATE = {"state": "idle", "message": "", "device": "", "sample_rate": 0}
_STATE_LOCK = threading.Lock()


def _voice_rows() -> list[dict]:
    return [
        {"label": row["label"], "path": row["path"], "name": Path(row["path"]).stem}
        for row in _voice_list()
    ]


def _label_from_stem(stem: str) -> str:
    """Tidy a file stem into a display name (``kamini_ref`` -> ``Kamini``)."""
    base = stem[:-4] if stem.lower().endswith("_ref") else stem
    base = base.replace("_", " ").strip()
    return base.title() if base.islower() else base


def _voice_url(path: Path) -> str:
    """A playable URL for a reference clip, or ``""`` when it is not served."""
    resolved = path.resolve()
    folders = (
        (config.VOICES_DIR, "/voices/"),
        (config.CUSTOM_SPEAKERS_DIR, "/speakers/"),
    )
    for folder, prefix in folders:
        if not folder:
            continue
        try:
            relative = resolved.relative_to(Path(folder).resolve())
        except ValueError:
            continue
        return prefix + quote(relative.as_posix())
    return ""


def _speaker_rows(seen: set[str]) -> list[dict]:
    """Reference clips from the XTTS speakers folder (Viraj, Anita, ...).

    These are the same clones the film dashboard casts from, but they live
    outside ``assets/voices`` so a plain folder scan never finds them.
    """
    try:
        from src.voice_bank import load_custom_speakers

        speakers = load_custom_speakers()
    except Exception:  # noqa: BLE001 - a broken manifest must not hide the rest
        return []
    rows: list[dict] = []
    for speaker in speakers:
        path = Path(speaker.wav)
        if not path.is_file():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        url = _voice_url(path)
        if not url:
            continue
        seen.add(key)
        rows.append(
            {
                "label": speaker.name,
                "path": key,
                "file": path.name,
                "seconds": _wav_seconds(path),
                "gender": speaker.gender,
                "age": speaker.age,
                "language": "hi",
                "clone": True,
                "url": url,
            }
        )
    return rows


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 24000
            return round(handle.getnframes() / float(rate), 1)
    except Exception:  # noqa: BLE001 - not PCM, or unreadable
        return round(_probe_seconds(path), 1)


def _voice_list() -> list[dict]:
    """Every reference WAV we can speak with, plus its metadata and duration.

    Covers three sources: clips saved here or by the story dashboard under
    ``assets/voices``, the XTTS ``speakers`` folder (the cast clones), and any
    ``*_ref.wav`` clip dropped into ``assets/voices`` by hand.
    """
    rows: list[dict] = []
    seen: set[str] = set()
    for path in sorted(config.VOICES_DIR.rglob("*.wav")):
        if not path.is_file():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        meta: dict = {}
        sidecar = path.with_suffix(".json")
        if sidecar.is_file():
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    meta = payload
            except (OSError, ValueError):
                meta = {}
        is_reference = path.stem.lower().endswith("_ref")
        clone = bool(meta) or path.parent.resolve() == UPLOAD_DIR.resolve() or is_reference
        label = str(
            meta.get("label") or (_label_from_stem(path.stem) if clone else path.stem)
        )
        row = {
            "label": label,
            "path": key,
            "file": path.name,
            "seconds": _wav_seconds(path),
            "gender": str(meta.get("gender") or ""),
            "age": str(meta.get("age") or ""),
            "language": str(meta.get("language") or ""),
            "clone": clone,
        }
        if clone:
            url = _voice_url(path)
            if url:
                row["url"] = url
        rows.append(row)
    rows.extend(_speaker_rows(seen))
    rows.sort(key=lambda row: (not row["clone"], row["label"].lower()))
    return rows


def _default_voice(rows: list[dict]) -> str:
    for row in rows:
        if "kamini" in row["label"].lower():
            return row["path"]
    return rows[0]["path"] if rows else ""


def _probe_seconds(path: Path) -> float:
    """Best-effort source duration; 0 when ffprobe cannot tell."""
    try:
        proc = subprocess.run(
            [
                config.FFPROBE,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return float((proc.stdout or "").strip() or 0)
    except Exception:  # noqa: BLE001 - missing ffprobe, odd file, timeout
        pass
    return 0.0


def _normalize_reference(raw: bytes, suffix: str) -> tuple[bytes, float, float]:
    """Turn any uploaded/recorded audio into a clean 24 kHz mono PCM WAV.

    Returns ``(wav_bytes, seconds, trimmed_from)``; clips longer than 45 s are
    cut to 45 s and ``trimmed_from`` holds the original length.
    """
    if not raw:
        raise ValueError("The audio file is empty.")
    if len(raw) > MAX_REFERENCE_BYTES:
        raise ValueError("That file is too large — keep the reference under 30 MB.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("ref-%Y%m%d-%H%M%S")
    src = OUT_DIR / f".ref-src-{stem}{suffix or '.bin'}"
    dst = OUT_DIR / f".ref-dst-{stem}.wav"
    try:
        src.write_bytes(raw)
        original = _probe_seconds(src)
        try:
            proc = subprocess.run(
                [
                    config.FFMPEG,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-vn",
                    "-t",
                    "45",
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-c:a",
                    "pcm_s16le",
                    str(dst),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except FileNotFoundError as exc:
            raise ValueError("FFmpeg is not available on PATH.") from exc
        if proc.returncode != 0 or not dst.is_file():
            tail = [line for line in (proc.stderr or "").strip().splitlines() if line]
            raise ValueError(
                f"Could not read that audio: {tail[-1] if tail else 'ffmpeg failed'}"
            )
        data = dst.read_bytes()
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
    with wave.open(io.BytesIO(data), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate() or 24000
    seconds = frames / float(rate)
    if seconds < 1.0:
        raise ValueError("That clip is too short — use at least 2 seconds of clean speech.")
    trimmed_from = round(original, 1) if original > 45.05 else 0.0
    return data, seconds, trimmed_from


def save_clone(payload: dict) -> dict:
    """Store a reference clip in assets/voices/uploads and preview the clone."""
    name = " ".join(str(payload.get("name") or "").split())[:48]
    encoded = payload.get("data") or ""
    if not encoded:
        return {"ok": False, "message": "Choose or record a clip first."}
    try:
        raw = base64.b64decode(str(encoded).split(",")[-1], validate=False)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": f"Could not decode the audio: {exc}"}
    suffix = Path(str(payload.get("filename") or "clip.bin")).suffix.lower()[:10] or ".bin"
    try:
        data, seconds, trimmed_from = _normalize_reference(raw, suffix)
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    language = str(payload.get("language") or "hi")
    if language not in PREVIEW_LINES:
        language = "hi"
    gender = str(payload.get("gender") or "female")
    age = str(payload.get("age") or "young")
    if not name:
        name = f"Cloned voice {time.strftime('%H:%M')}"
    try:
        from src.voice_catalog import save_upload

        entry = save_upload(name, data, gender, age, language)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": f"Could not save the voice: {exc}"}

    reference = Path(entry["wav"])
    result = {
        "ok": True,
        "voice": {
            "id": entry["id"],
            "label": entry["label"],
            "path": str(reference),
            "file": reference.name,
            "seconds": round(seconds, 2),
            "trimmed_from": trimmed_from,
            "gender": entry["gender"],
            "age": entry["age"],
            "language": language,
        },
        "reference_url": f"/uploads/{reference.name}",
        "preview": None,
        "preview_error": "",
    }
    try:
        preview = synthesize(
            {
                "text": PREVIEW_LINES[language],
                "language": "hi" if language == "hinglish" else language,
                "voice": str(reference),
                "exaggeration": payload.get("exaggeration", 0.5),
                "cfg_weight": payload.get("cfg_weight", 0.5),
            }
        )
        if preview.get("ok"):
            result["preview"] = preview
        else:
            result["preview_error"] = preview.get("message") or "Preview failed."
    except Exception as exc:  # noqa: BLE001
        result["preview_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _set_state(**kwargs) -> None:
    with _STATE_LOCK:
        _STATE.update(kwargs)


def _get_state() -> dict:
    with _STATE_LOCK:
        return dict(_STATE)


def _client(device: str = "auto") -> ChatterboxClient:
    global _CLIENT
    with _STATE_LOCK:
        if _CLIENT is not None:
            return _CLIENT
    chosen = None if device == "auto" else device
    client = ChatterboxClient(device=chosen)
    with _STATE_LOCK:
        if _CLIENT is None:
            _CLIENT = client
        return _CLIENT


def warm_up(device: str = "auto") -> None:
    """Load the worker (and the model) in the background."""
    _set_state(state="loading", message="Loading Chatterbox Multilingual…")
    started = time.time()
    try:
        client = _client(device)
        client.start()
        _set_state(
            state="ready",
            message=f"Ready in {time.time() - started:.1f}s",
            device=client.device,
            sample_rate=client.sample_rate,
        )
    except Exception as exc:  # noqa: BLE001
        _set_state(state="error", message=f"{type(exc).__name__}: {exc}")


def synthesize(payload: dict) -> dict:
    text = " ".join(str(payload.get("text") or "").split())
    if not text:
        return {"ok": False, "message": "Type a line first."}
    if len(text) > 600:
        text = text[:600].rsplit(" ", 1)[0] + "…"
    language = str(payload.get("language") or "hi")
    if language not in LANGUAGE_LABELS:
        return {"ok": False, "message": f"Unsupported language: {language}"}
    reference = str(payload.get("voice") or "").strip()
    if not reference or not Path(reference).is_file():
        return {"ok": False, "message": "Pick a reference voice first."}
    try:
        exaggeration = min(1.5, max(0.0, float(payload.get("exaggeration", 0.5))))
        cfg_weight = min(1.0, max(0.0, float(payload.get("cfg_weight", 0.5))))
    except (TypeError, ValueError):
        return {"ok": False, "message": "Sliders must be numbers."}

    with _SPEAK_LOCK:
        if _get_state()["state"] == "error":
            _set_state(state="loading", message="Restarting the worker…")
        started = time.time()
        try:
            client = _client()
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            stem = Path(reference).stem
            out = OUT_DIR / f"{stamp}_{stem}_{language}.wav"
            seconds = client.synthesize(
                text,
                out,
                speaker_wav=reference,
                language=language,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        except ChatterboxUnavailable as exc:
            _set_state(state="error", message=str(exc))
            return {"ok": False, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            _set_state(state="error", message=f"{type(exc).__name__}: {exc}")
            return {"ok": False, "message": f"{type(exc).__name__}: {exc}"}
    _set_state(state="ready", message="Ready")
    return {
        "ok": True,
        "url": f"/audio/{out.name}",
        "seconds": round(seconds, 2),
        "render_seconds": round(time.time() - started, 1),
        "voice": Path(reference).name,
        "language": language,
        "path": str(out),
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chatterbox TTS · Kahani Studio</title>
<style>
  :root{
    --bg:#0b1220; --card:#111c2e; --line:#1e2c44; --text:#e7eefb;
    --muted:#93a6c4; --accent:#6ea8fe; --ok:#34d399; --bad:#f87171;
  }
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;background:radial-gradient(1200px 600px at 20% -10%,#16233a 0%,var(--bg) 55%);color:var(--text);font:15px/1.5 system-ui,"Segoe UI",sans-serif}
  .wrap{max-width:920px;margin:0 auto;padding:48px 20px 64px}
  header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:8px}
  h1{font-size:1.4rem;margin:0;letter-spacing:.2px}
  .pill{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;border:1px solid var(--line);background:#0e1726;color:var(--muted);font-size:.8rem}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--muted);box-shadow:0 0 0 3px rgba(147,166,196,.15)}
  .pill.ready .dot{background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.18)}
  .pill.loading .dot{background:#fbbf24;animation:pulse 1s infinite}
  .pill.error .dot{background:var(--bad);box-shadow:0 0 0 3px rgba(248,113,113,.18)}
  @keyframes pulse{50%{opacity:.35}}
  .sub{color:var(--muted);margin:6px 0 26px}
  .card{background:linear-gradient(180deg,#121f33,#0f1929);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:0 18px 48px rgba(0,0,0,.35)}
  label{display:block;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:0 0 7px}
  textarea,select,input[type=text],input[type=number]{width:100%;background:#0b1524;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:11px 12px;font:inherit}
  textarea{min-height:104px;resize:vertical;line-height:1.6}
  textarea:focus,select:focus,input[type=text]:focus{outline:2px solid rgba(110,168,254,.45);outline-offset:1px}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
  .row.three{grid-template-columns:repeat(3,1fr)}
  .cardhead{display:flex;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:4px}
  h2{font-size:1.02rem;margin:0;letter-spacing:.2px}
  .sub2{color:var(--muted);font-size:.85rem;margin:5px 0 0;max-width:52ch}
  .picker{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .btn.ghost{background:#0b1524;border-color:var(--line);color:var(--text);font-weight:500;padding:9px 14px}
  .btn.ghost:hover{border-color:#3d6fc4;filter:none}
  .card + .card{margin-top:22px}
  .sliders{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}
  .slider{display:flex;align-items:center;gap:10px}
  .slider input{flex:1;accent-color:var(--accent)}
  .val{font-variant-numeric:tabular-nums;color:var(--muted);min-width:3.1em;text-align:right;font-size:.85rem}
  .actions{display:flex;align-items:center;gap:12px;margin-top:22px;flex-wrap:wrap}
  button{font:inherit;border-radius:10px;border:1px solid #3d6fc4;background:linear-gradient(180deg,#3f7fdc,#2f63b5);color:#fff;padding:11px 22px;font-weight:600;cursor:pointer}
  button:hover{filter:brightness(1.08)}
  button:disabled{opacity:.55;cursor:progress}
  .hint{color:var(--muted);font-size:.85rem}
  audio{width:100%;margin-top:0;filter:invert(.92) hue-rotate(180deg);border-radius:10px;background:#0b1524}
  .out{margin-top:14px;font-size:.85rem;color:var(--muted);word-break:break-all}
  .out b{color:var(--text);font-weight:600}
  .err{color:var(--bad)}
  .players{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-top:20px}
  .players label{margin-top:0}
  .count{color:var(--muted);font-weight:500;font-size:.85rem;margin-left:6px}
  .vlist{display:grid;gap:8px;margin-top:16px}
  .vrow{display:grid;grid-template-columns:1fr auto auto;gap:10px;align-items:center;border:1px solid var(--line);border-radius:12px;background:#0b1524;padding:10px 12px}
  .vrow.current{border-color:#3d6fc4;box-shadow:0 0 0 1px rgba(110,168,254,.25)}
  .vinfo b{display:block;font-size:.92rem}
  .vinfo span{display:block;color:var(--muted);font-size:.78rem;margin-top:2px}
  .vbtn{padding:7px 12px;font-size:.8rem;border-radius:9px}
  #libPlayer{margin-top:14px}
  footer{margin-top:26px;color:#6f82a0;font-size:.8rem}
  code{background:#0b1524;border:1px solid var(--line);border-radius:6px;padding:1px 6px}
  @media(max-width:640px){.row,.sliders,.row.three{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Chatterbox TTS</h1>
    <span class="pill" id="pill"><span class="dot"></span><span id="pillText">checking…</span></span>
  </header>
  <p class="sub">The voice engine the film renderer uses. Type a line, pick a reference voice, and listen — all local.</p>

  <div class="card">
    <label for="text">Line to speak</label>
    <textarea id="text" spellcheck="false">__DEFAULT_TEXT__</textarea>

    <div class="row">
      <div>
        <label for="language">Language</label>
        <select id="language">__LANGUAGES__</select>
      </div>
      <div>
        <label for="voice">Reference voice</label>
        <select id="voice">__VOICES__</select>
      </div>
    </div>

    <div class="sliders">
      <div>
        <label>Exaggeration <span class="hint">— more drama</span></label>
        <div class="slider">
          <input id="exaggeration" type="range" min="0" max="1.5" step="0.05" value="0.5">
          <span class="val" id="exVal">0.50</span>
        </div>
      </div>
      <div>
        <label>CFG weight <span class="hint">— closer to reference</span></label>
        <div class="slider">
          <input id="cfg" type="range" min="0" max="1" step="0.05" value="0.5">
          <span class="val" id="cfgVal">0.50</span>
        </div>
      </div>
    </div>

    <div class="actions">
      <button id="speak">▶ Speak</button>
      <span class="hint" id="hint">First run loads the model (~1 min).</span>
    </div>

    <audio id="player" controls style="display:none"></audio>
    <div class="out" id="out"></div>
  </div>

  <div class="card" id="cloneCard">
    <div class="cardhead">
      <div>
        <h2>Clone a voice</h2>
        <p class="sub2">Upload a clip or record 5–20 seconds of clean speech. Anything longer than 45 s is trimmed automatically, then saved to <code>assets/voices/uploads</code>, where the cast picker can use it.</p>
      </div>
      <span class="pill" id="clonePill"><span class="dot"></span><span id="clonePillText">idle</span></span>
    </div>

    <div class="row">
      <div>
        <label>Reference audio</label>
        <div class="picker">
          <input id="cloneFile" type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac" hidden>
          <button type="button" class="btn ghost" id="clonePick">Choose file</button>
          <button type="button" class="btn ghost" id="cloneRec">● Record</button>
          <span class="hint" id="cloneFileLabel">no clip selected</span>
        </div>
      </div>
      <div>
        <label for="cloneName">Voice name</label>
        <input id="cloneName" type="text" placeholder="e.g. Dadi Kamla" maxlength="48">
      </div>
    </div>

    <div class="row three">
      <div>
        <label for="cloneGender">Gender</label>
        <select id="cloneGender">
          <option value="female" selected>Female</option>
          <option value="male">Male</option>
        </select>
      </div>
      <div>
        <label for="cloneAge">Age</label>
        <select id="cloneAge">
          <option value="young" selected>Young</option>
          <option value="middle">Middle</option>
          <option value="elder">Elder</option>
        </select>
      </div>
      <div>
        <label for="cloneLang">Voice language</label>
        <select id="cloneLang">
          <option value="hi" selected>Hindi</option>
          <option value="en">English</option>
          <option value="hinglish">Hinglish</option>
        </select>
      </div>
    </div>

    <div class="actions">
      <button type="button" id="cloneSave">Save &amp; preview</button>
      <span class="hint" id="cloneHint">Pick a clip, name it, then save.</span>
    </div>

    <div class="players" id="clonePlayers" style="display:none">
      <div>
        <label>Reference · what it clones</label>
        <audio id="refPlayer" controls></audio>
      </div>
      <div id="clonePreviewBox" style="display:none">
        <label>Cloned voice</label>
        <audio id="clonePlayer" controls></audio>
      </div>
    </div>
    <div class="out" id="cloneOut"></div>
  </div>

  <div class="card" id="libCard">
    <div class="cardhead">
      <div>
        <h2>Cloned &amp; cast voices <span class="count" id="libCount"></span></h2>
        <p class="sub2">Every clone saved here or from the story dashboard, plus the cast reference clips in the XTTS speakers folder. Play one, then press <b>Use</b> to make it the Speak voice above - or cast it in a film.</p>
      </div>
      <button type="button" class="btn ghost" id="libRefresh">↻ Refresh</button>
    </div>
    <audio id="libPlayer" controls style="display:none"></audio>
    <div class="vlist" id="libList"><p class="hint">Loading…</p></div>
  </div>

  <footer>
    Same worker and reference conditioning as the renderer. Renders land in
    <code>output/chatterbox_preview/</code>. Voices come from
    <code>assets/voices/**/*.wav</code>.
  </footer>
</div>

<script>
  const $ = (s) => document.querySelector(s);
  const pill = $("#pill"), pillText = $("#pillText");
  const speak = $("#speak"), hint = $("#hint"), out = $("#out"), player = $("#player");

  const ex = $("#exaggeration"), cfg = $("#cfg");
  ex.addEventListener("input", () => $("#exVal").textContent = Number(ex.value).toFixed(2));
  cfg.addEventListener("input", () => $("#cfgVal").textContent = Number(cfg.value).toFixed(2));

  function setPill(state, text) {
    pill.className = "pill " + (state || "");
    pillText.textContent = text;
  }

  async function poll() {
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      const s = await r.json();
      if (s.state === "ready") {
        setPill("ready", `ready · ${s.device || "auto"} · ${s.sample_rate || 24000} Hz`);
        hint.textContent = "Ready. Press Speak.";
        return;
      }
      if (s.state === "error") {
        setPill("error", "worker failed");
        hint.textContent = s.message || "Worker failed.";
        return;
      }
      if (s.state === "idle") {
        setPill("", "idle · loads on first line");
        hint.textContent = "Press Speak to load the model.";
        return;
      }
      setPill("loading", s.state === "loading" ? "loading model…" : "starting…");
      hint.textContent = s.message || "Loading Chatterbox Multilingual…";
      setTimeout(poll, 2500);
    } catch (err) {
      setPill("error", "server unavailable");
      setTimeout(poll, 4000);
    }
  }

  async function run() {
    const text = $("#text").value.trim();
    if (!text) { hint.textContent = "Type a line first."; return; }
    speak.disabled = true;
    setPill("loading", "speaking…");
    hint.textContent = "Synthesising… the first line after a fresh start can take a while.";
    out.textContent = "";
    try {
      const r = await fetch("/api/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language: $("#language").value,
          voice: $("#voice").value,
          exaggeration: Number(ex.value),
          cfg_weight: Number(cfg.value),
        }),
      });
      const data = await r.json();
      if (!data.ok) {
        hint.textContent = data.message || "Generation failed.";
        setPill("error", "failed");
        return;
      }
      player.src = data.url + "?t=" + Date.now();
      player.style.display = "";
      player.play().catch(() => {});
      setPill("ready", "ready · " + (data.seconds + "s clip"));
      hint.textContent = "Done.";
      out.innerHTML = `<b>${data.seconds}s</b> audio · ${data.render_seconds}s to render · ${data.voice} · ${data.language}<br>${data.path}`;
    } catch (err) {
      hint.textContent = "Request failed: " + err.message;
      setPill("error", "request failed");
    } finally {
      speak.disabled = false;
    }
  }

  speak.addEventListener("click", run);
  poll();

  /* ---------------------------------------------------------------- clone */
  const cloneState = { blob: null, filename: "", rec: null, chunks: [] };
  const clonePill = $("#clonePill"), clonePillText = $("#clonePillText");
  const cloneHint = $("#cloneHint"), cloneOut = $("#cloneOut");
  const clonePlayers = $("#clonePlayers"), clonePreviewBox = $("#clonePreviewBox");
  const refPlayer = $("#refPlayer"), clonePlayer = $("#clonePlayer");

  function setClonePill(tone, text) {
    clonePill.className = "pill " + (tone || "");
    clonePillText.textContent = text;
  }

  function setClip(blob, filename, label) {
    cloneState.blob = blob;
    cloneState.filename = filename || "clip.webm";
    $("#cloneFileLabel").textContent = label;
    if (!blob) return;
    clonePlayers.style.display = "";
    refPlayer.src = URL.createObjectURL(blob);
  }

  function pickFile(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    if (!file.size) { cloneHint.textContent = "That file is empty."; return; }
    if (file.size > 30 * 1024 * 1024) {
      cloneHint.textContent = "That file is too large — keep the reference under 30 MB.";
      setClonePill("error", "too large");
      return;
    }
    const mb = (file.size / 1024 / 1024).toFixed(1);
    setClip(file, file.name, file.name + " · " + mb + " MB");
    if (!$("#cloneName").value.trim()) {
      $("#cloneName").value = file.name.replace(/\\.[^.]+$/, "").slice(0, 48);
    }
    cloneHint.textContent = "Clip ready. Name it and press Save & preview.";
    setClonePill("", "clip ready");
  }

  async function toggleRecord() {
    const active = cloneState.rec;
    if (active && active.state === "recording") { active.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "";
      const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      cloneState.rec = recorder;
      cloneState.chunks = [];
      const started = Date.now();
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size) cloneState.chunks.push(e.data);
      };
      recorder.onstop = () => {
        const seconds = (Date.now() - started) / 1000;
        stream.getTracks().forEach((track) => track.stop());
        cloneState.rec = null;
        $("#cloneRec").textContent = "● Record";
        const blob = new Blob(cloneState.chunks, { type: recorder.mimeType || "audio/webm" });
        if (!blob.size) {
          cloneHint.textContent = "Nothing was recorded — try again.";
          setClonePill("error", "empty");
          return;
        }
        setClip(blob, "recording.webm", "recorded " + seconds.toFixed(1) + " s");
        cloneHint.textContent = "Recording ready. Name it and press Save & preview.";
        setClonePill("", "clip ready");
      };
      recorder.start();
      $("#cloneRec").textContent = "■ Stop";
      setClonePill("loading", "recording…");
      cloneHint.textContent = "Recording… speak naturally for 5–20 seconds.";
      setTimeout(() => {
        if (cloneState.rec && cloneState.rec.state === "recording") cloneState.rec.stop();
      }, 30000);
    } catch (err) {
      cloneHint.textContent =
        "Microphone unavailable: " + err.message + " — you can upload a file instead.";
      setClonePill("error", "no mic");
    }
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = String(reader.result || "");
        resolve(result.includes(",") ? result.split(",", 2)[1] : result);
      };
      reader.onerror = () => reject(reader.error || new Error("could not read the clip"));
      reader.readAsDataURL(blob);
    });
  }

  async function saveClone() {
    if (!cloneState.blob) {
      cloneHint.textContent = "Pick a file or record a clip first.";
      return;
    }
    const btn = $("#cloneSave");
    btn.disabled = true;
    setClonePill("loading", "saving…");
    cloneHint.textContent = "Saving the reference and rendering a preview…";
    cloneOut.textContent = "";
    try {
      const data = await blobToBase64(cloneState.blob);
      const res = await fetch("/api/clone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: $("#cloneName").value.trim(),
          filename: cloneState.filename,
          data,
          gender: $("#cloneGender").value,
          age: $("#cloneAge").value,
          language: $("#cloneLang").value,
          exaggeration: Number(ex.value),
          cfg_weight: Number(cfg.value),
        }),
      });
      const result = await res.json();
      if (!result.ok) {
        cloneHint.textContent = result.message || "Could not save that voice.";
        setClonePill("error", "failed");
        return;
      }
      const voice = result.voice;
      let option = [...document.querySelectorAll("#voice option")].find(
        (item) => item.value === voice.path,
      );
      if (!option) {
        option = document.createElement("option");
        option.value = voice.path;
        option.textContent = voice.label + " · cloned";
        $("#voice").appendChild(option);
      }
      $("#voice").value = voice.path;
      refPlayer.src = result.reference_url + "?t=" + Date.now();
      clonePlayers.style.display = "";
      const trimNote = voice.trimmed_from
        ? " · trimmed from " + voice.trimmed_from + "s"
        : "";
      if (result.preview && result.preview.url) {
        clonePreviewBox.style.display = "";
        clonePlayer.src = result.preview.url + "?t=" + Date.now();
        clonePlayer.play().catch(() => {});
        setClonePill("ready", "clone ready");
        cloneHint.textContent = "Saved. The new voice is selected above — press Speak to use it.";
        cloneOut.innerHTML =
          "<b>" + voice.seconds + "s</b> reference" + trimNote + " · <b>" +
          result.preview.seconds + "s</b> preview · saved as <b>" + voice.label +
          "</b><br>" + voice.path;
      } else {
        clonePreviewBox.style.display = "none";
        setClonePill("ready", "saved");
        cloneHint.textContent =
          "Saved, but the preview could not render: " + (result.preview_error || "unknown error");
        cloneOut.innerHTML =
          "<b>" + voice.seconds + "s</b> reference" + trimNote + " · saved as <b>" +
          voice.label + "</b><br>" + voice.path;
      }
      await loadClones();
    } catch (err) {
      cloneHint.textContent = "Save failed: " + err.message;
      setClonePill("error", "failed");
    } finally {
      btn.disabled = false;
    }
  }

  $("#clonePick").addEventListener("click", () => $("#cloneFile").click());
  $("#cloneFile").addEventListener("change", pickFile);
  $("#cloneRec").addEventListener("click", toggleRecord);
  $("#cloneSave").addEventListener("click", saveClone);

  /* --------------------------------------------------------- cloned list */
  const libPlayer = $("#libPlayer"), libList = $("#libList");
  const escHtml = (value) =>
    String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));

  async function loadClones() {
    try {
      const res = await fetch("/api/voices", { cache: "no-store" });
      const data = await res.json();
      const clones = (data.voices || []).filter((voice) => voice.clone);
      $("#libCount").textContent = clones.length ? "(" + clones.length + ")" : "";
      if (!clones.length) {
        libList.innerHTML =
          '<p class="hint">No cloned voices yet — save one above and it will appear here.</p>';
        return;
      }
      libList.innerHTML = clones
        .map((voice) => {
          const meta = [voice.seconds ? voice.seconds + " s" : "", voice.gender, voice.age, voice.language]
            .filter(Boolean)
            .join(" · ");
          const current = $("#voice").value === voice.path ? " current" : "";
          return (
            '<div class="vrow' + current + '" data-path="' + escHtml(voice.path) +
            '" data-url="' + escHtml(voice.url) + '">' +
            '<div class="vinfo"><b>' + escHtml(voice.label) + "</b><span>" +
            escHtml(meta || voice.file) + "</span></div>" +
            '<button type="button" class="btn ghost vbtn" data-act="play">▶ Play</button>' +
            '<button type="button" class="btn ghost vbtn" data-act="use">Use</button>' +
            "</div>"
          );
        })
        .join("");
      libList.querySelectorAll(".vrow").forEach((row) => {
        row.querySelector('[data-act="play"]').addEventListener("click", () => {
          libPlayer.style.display = "";
          libPlayer.src = row.dataset.url + "?t=" + Date.now();
          libPlayer.play().catch(() => {});
        });
        row.querySelector('[data-act="use"]').addEventListener("click", () => {
          const path = row.dataset.path;
          const option = [...document.querySelectorAll("#voice option")].find(
            (item) => item.value === path,
          );
          if (!option) return;
          $("#voice").value = path;
          libList.querySelectorAll(".vrow").forEach((other) => {
            other.classList.toggle("current", other === row);
          });
          $("#text").scrollIntoView({ behavior: "smooth", block: "center" });
          setTimeout(() => $("#text").focus(), 400);
          hint.textContent = "Speak voice set to " + option.textContent + ".";
        });
      });
    } catch (err) {
      libList.innerHTML =
        '<p class="hint err">Could not load the voice list: ' + escHtml(err.message) + "</p>";
    }
  }

  $("#libRefresh").addEventListener("click", loadClones);
  loadClones();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "KahaniChatterbox/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quiet console
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            voices = _voice_list()
            default = _default_voice(voices)
            voice_html = "".join(
                f'<option value="{_attr(row["path"])}"'
                f'{" selected" if row["path"] == default else ""}>'
                f'{_attr(row["label"] + " · cloned" if row["clone"] else row["file"])}'
                "</option>"
                for row in voices
            ) or '<option value="">No WAV files in assets/voices</option>'
            lang_html = "".join(
                f'<option value="{code}"{" selected" if code == "hi" else ""}>{name} ({code})</option>'
                for code, name in LANGUAGE_LABELS.items()
            )
            page = (
                PAGE.replace("__DEFAULT_TEXT__", _attr(DEFAULT_TEXT))
                .replace("__LANGUAGES__", lang_html)
                .replace("__VOICES__", voice_html)
            )
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            state = _get_state()
            self._json(
                {
                    **state,
                    "voices": len(_voice_rows()),
                    "language": "hi",
                    "out_dir": str(OUT_DIR),
                }
            )
            return
        if path == "/api/voices":
            self._json({"ok": True, "voices": _voice_list()})
            return
        if path.startswith("/audio/"):
            name = Path(unquote(path[len("/audio/"):])).name
            candidate = (OUT_DIR / name).resolve()
            try:
                candidate.relative_to(OUT_DIR.resolve())
            except ValueError:
                self._json({"ok": False, "message": "Bad path."}, 400)
                return
            if not candidate.is_file():
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            ctype = mimetypes.guess_type(candidate.name)[0] or "audio/wav"
            data = candidate.read_bytes()
            self._send(200, data, ctype)
            return
        if path.startswith("/uploads/"):
            name = Path(unquote(path[len("/uploads/"):])).name
            if not name.lower().endswith(".wav"):
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            candidate = (UPLOAD_DIR / name).resolve()
            if candidate.parent != UPLOAD_DIR.resolve() or not candidate.is_file():
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            self._send(200, candidate.read_bytes(), "audio/wav")
            return
        if path.startswith(("/voices/", "/speakers/")):
            prefix = "/voices/" if path.startswith("/voices/") else "/speakers/"
            folder = (
                config.VOICES_DIR if prefix == "/voices/" else config.CUSTOM_SPEAKERS_DIR
            )
            relative = unquote(path[len(prefix):])
            if not folder or not relative:
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            root = Path(folder).resolve()
            candidate = (root / relative).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                self._json({"ok": False, "message": "Bad path."}, 400)
                return
            if candidate.suffix.lower() != ".wav" or not candidate.is_file():
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            self._send(200, candidate.read_bytes(), "audio/wav")
            return
        self._json({"detail": "Not Found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in {"/api/speak", "/api/clone"}:
            self._json({"ok": False, "message": "Not found."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_REQUEST_BYTES:
                self._json({"ok": False, "message": "That upload is too large."}, 413)
                return
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("expected an object")
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "message": f"Bad request: {exc}"}, 400)
            return
        result = save_clone(payload) if path == "/api/clone" else synthesize(payload)
        self._json(result, 200 if result.get("ok") else 400)


def _attr(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chatterbox TTS preview dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--open", action="store_true", help="Open the page in a browser")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load the model at startup instead of on the first line "
        "(needs a free GPU if a film is rendering)",
    )
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)

    config.CHATTERBOX_TIMEOUT = max(60, int(args.timeout))
    if not config.CHATTERBOX_PYTHON or not Path(config.CHATTERBOX_PYTHON).is_file():
        print(
            "Chatterbox is not installed. Create the environment first:\n"
            "  python -m venv .venv-chatterbox\n"
            "  .venv-chatterbox\\Scripts\\pip install chatterbox-tts",
            flush=True,
        )
        return 1

    voices = _voice_rows()
    print(f"Chatterbox TTS dashboard: {len(voices)} reference voices", flush=True)
    for row in voices:
        print(f"  - {row['label']}", flush=True)

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"Port {args.port} is busy ({exc}). Try --port {args.port + 1}.", flush=True)
        return 1
    server.daemon_threads = True

    if args.preload:
        threading.Thread(target=warm_up, args=(args.device,), daemon=True).start()

    url = f"http://{args.host}:{args.port}/"
    print(f"Open {url}  (Ctrl+C stops it)", flush=True)
    if args.open:
        try:
            webbrowser.open(url, new=1, autoraise=True)
        except Exception:  # noqa: BLE001
            pass

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with _STATE_LOCK:
            client = _CLIENT
        if client is not None:
            client.close()
        print("Chatterbox dashboard stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
