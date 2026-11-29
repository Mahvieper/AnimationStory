"""Curated cast voices for the dashboard picker.

The pipeline clones a voice from a short reference WAV (Chatterbox) or a
built-in XTTS latent.  That is powerful but the raw engine names are opaque to
a new user, so this module turns the available voices into a small, friendly
catalog grouped by age and gender, with a sensible speaking pace for each.

Custom reference WAVs uploaded from the dashboard live in
``assets/voices/uploads`` and join the catalog automatically.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config

# Friendly names for the reference WAVs that ship with the project.
# name -> (label, description, gender, age, pace, tags)
KNOWN = {
    "anita": ("Anita", "bright young woman", "female", "young", 1.08, ["bright", "young", "lead"]),
    "viraj": ("Viraj", "soft-spoken young man", "male", "young", 1.06, ["soft", "young"]),
    "dadaji": ("Dadaji", "dramatic elder", "male", "elder", 1.00, ["deep", "elder"]),
    "bunty funny": ("Bunty", "comic sidekick", "male", "young", 1.10, ["comic", "fast"]),
}

# Built-in XTTS latents that read Hindi clearly.  They add mature female and
# older-male colours the cloned WAVs do not cover.
XTTS_PICKS = [
    ("Gitta Nikolina", "Kamini", "warm mature woman", "female", "middle", 1.04, ["warm", "mother"]),
    ("Alexandra Hisakawa", "Alexandra", "sharp mature woman", "female", "middle", 1.06, ["sharp", "mother"]),
    ("Lilya Stainthorpe", "Lilya", "elegant older woman", "female", "middle", 1.02, ["elegant", "aunt"]),
]

PREVIEW_DIR = config.OUTPUT_DIR / "voice_previews"
UPLOAD_DIR = config.VOICES_DIR / "uploads"

SAMPLE_TEXT = {
    "hi": "नमस्ते! मैं इस कहानी का एक किरदार हूँ। आज हमारे घर में कुछ बहुत बड़ा होने वाला है।",
    "en": "Hello! I am one of the characters in this story. Something very big is about to happen in our house today.",
    "hinglish": "Hello! Main is kahani ka ek character hoon. Aaj hamare ghar mein kuch bada hone wala hai.",
}


def slugify(name: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-")
    return value[:48] or "voice"


def _pace_for(gender: str, age: str) -> float:
    if age == "elder":
        return 1.0
    if age == "middle":
        return 1.04
    return 1.08 if gender == "female" else 1.06


def _custom_entries() -> list[dict]:
    from .voice_bank import load_custom_speakers

    entries: list[dict] = []
    for speaker in load_custom_speakers():
        stem = Path(speaker.wav).stem
        known = KNOWN.get(stem.strip().lower())
        if known:
            label, description, gender, age, pace, tags = known
        else:
            label = stem
            description = speaker.style if speaker.style and speaker.style != "auto-discovered" else "custom clone"
            gender = speaker.gender
            age = speaker.age
            pace = _pace_for(gender, age)
            tags = ["custom"]
        entries.append(
            {
                "id": slugify(stem),
                "label": label,
                "description": description,
                "gender": gender,
                "age": age,
                "language": "hi",
                "engine": "chatterbox",
                "speaker": stem,
                "wav": str(speaker.wav),
                "pace": pace,
                "tags": tags,
            }
        )
    return entries


def _xtts_entries() -> list[dict]:
    return [
        {
            "id": slugify(label),
            "label": label,
            "description": description,
            "gender": gender,
            "age": age,
            "language": "hi",
            "engine": "xtts",
            "speaker": speaker,
            "wav": "",
            "pace": pace,
            "tags": tags,
        }
        for speaker, label, description, gender, age, pace, tags in XTTS_PICKS
    ]


def _upload_entries() -> list[dict]:
    entries: list[dict] = []
    if not UPLOAD_DIR.is_dir():
        return entries
    for wav in sorted(UPLOAD_DIR.glob("*.wav")):
        meta_path = wav.with_suffix(".json")
        meta: dict = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        label = str(meta.get("label") or wav.stem)
        gender = str(meta.get("gender") or "female")
        age = str(meta.get("age") or "young")
        entries.append(
            {
                "id": slugify(wav.stem),
                "label": label,
                "description": str(meta.get("description") or "your uploaded voice"),
                "gender": gender,
                "age": age,
                "language": str(meta.get("language") or "hi"),
                "engine": "chatterbox",
                "speaker": wav.stem,
                "wav": str(wav),
                "pace": float(meta.get("pace") or _pace_for(gender, age)),
                "tags": ["uploaded"],
            }
        )
    return entries


def catalog() -> list[dict]:
    """Every voice the dashboard can cast, in a stable display order."""
    seen: set[str] = set()
    voices: list[dict] = []
    for entry in _custom_entries() + _upload_entries() + _xtts_entries():
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        preview = PREVIEW_DIR / f"{entry['id']}.wav"
        entry["preview_url"] = (
            f"/files/{preview.relative_to(config.BASE_DIR).as_posix()}"
            f"?v={int(preview.stat().st_mtime)}"
            if preview.is_file()
            else ""
        )
        voices.append(entry)
    return voices


def find(voice_id: str) -> dict | None:
    for entry in catalog():
        if entry["id"] == voice_id:
            return entry
    return None


def profile_for(entry: dict) -> dict:
    """Build a VoiceEngine profile for a catalog entry."""
    return {
        "display_name": entry["label"],
        "voice_hi": "hm_omega",
        "voice_en": "am_onyx",
        "xtts_speaker": entry.get("speaker", ""),
        "xtts_speaker_wav": entry.get("wav", ""),
        "engine_override": entry.get("engine", ""),
        "speed": float(entry.get("pace") or 1.0),
        "pitch": 1.0,
    }


def save_upload(name: str, data: bytes, gender: str, age: str, language: str) -> dict:
    """Store a user reference WAV and return its catalog entry."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    target = UPLOAD_DIR / f"{slug}.wav"
    target.write_bytes(data)
    meta = {
        "label": name.strip() or slug,
        "gender": gender if gender in ("female", "male") else "female",
        "age": age if age in ("young", "middle", "elder") else "young",
        "language": language if language in ("hi", "en", "hinglish") else "hi",
        "description": "your uploaded voice",
    }
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    entry = next((v for v in catalog() if v["id"] == slug), None)
    if entry is None:
        raise RuntimeError("Upload saved but could not be catalogued")
    return entry
