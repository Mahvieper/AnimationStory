"""Voice-bank casting: one distinct, age-appropriate voice per character.

The bank is built from the 58 multilingual speaker latents shipped with XTTS
v2 (natural Hindi + English) and falls back to Kokoro voices when XTTS is not
installed.  Casting is deterministic:

* the same character name usually gets the same voice across stories,
* two characters in the same story never share a speaker,
* pitch/speed is tuned to the character's age and gender.

The result is written into ``Storyboard.characters`` by
``src.cast_manager`` and consumed by ``src.voice_engine``.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

# XTTS v2 built-in speaker latents, grouped by perceived gender.
MALE_SPEAKERS = [
    "Kumar Dahl",
    "Viktor Eka",
    "Andrew Chipper",
    "Gilberto Mathias",
    "Badr Odhiambo",
    "Dionisio Schuyler",
    "Royston Min",
    "Abrahan Mack",
    "Adde Michal",
    "Baldur Sanjin",
    "Craig Gutsy",
    "Damien Black",
    "Ilkin Urbano",
    "Kazuhiko Atallah",
    "Ludvig Milivoj",
    "Suad Qasim",
    "Torcull Diarmuid",
    "Viktor Menelaos",
    "Zacharie Aimilios",
    "Filip Traverse",
    "Damjan Chapman",
    "Wulf Carlevaro",
    "Aaron Dreschner",
    "Eugenio Mataracı",
    "Ferran Simen",
    "Xavier Hayasaka",
    "Luis Moray",
    "Marcos Rudaski",
]
FEMALE_SPEAKERS = [
    "Ana Florence",
    "Claribel Dervla",
    "Daisy Studious",
    "Gracie Wise",
    "Tammie Ema",
    "Alison Dietlinde",
    "Annmarie Nele",
    "Asya Anara",
    "Brenda Stern",
    "Gitta Nikolina",
    "Henriette Usha",
    "Sofia Hellen",
    "Tammy Grit",
    "Tanja Adelina",
    "Vjollca Johnnie",
    "Nova Hogarth",
    "Maja Ruoho",
    "Uta Obando",
    "Lidiya Szekeres",
    "Chandra MacFarland",
    "Szofi Granger",
    "Camilla Holmström",
    "Lilya Stainthorpe",
    "Zofija Kendrick",
    "Narelle Moon",
    "Barbora MacLean",
    "Alexandra Hisakawa",
    "Alma María",
    "Rosemary Okafor",
    "Ige Behringer",
]

# Kokoro fallback pool (v1.0 ships four Hindi voices in total).
KOKORO_HI_MALE = ["hm_omega", "hm_psi"]
KOKORO_HI_FEMALE = ["hf_alpha", "hf_beta"]
KOKORO_EN_MALE = ["am_onyx", "am_adam", "am_michael", "am_echo", "am_eric", "am_liam"]
KOKORO_EN_FEMALE = ["af_heart", "af_bella", "af_sarah", "af_nicole", "af_kore", "af_sky"]

# age -> (pitch multiplier, speed multiplier, label)
AGE_STYLE = {
    "child": (1.18, 1.05, "child"),
    "young": (1.05, 1.02, "young"),
    "middle": (0.97, 0.99, "middle-aged"),
    "elder": (0.86, 0.90, "elderly"),
}

ACCENTS = ["#E8A33D", "#4FB3A9", "#7FA7E8", "#E4695F", "#9B8CF0", "#67C48A", "#F2C14E"]

FEMALE_WORDS = (
    "woman", "women", "girl", "lady", "mother", "maa", "mata", "wife", "sister",
    "grandmother", "dadi", "grandma", "queen", "rani", "aunt", "bhabhi", "devi",
    "female", "she", "her", "daughter", "beti", "widow", "nurse", "teacher",
    "औरत", "महिला", "लड़की", "माँ", "दादी", "बहन", "रानी", "बेटी", "देवी",
)
MALE_WORDS = (
    "man", "men", "boy", "lad", "father", "papa", "baba", "husband", "brother",
    "grandfather", "dada", "grandpa", "king", "raja", "uncle", "chacha", "male",
    "he", "him", "son", "beta", "farmer", "merchant", "guard", "soldier", "potter",
    "blacksmith", "weaver", "teacher", "priest", "guru", "sage", "thief", "trader",
    "आदमी", "पुरुष", "लड़का", "पिता", "बाबा", "दादा", "राजा", "भाई", "बेटा",
)
CHILD_WORDS = (
    "boy", "girl", "child", "kid", "lad", "lass", "beta", "beti", "bachcha",
    "लड़का", "लड़की", "बच्चा", "बच्ची",
)
ELDER_WORDS = (
    "old", "elder", "elderly", "aged", "grandmother", "grandfather", "grandma",
    "grandpa", "dadi", "dada", "बुज़ुर्ग", "बूढ़ा", "बूढ़ी", "दादी", "दादा",
)
MIDDLE_WORDS = (
    "middle", "middle-aged", "middle aged", "adult", "father", "mother", "parent",
    "व्यस्क", "अधेड़",
)


@dataclass(frozen=True)
class VoiceCasting:
    name: str
    speaker: str
    kokoro_hi: str
    kokoro_en: str
    engine: str
    gender: str
    age: str
    speed: float
    pitch: float
    accent: str
    speaker_wav: str = ""


@dataclass(frozen=True)
class CustomSpeaker:
    """A cloned reference WAV plus the casting metadata for it."""

    name: str
    wav: str
    gender: str
    age: str
    style: str = ""


def _resolve_custom_wav(raw: str) -> Path | None:
    """Find a reference WAV by absolute path or by name in the speaker folder."""
    raw = str(raw or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_absolute() and path.is_file():
        return path
    for base in (config.CUSTOM_SPEAKERS_DIR, config.VOICES_DIR):
        if base and (Path(base) / raw).is_file():
            return Path(base) / raw
    return None


def _custom_key(speaker: CustomSpeaker | str) -> str:
    if isinstance(speaker, CustomSpeaker):
        return f"wav:{Path(speaker.wav).as_posix().lower()}"
    return f"wav:{Path(str(speaker)).as_posix().lower()}"


def _age_compatible(voice_age: str, want_age: str) -> bool:
    """A cloned voice is only cast for the age it was recorded for."""
    return voice_age == want_age


def load_custom_speakers() -> list[CustomSpeaker]:
    """Load cloned reference voices from the manifest + speaker folder.

    The manifest (``assets/voices/custom_speakers.json``) supplies the friendly
    name, gender and age for each clone.  Any other WAV in the XTTS ``speakers``
    folder is auto-discovered and its gender/age inferred from the filename.
    """
    if not config.CUSTOM_VOICES:
        return []
    entries: list[dict] = []
    manifest = config.CUSTOM_SPEAKERS_FILE
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            data = {}
        rows = data.get("voices") if isinstance(data, dict) else data
        if isinstance(rows, list):
            entries.extend(row for row in rows if isinstance(row, dict))
        elif isinstance(rows, dict):
            for name, row in rows.items():
                if isinstance(row, dict):
                    entries.append({**row, "name": row.get("name", name)})

    speakers: list[CustomSpeaker] = []
    seen_paths: set[str] = set()
    seen_names: set[str] = set()

    for row in entries:
        name = str(row.get("name") or "").strip()
        raw = str(row.get("file") or row.get("path") or row.get("wav") or "").strip()
        wav = _resolve_custom_wav(raw)
        if not name or wav is None:
            continue
        key = str(wav.resolve()).lower()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        seen_names.add(name.lower())
        style = str(row.get("style") or "")
        speakers.append(
            CustomSpeaker(
                name=name,
                wav=str(wav),
                gender=normalize_gender(row.get("gender"), name, style),
                age=normalize_age(row.get("age"), style, name),
                style=style,
            )
        )

    folder = config.CUSTOM_SPEAKERS_DIR
    if folder and Path(folder).is_dir():
        for wav in sorted(Path(folder).glob("*.wav")):
            stem = wav.stem
            if stem.lower() in {"male", "female", "calm_female", "demo"}:
                continue
            key = str(wav.resolve()).lower()
            if key in seen_paths or stem.lower() in seen_names:
                continue
            seen_paths.add(key)
            seen_names.add(stem.lower())
            speakers.append(
                CustomSpeaker(
                    name=stem,
                    wav=str(wav),
                    gender=infer_gender(stem),
                    age=infer_age(stem),
                    style="auto-discovered",
                )
            )
    return speakers


def _hash01(*parts: object) -> float:
    text = "|".join(str(p) for p in parts)
    value = 2166136261
    for char in text:
        value ^= ord(char)
        value = (value * 16777619) & 0xFFFFFFFF
    return (value % 100000) / 100000.0


def infer_gender(*texts: str) -> str:
    low = " ".join(str(t or "") for t in texts).lower()
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in FEMALE_WORDS):
        return "female"
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in MALE_WORDS):
        return "male"
    return "female" if _hash01(low) < 0.5 else "male"


def infer_age(*texts: str) -> str:
    low = " ".join(str(t or "") for t in texts).lower()
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in CHILD_WORDS):
        return "child"
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in ELDER_WORDS):
        return "elder"
    if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in MIDDLE_WORDS):
        return "middle"
    return "young"


def normalize_gender(value: str | None, *fallback_text: str) -> str:
    low = str(value or "").strip().lower()
    if low in {"female", "f", "woman", "girl"}:
        return "female"
    if low in {"male", "m", "man", "boy"}:
        return "male"
    return infer_gender(*fallback_text)


def normalize_age(value: str | None, *fallback_text: str) -> str:
    low = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    aliases = {
        "child": "child",
        "kid": "child",
        "young": "young",
        "youth": "young",
        "adult": "middle",
        "middle": "middle",
        "middle aged": "middle",
        "old": "elder",
        "elder": "elder",
        "elderly": "elder",
        "senior": "elder",
    }
    if low in aliases:
        return aliases[low]
    return infer_age(*fallback_text)


def xtts_available() -> bool:
    return bool(config.XTTS_ENABLED and config.TTS_MODE != "kokoro")


def _pick_speaker(
    gender: str,
    seed: str,
    used: set[str],
    counts: dict[str, int],
) -> str:
    pool = FEMALE_SPEAKERS if gender == "female" else MALE_SPEAKERS
    start = int(_hash01(seed, gender) * len(pool))
    for offset in range(len(pool)):
        candidate = pool[(start + offset) % len(pool)]
        if candidate not in used:
            return candidate
    # Every speaker in this gender pool is already cast: reuse the least-used
    # one, but the pitch/age styling still makes the performance distinct.
    return min(pool, key=lambda v: (counts.get(v, 0), pool.index(v)))


def _kokoro_voice(gender: str, language: str, used: dict[str, int]) -> str:
    if language == "hi":
        pool = KOKORO_HI_FEMALE if gender == "female" else KOKORO_HI_MALE
    else:
        pool = KOKORO_EN_FEMALE if gender == "female" else KOKORO_EN_MALE
    return min(pool, key=lambda v: (used.get(v, 0), pool.index(v)))


def cast_voices(
    members: list[dict],
    *,
    use_xtts: bool | None = None,
    reserved_speakers: set[str] | None = None,
    preferred_speakers: dict[str, str] | None = None,
    preferred_wavs: dict[str, str] | None = None,
    custom_speakers: list[CustomSpeaker] | None = None,
) -> dict[str, VoiceCasting]:
    """Return a unique, age-appropriate voice for every cast member.

    ``members`` entries accept ``name``, ``display_name``, ``description``,
    ``gender`` and ``age``.  The first two are used to seed a stable choice so
    recurring characters keep their voice between runs.  ``preferred_speakers``
    carries the speaker stored in an existing rig so a returning character is
    not recast just because the rest of the cast changed; ``preferred_wavs``
    does the same for cloned reference voices.

    Cloned voices from ``custom_speakers`` (the manifest plus any WAV in the
    XTTS speakers folder) are preferred when their gender and age suit the
    character, and are always unique within the story.
    """
    if use_xtts is None:
        use_xtts = xtts_available()
    if custom_speakers is None:
        custom_speakers = load_custom_speakers() if use_xtts else []
    customs = list(custom_speakers or [])
    custom_by_name = {c.name.strip().lower(): c for c in customs}
    custom_by_wav = {str(Path(c.wav).resolve()).lower(): c for c in customs}

    preferred = {
        str(key).strip().lower().replace(" ", "_"): value
        for key, value in (preferred_speakers or {}).items()
        if value
    }
    preferred_wav_map = {
        str(key).strip().lower().replace(" ", "_"): str(value)
        for key, value in (preferred_wavs or {}).items()
        if value
    }
    used_speakers = set(reserved_speakers or ())
    speaker_counts: dict[str, int] = {}
    used_kokoro_hi: dict[str, int] = {}
    used_kokoro_en: dict[str, int] = {}
    result: dict[str, VoiceCasting] = {}

    ordered = sorted(members, key=lambda m: str(m.get("name", "")))
    for member in ordered:
        name = str(member.get("name") or "").strip().lower().replace(" ", "_")
        if not name:
            continue
        display = str(member.get("display_name") or name.replace("_", " ").title())
        description = str(member.get("description") or "")
        gender = normalize_gender(
            member.get("gender"), display, name.replace("_", " "), description
        )
        age = normalize_age(member.get("age"), description, display)
        pitch_mul, speed_mul, _ = AGE_STYLE[age]

        pool = FEMALE_SPEAKERS if gender == "female" else MALE_SPEAKERS
        stored = preferred.get(name)
        chosen: CustomSpeaker | None = None
        speaker = ""

        if use_xtts:
            # 1. A cloned voice already saved on the character's rig keeps it.
            want_wav = preferred_wav_map.get(name)
            if want_wav:
                candidate = custom_by_wav.get(str(Path(want_wav).resolve()).lower())
                if candidate and _custom_key(candidate) not in used_speakers:
                    chosen = candidate
            if chosen is None and stored:
                candidate = custom_by_name.get(stored.strip().lower())
                if (
                    candidate
                    and _custom_key(candidate) not in used_speakers
                    and candidate.gender == gender
                ):
                    chosen = candidate
                elif stored in pool and stored not in used_speakers:
                    speaker = stored

            # 2. Otherwise prefer a fresh clone that matches gender + age.
            if chosen is None and not speaker:
                ranked = sorted(
                    customs,
                    key=lambda c: (
                        c.gender != gender,
                        c.age != age,
                        _hash01("custom", name, display, c.name),
                        c.name,
                    ),
                )
                for candidate in ranked:
                    if candidate.gender != gender:
                        continue
                    if not _age_compatible(candidate.age, age):
                        continue
                    if _custom_key(candidate) in used_speakers:
                        continue
                    chosen = candidate
                    break

            # 3. Fall back to the built-in latents.
            if chosen is None and not speaker:
                speaker = _pick_speaker(
                    gender,
                    f"{name}:{display}:{description}",
                    used_speakers,
                    speaker_counts,
                )
        else:
            if stored and stored in pool and stored not in used_speakers:
                speaker = stored
            else:
                speaker = _pick_speaker(
                    gender,
                    f"{name}:{display}:{description}",
                    used_speakers,
                    speaker_counts,
                )

        if chosen is not None:
            speaker = chosen.name
            speaker_wav = chosen.wav
            key = _custom_key(chosen)
        else:
            speaker_wav = ""
            key = speaker
        used_speakers.add(key)
        speaker_counts[key] = speaker_counts.get(key, 0) + 1

        # Tiny deterministic timing/pitch variation per character keeps two
        # same-age performances from feeling like copies.
        jitter = (_hash01("jitter", name) - 0.5) * 0.04
        pitch = round(max(0.80, min(1.30, pitch_mul + jitter)), 3)
        speed = round(max(0.72, min(1.24, speed_mul + jitter * 0.5)), 3)
        accent = ACCENTS[int(_hash01("accent", name) * len(ACCENTS)) % len(ACCENTS)]

        kokoro_hi = _kokoro_voice(gender, "hi", used_kokoro_hi)
        kokoro_en = _kokoro_voice(gender, "en", used_kokoro_en)
        used_kokoro_hi[kokoro_hi] = used_kokoro_hi.get(kokoro_hi, 0) + 1
        used_kokoro_en[kokoro_en] = used_kokoro_en.get(kokoro_en, 0) + 1

        result[name] = VoiceCasting(
            name=name,
            speaker=speaker,
            kokoro_hi=kokoro_hi,
            kokoro_en=kokoro_en,
            engine="xtts" if use_xtts else "kokoro",
            gender=gender,
            age=age,
            speed=speed,
            pitch=pitch,
            accent=accent,
            speaker_wav=speaker_wav,
        )
    return result


def current_engine() -> str:
    """Human-readable TTS backend for logs/manifests."""
    if config.TTS_MODE == "kokoro":
        return "kokoro"
    if config.TTS_MODE == "xtts":
        return "xtts" if config.XTTS_ENABLED else "kokoro (xtts unavailable)"
    return "xtts" if config.XTTS_ENABLED else "kokoro"
