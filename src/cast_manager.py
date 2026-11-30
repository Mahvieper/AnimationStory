"""Turn a storyboard's dynamic cast into rigs + one unique voice per character.

The local LLM is free to invent any villagers it needs.  This module:

1. collects the cast (or derives it from the scenes for old storyboards),
2. draws any character that does not exist yet with ``character_factory``,
3. normalises the names used in scene placements/dialogue,
4. assigns a distinct, age-appropriate voice to every character, and
5. writes the result back into ``Storyboard.characters`` and each ``rig.json``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config, voice_bank
from .schemas import CastMember, CharacterProfile, Storyboard
from .utils import get_logger, save_json


DEVANAGARI_TO_LATIN = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "ः": "h", "्": "", "।": "",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}


def _ascii(text: str) -> str:
    return "".join(DEVANAGARI_TO_LATIN.get(ch, ch) for ch in str(text))


def _slug(text: str) -> str:
    value = _ascii(text)
    value = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower())
    return value.strip("_")[:40] or "villager"


def _title(text: str) -> str:
    value = " ".join(str(text or "").split())
    return value or "Villager"


def _rig_rows() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not config.CHARACTERS_DIR.is_dir():
        return rows
    for folder in sorted(config.CHARACTERS_DIR.iterdir()):
        rig_path = folder / "rig.json"
        if not folder.is_dir() or not rig_path.exists():
            continue
        try:
            rig = json.loads(rig_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows[folder.name] = rig
    return rows


_GENERIC_NAME_TAILS = {
    "आदमी", "औरत", "बच्चा", "बच्ची", "लड़का", "लड़की", "युवक", "युवती",
    "नातिन", "नाती", "बुढ़िया", "बूढ़ा", "बॉय", "गर्ल",
}


def _clean_display_name(value: str) -> str:
    """Drop a role noun the LLM glued to a name: 'सीता औरत' -> 'सीता'."""
    text = " ".join(str(value or "").split())
    parts = text.split()
    if len(parts) >= 2 and parts[0] in _GENERIC_NAME_TAILS:
        parts = parts[1:]
    if len(parts) >= 2 and parts[-1] in _GENERIC_NAME_TAILS:
        parts = parts[:-1]
    return " ".join(parts) or text


def _member_from_rig(name: str, rig: dict) -> CastMember:
    voice = rig.get("voice") or {}
    catalog = config.VOICE_CATALOG.get(name, {})
    # Curated starter characters keep their catalogue gender/age even if an old
    # rig.json predates those fields.
    gender = str(catalog.get("gender") or rig.get("gender") or voice.get("gender") or "")
    age = str(catalog.get("age") or rig.get("age") or voice.get("age") or "")
    return CastMember(
        name=name,
        display_name=_clean_display_name(
            rig.get("display_name", name.replace("_", " ").title())
        ),
        display_hi=rig.get("display_hi", catalog.get("display_hi", "")),
        description=str(
            rig.get("description")
            or catalog.get("description")
            or ""
        ),
        gender=gender,
        age=age,
    )


def _collect_members(storyboard: Storyboard, rows: dict[str, dict]) -> list[CastMember]:
    members: dict[str, CastMember] = {}

    for member in storyboard.cast:
        name = _slug(member.name)
        if not name:
            continue
        display = _clean_display_name(
            member.display_name or name.replace("_", " ").title()
        )
        existing = _member_from_rig(name, rows[name]) if name in rows else None
        members[name] = CastMember(
            name=name,
            display_name=display,
            display_hi=member.display_hi or (existing.display_hi if existing else ""),
            description=member.description or (existing.description if existing else ""),
            gender=member.gender or (existing.gender if existing else ""),
            age=member.age or (existing.age if existing else ""),
        )

    # Derive any scene character the director forgot to put in the cast.
    for scene in storyboard.scenes:
        names = [p.name for p in scene.characters_on_stage] + [
            t.speaker for t in scene.dialogue_turns
        ]
        for raw in names:
            name = _slug(raw)
            if not name or name in members:
                continue
            if name in rows:
                members[name] = _member_from_rig(name, rows[name])
            else:
                display = _title(str(raw).replace("_", " "))
                members[name] = CastMember(
                    name=name,
                    display_name=display,
                    description="village character",
                )

    # Old storyboards can carry voice metadata on `characters` without a cast.
    for name, profile in storyboard.characters.items():
        key = _slug(name)
        if key in members:
            if not members[key].display_name:
                members[key].display_name = profile.display_name
            if not members[key].description:
                members[key].description = profile.description
            if not members[key].gender:
                members[key].gender = profile.gender
            if not members[key].age:
                members[key].age = profile.age
            continue
        members[key] = CastMember(
            name=key,
            display_name=profile.display_name or key.replace("_", " ").title(),
            display_hi=profile.display_hi,
            description=profile.description,
            gender=profile.gender,
            age=profile.age,
        )

    return sorted(members.values(), key=lambda m: m.name)


def _alias_map(members: list[CastMember], rows: dict[str, dict]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for member in members:
        candidates = {
            member.name,
            _slug(member.name),
            _slug(member.display_name),
            member.display_name.lower(),
            member.display_hi.lower(),
            member.display_name.split()[0].lower() if member.display_name else "",
        }
        for candidate in candidates:
            if candidate:
                aliases[candidate] = member.name
    for name, rig in rows.items():
        display = str(rig.get("display_name", "")).lower()
        if display:
            aliases.setdefault(display, name)
            aliases.setdefault(_slug(display), name)
    return aliases


def _canonical(raw: str, aliases: dict[str, str], members: list[CastMember]) -> str:
    key = _slug(raw)
    if key in aliases:
        return aliases[key]
    low = str(raw).strip().lower()
    if low in aliases:
        return aliases[low]
    # Fuzzy: an invented name with an extra word ("meera_devi") still matches.
    for alias, canonical in aliases.items():
        if alias and (alias in key or key in alias):
            return canonical
    return key


def _create_missing(
    members: list[CastMember],
    rows: dict[str, dict],
    *,
    create_rigs: bool,
    prefer_ai: bool | None = None,
    rebuild_non_ai: bool = False,
) -> tuple[list[CastMember], list[str], list[str]]:
    logger = get_logger()
    from .character_factory import STARTERS, create_character

    created: list[str] = []
    reused: list[str] = []
    for member in members:
        repaint = False
        if member.name in rows:
            rig = rows[member.name] or {}
            # A hand-drawn rig stays frontal (0°).  When the run asks for AI
            # sheets, optionally repaint it so the cast matches the 3/4 style.
            # The three curated starters are never overwritten by the factory,
            # so leave them alone instead of renaming them.
            repaint = bool(
                rebuild_non_ai
                and create_rigs
                and prefer_ai is not False
                and member.name not in STARTERS
                and not rig.get("ai_generated")
            )
            if not repaint:
                reused.append(member.name)
                continue
            logger.info("Repainting %s as a ComfyUI 3/4 sheet", member.name)
        if not create_rigs:
            continue
        description = member.description or (
            f"{member.gender or 'village'} {member.age or ''} character".strip()
        )
        try:
            result = create_character(
                member.display_name or member.name.replace("_", " ").title(),
                description,
                name=member.name,
                gender=voice_bank.normalize_gender(
                    member.gender, member.display_name, description
                ),
                age=voice_bank.normalize_age(
                    member.age, description, member.display_name
                ),
                force=repaint,
                prefer_ai=prefer_ai,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not create character %s: %s", member.name, exc)
            continue
        actual = str(result.get("name") or member.name)
        if actual != member.name:
            member.name = actual
        created.append(actual)
        rows[actual] = {
            "display_name": member.display_name,
            "description": description,
            "gender": voice_bank.normalize_gender(
                member.gender, member.display_name, description
            ),
            "age": voice_bank.normalize_age(member.age, description, member.display_name),
        }

    # Re-derive the display metadata that the factory just inferred.
    for member in members:
        rig = rows.get(member.name) or {}
        voice = rig.get("voice") or {}
        if not member.description:
            member.description = str(rig.get("description", "") or "")
        if not member.gender:
            member.gender = str(rig.get("gender") or voice.get("gender") or "")
        if not member.age:
            member.age = str(rig.get("age") or voice.get("age") or "")
        if not member.display_hi:
            member.display_hi = str(rig.get("display_hi", "") or "")
    return members, created, reused


def prepare_cast(
    storyboard: Storyboard,
    *,
    create_rigs: bool = True,
    prefer_ai: bool | None = None,
    rebuild_non_ai: bool = False,
) -> dict:
    """Create rigs, normalise names and assign a distinct voice per character."""
    logger = get_logger()
    rows = _rig_rows()
    members = _collect_members(storyboard, rows)
    members, created, reused = _create_missing(
        members,
        rows,
        create_rigs=create_rigs,
        prefer_ai=prefer_ai,
        rebuild_non_ai=rebuild_non_ai,
    )
    if not members:
        return {"cast": [], "created": [], "reused": [], "voices": {}}

    aliases = _alias_map(members, rows)
    by_name = {m.name: m for m in members}

    # Rewrite scene names so the renderer and the voice profile agree.
    for scene in storyboard.scenes:
        for placement in scene.characters_on_stage:
            placement.name = _canonical(placement.name, aliases, members)
        for turn in scene.dialogue_turns:
            turn.speaker = _canonical(turn.speaker, aliases, members)

    # Pick up names the canonicaliser discovered but that were not in the cast.
    extra_names = sorted(
        {
            p.name for scene in storyboard.scenes for p in scene.characters_on_stage
        }
        | {t.speaker for scene in storyboard.scenes for t in scene.dialogue_turns}
    )
    for name in extra_names:
        if name and name not in by_name:
            display = _title(name.replace("_", " "))
            member = CastMember(name=name, display_name=display, description="village character")
            members.append(member)
            by_name[name] = member
            rows.setdefault(name, {"display_name": display})
            created.append(name)
    members.sort(key=lambda m: m.name)

    preferred: dict[str, str] = {}
    preferred_wavs: dict[str, str] = {}
    for member in members:
        voice = (rows.get(member.name) or {}).get("voice") or {}
        speaker = voice.get("xtts_speaker")
        if speaker:
            preferred[member.name] = str(speaker)
        speaker_wav = voice.get("xtts_speaker_wav")
        if speaker_wav:
            preferred_wavs[member.name] = str(speaker_wav)

    casting = voice_bank.cast_voices(
        [
            {
                "name": m.name,
                "display_name": m.display_name,
                "description": m.description,
                "gender": m.gender,
                "age": m.age,
            }
            for m in members
        ],
        use_xtts=voice_bank.xtts_available(),
        preferred_speakers=preferred,
        preferred_wavs=preferred_wavs,
    )

    for member in members:
        voice = casting[member.name]
        profile = CharacterProfile(
            display_name=member.display_name or member.name.replace("_", " ").title(),
            display_hi=member.display_hi,
            voice_en=voice.kokoro_en,
            voice_hi=voice.kokoro_hi,
            xtts_speaker=voice.speaker,
            xtts_speaker_wav=voice.speaker_wav,
            voice_engine=voice.engine,
            gender=voice.gender,
            age=voice.age,
            description=member.description,
            speed=voice.speed,
            pitch=voice.pitch,
            accent=voice.accent,
        )
        storyboard.characters[member.name] = profile
        _write_rig_voice(member, profile)

    # One-run voice picks from the dashboard/CLI win over the cast assignment,
    # but are not written into rig.json (the character keeps its stored voice
    # for future runs).
    for name, values in config.VOICE_OVERRIDES.items():
        profile = storyboard.characters.get(name)
        if profile is None:
            continue
        for key in config.VOICE_FIELDS:
            value = values.get(key)
            if value not in (None, ""):
                try:
                    setattr(profile, key, value)
                except (TypeError, ValueError):
                    pass

    storyboard.cast = [
        CastMember(
            name=m.name,
            display_name=storyboard.characters[m.name].display_name,
            display_hi=storyboard.characters[m.name].display_hi,
            description=storyboard.characters[m.name].description,
            gender=storyboard.characters[m.name].gender,
            age=storyboard.characters[m.name].age,
        )
        for m in members
    ]

    logger.info(
        "Cast ready: %s%s",
        ", ".join(
            f"{storyboard.characters[m.name].display_name} "
            f"({storyboard.characters[m.name].xtts_speaker or casting[m.name].speaker})"
            for m in members
        ),
        f" | new rigs: {', '.join(created)}" if created else "",
    )
    voices_info: dict[str, dict] = {}
    for name, casting_row in casting.items():
        profile = storyboard.characters.get(name)
        voices_info[name] = {
            "engine": (profile.voice_engine if profile else "") or casting_row.engine,
            "speaker": (profile.xtts_speaker if profile else "") or casting_row.speaker,
            "speaker_wav": (profile.xtts_speaker_wav if profile else "")
            or casting_row.speaker_wav,
            "gender": (profile.gender if profile else "") or casting_row.gender,
            "age": (profile.age if profile else "") or casting_row.age,
            "pitch": profile.pitch if profile else casting_row.pitch,
            "speed": profile.speed if profile else casting_row.speed,
            "kokoro_hi": (profile.voice_hi if profile else "") or casting_row.kokoro_hi,
            "kokoro_en": (profile.voice_en if profile else "") or casting_row.kokoro_en,
        }

    return {
        "cast": [m.model_dump() for m in storyboard.cast],
        "created": created,
        "reused": reused,
        "voices": voices_info,
    }


def _write_rig_voice(member: CastMember, profile: CharacterProfile) -> None:
    rig_path = config.CHARACTERS_DIR / member.name / "rig.json"
    if not rig_path.exists():
        return
    try:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    rig["display_name"] = profile.display_name
    if profile.display_hi:
        rig["display_hi"] = profile.display_hi
    if profile.description:
        rig["description"] = profile.description
    rig["gender"] = profile.gender
    rig["age"] = profile.age
    rig["accent"] = profile.accent
    rig["voice"] = {
        "en": profile.voice_en,
        "hi": profile.voice_hi,
        "xtts_speaker": profile.xtts_speaker,
        "xtts_speaker_wav": profile.xtts_speaker_wav,
        "engine": profile.voice_engine,
        "speed": profile.speed,
        "pitch": profile.pitch,
        "gender": profile.gender,
        "age": profile.age,
    }
    try:
        save_json(rig_path, rig)
    except OSError:
        pass
