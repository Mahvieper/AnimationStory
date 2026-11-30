"""Create new layered puppets from a name + short description.

The pipeline's characters are data: one ``CharacterSpec`` renders body, head,
eyes, mouths and arms into a folder, plus a ``rig.json``.  This module maps a
plain description ("plump merchant, red turban, curled moustache") onto the
traits the renderer already understands, then reuses ``build_character`` so new
characters match the three starters exactly.

It is deliberately conservative:

* only the existing male village silhouette + a bare-headed "bun" style,
* palettes, turban/beard styles, age, extras and voices vary,
* the three starter rigs are never overwritten,
* descriptions are matched locally (English / Roman Hindi / Devanagari
  keywords) - no model call, no download.

CLI
---
    python -m src.character_factory --list
    python -m src.character_factory --count 2
    python -m src.character_factory --count 2 \
        --desc "plump merchant, red turban, curled moustache" \
        --desc "kind woman, green kurta, bun and bindi"
    python -m src.character_factory --name "Vikram" \
        --desc "young farmer, mustard kurta, blue turban"
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .art import shade
from .asset_generator import CharacterSpec, build_character
from .utils import get_logger, save_json

STARTERS = {"elder_man", "villager_ramu", "villager_shyam"}

EN_MALE = [
    "am_adam", "am_michael", "am_onyx", "am_echo", "am_eric",
    "am_fenrir", "am_liam", "am_puck", "am_santa",
]
EN_FEMALE = [
    "af_heart", "af_bella", "af_sarah", "af_nicole", "af_kore",
    "af_aoede", "af_sky", "bf_emma", "bf_isabella",
]
# Kokoro v1.0 ships exactly two Hindi voices per gender.
HI_MALE = ["hm_omega", "hm_psi"]
HI_FEMALE = ["hf_alpha", "hf_beta"]

PALETTES = {
    "orange": ("#E07A2E", "#A95018"),
    "red": ("#B03A48", "#7A2330"),
    "maroon": ("#8B3A2E", "#5E2418"),
    "blue": ("#3B5BA5", "#253C73"),
    "green": ("#4A7C59", "#2E5539"),
    "yellow": ("#D9A93D", "#A87D22"),
    "mustard": ("#C9971F", "#8F6A14"),
    "gold": ("#C9A227", "#967715"),
    "purple": ("#7B4FA0", "#533070"),
    "pink": ("#D77A8C", "#A24E60"),
    "cream": ("#E3E0D5", "#BDB9AC"),
    "grey": ("#8A8F98", "#5D626B"),
}
KURTA_KEYS = ["mustard", "green", "orange", "red", "blue", "cream", "purple", "maroon", "yellow", "pink"]
TURBAN_KEYS = ["orange", "green", "blue", "red", "purple", "gold", "maroon"]
DHOTIS = {
    "cream": ("#F4E6C8", "#CBB88F"),
    "white": ("#FBF7EC", "#D9CFBB"),
    "sand": ("#E8D5B0", "#BFA57C"),
    "grey": ("#E4E2DC", "#BEBBB2"),
}
DHOTI_KEYS = ["cream", "white", "sand", "grey"]
SASHES = ["#8B3A2E", "#7A2E2E", "#C9A227", "#2F5D3A", "#5A3A6B", "#B03A48"]
ACCENTS = ["#E8A33D", "#4FB3A9", "#7FA7E8", "#E4695F", "#9B8CF0", "#67C48A", "#F2C14E"]
SKINS = ["#C68642", "#B97843", "#8D5524", "#A96B3D", "#D29B6A", "#7A4A28", "#E0AC7E"]

COLOUR_WORDS = {
    "saffron": "orange", "kesari": "orange", "केसरिया": "orange", "orange": "orange",
    "red": "red", "lal": "red", "लाल": "red",
    "maroon": "maroon", "brown": "maroon", "मैरून": "maroon",
    "blue": "blue", "neela": "blue", "nila": "blue", "नीला": "blue",
    "green": "green", "hara": "green", "हरा": "green",
    "yellow": "yellow", "peela": "yellow", "pila": "yellow", "पीला": "yellow",
    "mustard": "mustard", "सरसों": "mustard",
    "gold": "gold", "golden": "gold", "सुनहरा": "gold",
    "purple": "purple", "violet": "purple", "बैंगनी": "purple",
    "pink": "pink", "गुलाबी": "pink",
    "cream": "cream", "white": "cream", "safed": "cream", "सफ़ेद": "cream", "सफेद": "cream",
    "grey": "grey", "gray": "grey",
}


@dataclass(frozen=True)
class Role:
    keys: tuple[str, ...]
    display: str
    display_hi: str = ""
    age: str = "young"
    beard: str = "none"
    turban: str = "ramu"
    gender: str = "male"
    build: float = 1.0
    speed: float = 1.0
    pitch: float = 1.0
    sash: str | None = None
    extras: tuple[tuple[str, str], ...] = field(default_factory=tuple)


ROLES: list[Role] = [
    Role(("grandmother", "old woman", "दादी", "बुढ़िया"), "Grandmother", "दादी",
         age="elder", beard="none", turban="bun", gender="female", pitch=1.08,
         extras=(("bindi", "#B03A48"), ("shawl", "#F7EEDB"), ("shawl_dark", "#D8C7A8"))),
    Role(("woman", "lady", "girl", "maa", "mother", "औरत", "माँ", "लड़की", "देवी"),
         "Woman", "औरत", beard="none", turban="bun", gender="female", pitch=1.14,
         extras=(("bindi", "#B03A48"),)),
    Role(("boy", "child", "kid", "ladka", "लड़का", "बच्चा"), "Boy", "लड़का",
         build=0.86, speed=1.08, pitch=1.2),
    Role(("elder", "old man", "baba", "बाबा", "बूढ़ा", "बुज़ुर्ग", "grandfather", "sage"),
         "Elder", "बाबा", age="elder", beard="elder", turban="elder", speed=0.90, pitch=0.95,
         extras=(("shawl", "#F7EEDB"), ("shawl_dark", "#D8C7A8"))),
    Role(("merchant", "trader", "shopkeeper", "seth", "व्यापारी", "सेठ"), "Merchant", "व्यापारी",
         age="middle", beard="moustache", build=1.12, speed=0.98, pitch=0.96,
         sash="#C9A227"),
    Role(("farmer", "kisan", "किसान", "peasant"), "Farmer", "किसान",
         beard="moustache", speed=1.02, pitch=1.0),
    Role(("potter", "kumhar", "कुम्हार", "craftsman"), "Potter", "कुम्हार",
         age="middle", beard="moustache", speed=0.98, pitch=0.98,
         extras=(("shawl", "#E8DCC5"), ("shawl_dark", "#C2B49A"))),
    Role(("teacher", "guru", "pandit", "master", "गुरु", "पंडित"), "Teacher", "गुरु",
         age="middle", beard="moustache", turban="elder", speed=0.96, pitch=0.97),
    Role(("guard", "soldier", "sepoy", "सिपाही"), "Guard", "सिपाही",
         beard="moustache", turban="shyam", speed=1.0, pitch=0.94, sash="#8B3A2E"),
    Role(("dancer", "singer", "नर्तक"), "Dancer", "नर्तक", turban="bun", gender="female",
         pitch=1.12, extras=(("bindi", "#B03A48"),)),
]

ARCHETYPES = [
    ("Elder", "wise elder with a white beard and a saffron turban"),
    ("Farmer", "young farmer in a mustard kurta and green turban"),
    ("Merchant", "plump merchant in a maroon kurta, gold sash and curled moustache"),
    ("Potter", "patient potter with a grey moustache and cream shawl"),
    ("Boy", "curious boy in a blue kurta, no beard"),
    ("Woman", "kind woman in a red kurta with a bun and bindi"),
]


# ---------------------------------------------------------------------------
# Description -> traits
# ---------------------------------------------------------------------------
def _find_role(low: str) -> Role:
    """Pick the most specific role mentioned in the text.

    A description can name several things ("plump old woman, merchant,
    red kurta"); the longest matching keyword is the most specific one, so
    "merchant" wins over "old woman".
    """
    best: Role | None = None
    best_len = 0
    for role in ROLES:
        for key in role.keys:
            if len(key) <= best_len:
                continue
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", low):
                best = role
                best_len = len(key)
    return best or Role((), "Villager")


def _colour_mentions(low: str) -> tuple[str | None, str | None, str | None]:
    """Return (turban, kurta, dhoti) colour keys found in the text."""
    turban = kurta = dhoti = None
    unbound: list[str] = []
    skip_after = {"sash", "beard", "moustache", "mustache", "hair", "shoe", "shoes",
                  "दाढ़ी", "मूँछ", "बाल", "जूते"}
    for word, key in COLOUR_WORDS.items():
        for match in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)\s*(\w+)?", low):
            nxt = (match.group(1) or "").lower()
            if nxt in ("turban", "pagdi", "पगड़ी"):
                turban = turban or key
            elif nxt in ("kurta", "kurti", "shirt", "कुर्ता", "कुरता"):
                kurta = kurta or key
            elif nxt in ("dhoti", "pajama", "पायजामा", "धोती"):
                dhoti = dhoti or key
            elif nxt in skip_after:
                continue
            else:
                unbound.append(key)
    for key in unbound:
        if kurta is None:
            kurta = key
        elif turban is None:
            turban = key
        elif dhoti is None and key in DHOTI_KEYS:
            dhoti = key
    return turban, kurta, dhoti


def _lighten(hex_colour: str, factor: float = 1.28) -> str:
    return shade(hex_colour, factor)


def _voice_pick(gender: str, used: dict[str, int], language: str) -> tuple[str, int]:
    pool = (EN_FEMALE if gender == "female" else EN_MALE) if language == "en" else (
        HI_FEMALE if gender == "female" else HI_MALE
    )
    ranked = sorted(pool, key=lambda v: (used.get(v, 0), pool.index(v)))
    choice = ranked[0]
    return choice, used.get(choice, 0)


def _display_hi(display_name: str, role: "Role") -> str:
    """Hindi name for dialogue: role word for generic names, else as written."""
    raw = str(display_name).strip()
    if raw.lower() == role.display.strip().lower():
        return role.display_hi
    if re.search(r"[\u0900-\u097F]", raw):
        return raw
    return ""


def make_spec(
    display_name: str,
    description: str = "",
    *,
    name: str | None = None,
    seed: str | None = None,
    used_en: dict[str, int] | None = None,
    used_hi: dict[str, int] | None = None,
    gender_hint: str | None = None,
    age_hint: str | None = None,
) -> CharacterSpec:
    """Turn a short description into a full, renderable CharacterSpec."""
    low = f" {str(display_name).lower()} {str(description).lower()} "
    role = _find_role(low)
    rng = random.Random(seed or f"{display_name}:{description}")
    used_en = used_en if used_en is not None else {}
    used_hi = used_hi if used_hi is not None else {}

    gender = gender_hint if gender_hint in {"male", "female"} else role.gender
    elder = age_hint == "elder" or role.age == "elder" or bool(
        re.search(
            r"(?<!\w)(elder|elderly|old|aged|white[- ]?hair(?:ed)?|"
            r"gr[ae]y[- ]?hair(?:ed)?|बूढ़ा|बूढ़ी|बुढ़िया|बुज़ुर्ग|"
            r"सफ़ेद बाल|सफेद बाल)(?!\w)",
            low,
        )
    )
    young = age_hint == "young" or bool(
        re.search(r"(?<!\w)(young|boy|youth|लड़का|जवान)(?!\w)", low)
    )
    if age_hint in {"child", "young", "middle", "elder"}:
        age = age_hint
        # A story often labels a character "middle" but describes an elderly
        # woman with white hair; trust the more specific visual text.
        if age == "middle" and elder:
            age = "elder"
    else:
        age = "elder" if elder else ("young" if young or role.age == "young" else role.age)

    turban_key = None
    kurta_key = None
    dhoti_key = None
    explicit_turban, explicit_kurta, explicit_dhoti = _colour_mentions(low)
    turban_key = explicit_turban or rng.choice(TURBAN_KEYS)
    kurta_key = explicit_kurta or rng.choice(KURTA_KEYS)
    if turban_key == kurta_key:
        kurta_key = next(k for k in KURTA_KEYS if k != turban_key)
    dhoti_key = explicit_dhoti if explicit_dhoti in DHOTIS else rng.choice(DHOTI_KEYS)

    turban_style = role.turban
    if role.turban == "bun" and explicit_turban:
        turban_style = "ramu"  # a described turban wins over bare hair
    if gender_hint == "female":
        turban_style = "bun"
    elif gender_hint == "male" and role.gender == "female":
        turban_style = "elder" if age == "elder" else "ramu"
    if age == "child" and not re.search(
        r"(?<!\w)(turban|pagdi|topi|पगड़ी|टोपी)(?!\w)", low
    ):
        # Children get bare hair by default; a turban is only worn when the
        # story actually asks for one.
        turban_style = "long"

    beard_style = role.beard
    if gender == "female":
        beard_style = "none"
    if age == "elder" and gender == "male" and not re.search(r"(clean|shaven|no beard)", low):
        beard_style = "elder"
    if re.search(r"(?<!\w)(clean shaven|clean-shaven|no beard|बिना दाढ़ी)(?!\w)", low):
        beard_style = "none"
    if re.search(r"(?<!\w)(moustache|mustache|मूँछ|मूंछ)(?!\w)", low):
        beard_style = "moustache"
    if (
        gender == "male"
        and beard_style == "none"
        and age in {"middle", "elder"}
        and not re.search(r"(?<!\w)(clean shaven|clean-shaven|no beard|बिना दाढ़ी)(?!\w)", low)
    ):
        beard_style = "moustache" if age == "middle" else "elder"

    if age == "child":
        # A shrunken adult reads as an adult: children get no facial hair (the
        # bigger head is applied when the layers are built).
        beard_style = "none"

    hair = "#EDEDED" if age == "elder" else rng.choice(["#1B120C", "#24160F", "#2E1A10"])
    beard = hair if beard_style != "none" else hair
    if beard_style == "elder":
        beard = "#F4F1EA"

    skin = rng.choice(SKINS)
    turban, turban_dark = PALETTES[turban_key]
    kurta, kurta_dark = PALETTES[kurta_key]
    dhoti, dhoti_dark = DHOTIS[dhoti_key]
    sash = role.sash or rng.choice(SASHES)
    accent = rng.choice(ACCENTS)

    # Women wear sarees.  The colour named in the description becomes the
    # saree; a contrasting palette supplies the blouse.  kurta/dhoti stay
    # populated so every older consumer still sees sensible colours.
    outfit = "kurta"
    saree = saree_dark = blouse = blouse_dark = pallu = ""
    hair_style = ""
    if gender == "female":
        outfit = "lehenga" if age == "child" else "saree"
        saree, saree_dark = PALETTES[kurta_key]
        blouse_key = rng.choice(
            [k for k in ("pink", "cream", "blue", "red", "yellow", "purple") if k != kurta_key]
        )
        blouse, blouse_dark = PALETTES[blouse_key]
        kurta, kurta_dark = blouse, blouse_dark
        dhoti, dhoti_dark = saree, saree_dark
        pallu = sash
        hair_style = "bun" if age == "elder" else "long"
        turban_style = hair_style

    extras = dict(role.extras)
    if gender == "female":
        extras.pop("tilak", None)
        extras.setdefault("bindi", "#B03A48")
    else:
        extras.pop("bindi", None)
        # A cream shawl on a young or middle-aged man reads as a bib.  Keep it
        # only for elders, or when the story actually asks for a shawl.
        if age != "elder" and not re.search(
            r"(?<!\w)(shawl|stole|chadar|शॉल|दुपट्टा|चादर)(?!\w)", low
        ):
            extras.pop("shawl", None)
            extras.pop("shawl_dark", None)
    if beard_style == "elder":
        extras.setdefault("shawl", "#F7EEDB")
        extras.setdefault("shawl_dark", "#D8C7A8")
    if age == "child":
        extras.pop("bindi", None)
        extras.pop("shawl", None)
        extras.pop("shawl_dark", None)

    voice_en, en_reuse = _voice_pick(gender, used_en, "en")
    voice_hi, hi_reuse = _voice_pick(gender, used_hi, "hi")
    used_en[voice_en] = used_en.get(voice_en, 0) + 1
    used_hi[voice_hi] = used_hi.get(voice_hi, 0) + 1

    base_pitch = role.pitch if role.gender == gender else 1.0
    pitch = base_pitch + min(0.20, 0.055 * hi_reuse)
    speed = role.speed

    return CharacterSpec(
        name=name or _slugify(display_name) or "villager",
        display_name=display_name,
        # A user-chosen proper name stays as written; a generic role label gets
        # the Hindi word so Hindi fallback dialogue reads naturally.
        display_hi=_display_hi(display_name, role),
        skin=skin,
        skin_shadow=shade(skin, 0.72),
        hair=hair,
        beard=beard,
        turban=turban,
        turban_dark=turban_dark,
        kurta=kurta,
        kurta_dark=kurta_dark,
        dhoti=dhoti,
        dhoti_dark=dhoti_dark,
        sash=sash,
        shoe="#4A2E1A",
        lip="#A34A4A" if gender == "female" else "#7A3A34",
        eye="#2E1B0E",
        accent=accent,
        beard_style=beard_style,
        turban_style=turban_style,
        age=age,
        gender=gender,
        build=role.build,
        voice_en=voice_en,
        voice_hi=voice_hi,
        speed=speed,
        pitch=round(min(1.32, pitch), 3),
        extras=extras,
        outfit=outfit,
        saree=saree,
        saree_dark=saree_dark,
        blouse=blouse,
        blouse_dark=blouse_dark,
        pallu=pallu,
        hair_style=hair_style,
        jewelry="gold" if gender == "female" else "",
    )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text).strip().lower()).strip("_")
    return slug[:40]


def _unique_name(display_name: str, taken: set[str]) -> str:
    base = _slugify(display_name) or "character"
    if base not in STARTERS and base not in taken:
        return base
    index = 2
    while f"{base}_{index}" in taken or f"{base}_{index}" in STARTERS:
        index += 1
    return f"{base}_{index}"


# ---------------------------------------------------------------------------
# Existing / generated characters
# ---------------------------------------------------------------------------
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
        rows[folder.name] = {
            "name": folder.name,
            "display_name": rig.get("display_name", folder.name.replace("_", " ").title()),
            "description": str(rig.get("description", "") or ""),
            "custom": bool(rig.get("custom", False)),
            "voice_en": (rig.get("voice") or {}).get("en", ""),
            "voice_hi": (rig.get("voice") or {}).get("hi", ""),
        }
    return rows


def list_characters() -> list[dict]:
    return list(_rig_rows().values())


def _backup_rig(out_dir: Path, name: str) -> Path | None:
    """Copy a hand-drawn rig out of harm's way before an AI repaint."""
    if not (out_dir / "rig.json").is_file():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = config.OUTPUT_DIR / "character_backups" / f"{name}-{stamp}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, dest)
        get_logger().info("Backed up %s rig to %s", name, dest)
        return dest
    except OSError as exc:
        get_logger().warning("Could not back up %s rig: %s", name, exc)
        return None


def create_character(
    display_name: str,
    description: str = "",
    *,
    name: str | None = None,
    force: bool = False,
    used_en: dict[str, int] | None = None,
    used_hi: dict[str, int] | None = None,
    gender: str | None = None,
    age: str | None = None,
    prefer_ai: bool | None = None,
    ai_sheet: Path | None = None,
    ai_allow_any: bool = False,
    ai_init_image: bool = False,
    ai_strict: bool = False,
) -> dict:
    """Render one new rig (or regenerate an existing custom one)."""
    config.ensure_directories()
    rows = _rig_rows()
    taken = set(rows) | STARTERS
    requested = _slugify(name or display_name) or "character"
    if requested in STARTERS:
        requested = _unique_name(display_name, taken)
    ours = rows.get(requested)
    if ours and not ours["custom"]:
        requested = _unique_name(display_name, taken)
        ours = None

    description_changed = bool(
        ours and ours["description"].strip().lower() != description.strip().lower()
    )

    if used_en is None or used_hi is None:
        used_en = {}
        used_hi = {}
        for row in rows.values():
            if row["voice_en"]:
                used_en[row["voice_en"]] = used_en.get(row["voice_en"], 0) + 1
            if row["voice_hi"]:
                used_hi[row["voice_hi"]] = used_hi.get(row["voice_hi"], 0) + 1

    spec = make_spec(
        display_name,
        description,
        name=requested,
        used_en=used_en,
        used_hi=used_hi,
        gender_hint=gender,
        age_hint=age,
    )
    out_dir = config.CHARACTERS_DIR / requested
    want_ai = bool(prefer_ai) or bool(ai_sheet) or (prefer_ai is None and config.AI_CHARACTERS)
    if want_ai and (force or description_changed) and ours and not ours.get("ai_generated"):
        _backup_rig(out_dir, requested)
    rig_path = None
    if want_ai:
        try:
            from .comfy_characters import create_ai_character

            rig_path = create_ai_character(
                spec,
                out_dir,
                description,
                force=force or description_changed,
                sheet=ai_sheet,
                allow_any=ai_allow_any,
                use_init_image=ai_init_image,
            )
        except Exception as exc:  # noqa: BLE001
            if ai_strict:
                raise
            get_logger().warning(
                "AI rig unavailable for %s (%s); drawing the fallback", spec.name, exc
            )
            rig_path = None
    if rig_path is None:
        rig_path = build_character(spec, out_dir, force=force or description_changed)

    rig = json.loads(Path(rig_path).read_text(encoding="utf-8"))
    rig["description"] = description.strip()
    rig["custom"] = True
    rig["gender"] = spec.gender
    rig["age"] = spec.age
    rig["traits"] = {
        "age": spec.age,
        "beard": spec.beard_style,
        "turban": spec.turban_style,
        "voice": spec.voice_en,
        "voice_hi": spec.voice_hi,
        "pitch": spec.pitch,
    }
    save_json(Path(rig_path), rig)
    get_logger().info(
        "Character ready: %s (%s) -> %s", spec.display_name, spec.name, out_dir.name
    )
    return {
        "name": spec.name,
        "display_name": spec.display_name,
        "description": rig["description"],
        "path": str(out_dir),
        "voice_en": spec.voice_en,
        "voice_hi": spec.voice_hi,
        "pitch": spec.pitch,
        "ai": bool(rig.get("ai_generated")),
    }


def auto_cast(
    count: int = 3,
    descriptions: list[str] | None = None,
    *,
    force: bool = False,
    prefer_ai: bool | None = None,
    ai_strict: bool = False,
) -> list[dict]:
    """Create ``count`` characters, reusing identical descriptions."""
    config.ensure_directories()
    descriptions = [str(d).strip() for d in (descriptions or []) if str(d).strip()]
    count = max(1, min(8, int(count or len(descriptions) or 1)))
    rows = _rig_rows()
    by_description = {
        row["description"].strip().lower(): row
        for row in rows.values()
        if row["custom"] and row["description"].strip()
    }

    used_en: dict[str, int] = {}
    used_hi: dict[str, int] = {}
    for row in rows.values():
        if row["voice_en"]:
            used_en[row["voice_en"]] = used_en.get(row["voice_en"], 0) + 1
        if row["voice_hi"]:
            used_hi[row["voice_hi"]] = used_hi.get(row["voice_hi"], 0) + 1

    taken = set(rows) | STARTERS
    display_taken = {row["display_name"].strip().lower() for row in rows.values()}
    created: list[dict] = []

    for index in range(count):
        fallback_display, fallback_desc = ARCHETYPES[index % len(ARCHETYPES)]
        description = descriptions[index] if index < len(descriptions) else fallback_desc
        key = description.strip().lower()
        if not force and key in by_description:
            existing = by_description[key]
            created.append(
                {
                    "name": existing["name"],
                    "display_name": existing["display_name"],
                    "description": existing["description"],
                    "path": str(config.CHARACTERS_DIR / existing["name"]),
                    "voice_en": existing["voice_en"],
                    "voice_hi": existing["voice_hi"],
                    "reused": True,
                }
            )
            continue

        role = _find_role(f" {description.lower()} ")
        display = role.display if role.keys else fallback_display
        if display.strip().lower() in display_taken:
            suffix = 2
            while f"{display} {suffix}".strip().lower() in display_taken:
                suffix += 1
            display = f"{display} {suffix}"

        name = _unique_name(display, taken)
        result = create_character(
            display,
            description,
            name=name,
            force=force,
            used_en=used_en,
            used_hi=used_hi,
            prefer_ai=prefer_ai,
            ai_strict=ai_strict,
        )
        taken.add(result["name"])
        display_taken.add(result["display_name"].strip().lower())
        by_description[key] = {
            "name": result["name"],
            "display_name": result["display_name"],
            "description": result["description"],
            "custom": True,
        }
        created.append(result)
    return created


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create layered village characters")
    parser.add_argument("--name", help="explicit name for a single character")
    parser.add_argument("--display", help="display name (defaults to the name)")
    parser.add_argument("--desc", action="append", default=[], help="description (repeatable)")
    parser.add_argument("--count", type=int, default=0, help="how many to auto-cast")
    parser.add_argument("--force", action="store_true", help="regenerate existing rigs")
    parser.add_argument("--list", action="store_true", help="list installed characters")
    parser.add_argument(
        "--ai",
        action="store_true",
        help="paint the character with the local ComfyUI model (needs Flux.2)",
    )
    parser.add_argument(
        "--ai-strict",
        action="store_true",
        help="fail instead of falling back to the drawn rig when the AI sheet is unusable",
    )
    args = parser.parse_args(argv)

    if args.list:
        for row in list_characters():
            flag = "custom" if row["custom"] else "starter"
            desc = f" - {row['description']}" if row["description"] else ""
            print(f"{row['name']:24} {row['display_name']:16} {flag:8}{desc}")
        return 0

    if args.name:
        result = create_character(
            args.display or args.name,
            " ".join(args.desc),
            name=args.name,
            force=args.force,
            prefer_ai=True if args.ai else None,
            ai_strict=args.ai_strict,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    created = auto_cast(
        args.count or len(args.desc) or 1,
        args.desc,
        force=args.force,
        prefer_ai=True if args.ai else None,
        ai_strict=args.ai_strict,
    )
    print(json.dumps(created, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
