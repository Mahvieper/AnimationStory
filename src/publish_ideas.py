"""Publishing packages for a finished film.

Given a rendered video's manifest and storyboard, this module writes the text
that goes around a YouTube upload: five different title + description sets,
more sets on demand, plus the five opening frames of the film itself as
thumbnail candidates.

The thumbnails are *real frames*, extracted at 0.0 / 0.45 / 0.9 / 1.35 / 1.8
seconds and saved untouched: the poster a viewer sees and the first second of
video are the same picture, so hovering a thumbnail hands straight off to the
film.  No headline is burnt in, because a cartoon frame that already shows the
conflict does not need text.

Text generation is Gemini-first (the same client the story writer uses) and
falls back to a small deterministic shelf, so the publish page always works on
a machine with no key and no local model.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from . import config, gemini_client
from .utils import get_logger

# The first frames of the cold open: frame 0 is the exact hover hook.
HOOK_FRAME_TIMES = (0.0, 0.45, 0.9, 1.35, 1.8)
THUMB_SIZE = (1280, 720)

SYSTEM = (
    "You are the YouTube growth editor for a Hindi family-suspense cartoon "
    "channel. You write honest, high-retention packaging: a curious title and "
    "a warm description with a question. Never promise anything the story does "
    "not contain. The thumbnail is already a frame of the film, so never write "
    "thumbnail text. Return only JSON."
)

LANGUAGE_NAMES = {"hi": "Hindi", "hinglish": "Hinglish", "en": "English"}


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------
def context_from(manifest: dict, storyboard: dict | None = None) -> dict:
    """Flatten a manifest + storyboard into the small context the model needs."""
    board = storyboard or {}
    cast = [
        row.get("display_name") or row.get("name") or ""
        for row in (manifest.get("cast") or board.get("cast") or [])
        if isinstance(row, dict)
    ]
    beats: list[str] = []
    for scene in board.get("scenes") or []:
        for line in scene.get("narration") or []:
            text = re.sub(r"\s+", " ", str(line)).strip()
            if text:
                beats.append(text)
        for turn in scene.get("dialogue_turns") or []:
            text = re.sub(r"\s+", " ", str(turn.get("text") or "")).strip()
            if text:
                beats.append(text)
    return {
        "title": str(manifest.get("title") or board.get("title") or "Untitled story"),
        "language": str(manifest.get("language") or board.get("language") or "hi"),
        "style": str(manifest.get("style") or board.get("style") or ""),
        "duration": float(manifest.get("duration") or 0),
        "scenes": int(manifest.get("scenes") or len(board.get("scenes") or []) or 0),
        "cast": [name for name in cast if name],
        "beats": beats[:18],
    }


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds or 0)))
    minutes, rest = divmod(seconds, 60)
    return f"{minutes}m {rest:02d}s" if minutes else f"{rest}s"


# ---------------------------------------------------------------------------
# Schema + parsing
# ---------------------------------------------------------------------------
def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "sets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "formula": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["title", "description"],
                },
            }
        },
        "required": ["sets"],
    }


_META_LABEL = re.compile(r"(?i)\b(?:title|description|headline|hook|tags)\s*[:\-—]")


def _clean(text: str) -> str:
    value = re.sub(r"[ \t]+", " ", str(text or "")).strip()
    value = _META_LABEL.split(value)[0].strip(" ,;:-–—\"'")
    return value


def _parse(raw: str) -> list[dict]:
    from .story_planner import _extract_json

    data = _extract_json(raw)
    rows = data.get("sets") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("model returned no sets array")
    sets: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = _clean(row.get("title"))
        description = _clean(row.get("description"))
        tags = [
            _clean(tag).lstrip("#")
            for tag in (row.get("tags") or [])
            if _clean(tag)
        ][:8]
        description = description.replace("\\n", "\n")
        if title and len(description.split()) >= 6:
            sets.append(
                {
                    "title": title[:110],
                    "description": description[:1200],
                    "formula": _clean(row.get("formula"))[:40],
                    "tags": tags,
                }
            )
    if not sets:
        raise ValueError("model returned no usable sets")
    return sets


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def _brief(context: dict) -> str:
    beats = "\n".join(f"- {line}" for line in context.get("beats") or []) or "- (no beats saved)"
    cast = ", ".join(context.get("cast") or []) or "the family"
    return (
        f"Story title: {context['title']}\n"
        f"Language: {LANGUAGE_NAMES.get(context['language'], context['language'])}\n"
        f"Length: {_fmt_duration(context.get('duration', 0))}, "
        f"{context.get('scenes') or '?'} scenes\n"
        f"Cast: {cast}\n"
        f"Tone: {context.get('style') or 'warm Indian family suspense'}\n"
        f"Story beats:\n{beats}\n"
    )


def _prompt(context: dict, count: int, exclude: list[str]) -> str:
    lang = context.get("language") or "hi"
    if lang == "en":
        language_rule = "Write the title and description in clear English."
        example = (
            'Example: {"title": "The Secret Behind the Locked Door 😱", '
            '"description": "A new bride notices one door nobody opens... What is '
            'the family hiding? Watch till the last second. 💭\\n\\n'
            '#HindiStory #FamilyDrama #Suspense", '
            '"formula": "locked door", "tags": ["family drama", "hindi story", "suspense"]}'
        )
    elif lang == "hinglish":
        language_rule = (
            "Write in natural Hinglish (Roman-script Hindi mixed with everyday English), "
            "the way Indian family channels post on YouTube."
        )
        example = (
            'Example: {"title": "Ghar Ka Band Kamra 😱 | Asli Sach", '
            '"description": "Nayi bahu ko ghar mein ek band kamra milta hai... '
            'Aakhir parivar kya chhupa raha hai? Last second tak dekhiye. 💭\\n\\n'
            '#HindiKahani #FamilyDrama #Suspense", '
            '"formula": "band kamra", "tags": ["hindi kahani", "family drama", "suspense"]}'
        )
    else:
        language_rule = (
            "Write in everyday Hindi in Devanagari script. Use household words "
            "(घर, परिवार, राज, सच, रात, रसोई), not bookish Sanskrit."
        )
        example = (
            'Example: {"title": "घर का बंद कमरा 😱 | असली सच", '
            '"description": "नई बहू को घर में एक बंद कमरा मिलता है... आखिर परिवार '
            'क्या छिपा रहा है? आखिरी सेकंड तक देखिए। 💭\\n\\n'
            '#हिंदीकहानी #फैमिलीड्रामा #सस्पेंस", '
            '"formula": "बंद कमरा", "tags": ["हिंदी कहानी", "फैमिली ड्रामा", "सस्पेंस"]}'
        )
    avoid = ""
    if exclude:
        avoid = "\nDo not repeat or lightly reword these titles:\n" + "\n".join(
            f"- {title}" for title in exclude[-18:]
        )
    return (
        f"{_brief(context)}\n"
        f"Write {count} DIFFERENT YouTube packages for this exact film. {language_rule}\n"
        "Rules for every package:\n"
        "- title: at most 60 characters, curiosity gap, honest, one emoji at most.\n"
        "- description: 2-3 short sentences that set up the story and end with a "
        "question to the viewer, then a blank line and 4-6 hashtags on the last line.\n"
        "- formula: 2-3 words naming the curiosity device the title uses "
        "(a locked door, something about to fall, a tiny hero facing a huge "
        "problem, before-and-after). Never repeat the same device twice.\n"
        "- tags: 3-6 plain search tags without '#'.\n"
        "- Do NOT write thumbnail text: the thumbnail is a frame of the film.\n"
        f"{example}\n"
        f"{avoid}\n"
        'Return only JSON: {"sets":[{"title":"","description":"",'
        '"formula":"","tags":[]}]}'
    )


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------
_FALLBACK = {
    "hi": {
        "titles": [
            "{title} 😱 | सच जो सब छिपाते हैं",
            "{title} | आखिरी 30 सेकंड में खुलासा",
            "{title} – घर का वो राज",
            "{title} | कोई झूठ बोल रहा है",
            "{title} – रात का असली सच",
            "{title} | परिवार क्या छिपा रहा है?",
        ],
        "formulas": [
            "बंद कमरा",
            "छिपा राज",
            "आखिरी सवाल",
            "रात का रहस्य",
            "कोई झूठ बोल रहा है",
            "सामने आएगा सच",
        ],
        "description": (
            "{title} — एक आम परिवार, एक छिपा हुआ राज, और एक ऐसा सवाल जिसका "
            "जवाब सब टालते हैं। {cast} की ये कहानी आपको आखिरी सेकंड तक बांधे "
            "रखेगी।\n\nआपको क्या लगता है, सच कौन छिपा रहा है? 💭\n"
            "#हिंदीकहानी #फैमिलीड्रामा #सस्पेंस #कहानी #हिंदीस्टोरी"
        ),
        "tags": ["हिंदी कहानी", "फैमिली ड्रामा", "सस्पेंस", "कहानी"],
    },
    "hinglish": {
        "titles": [
            "{title} 😱 | Sach Jo Sab Chhipate Hain",
            "{title} | Aakhri 30 Second Mein Khulasa",
            "{title} – Ghar Ka Woh Raaz",
            "{title} | Koi Jhooth Bol Raha Hai",
            "{title} – Raat Ka Asli Sach",
            "{title} | Parivar Kya Chhipa Raha Hai?",
        ],
        "formulas": [
            "band kamra",
            "chhipa raaz",
            "aakhri sawal",
            "raat ka rahasya",
            "koi jhooth bol raha hai",
            "sach samne aayega",
        ],
        "description": (
            "{title} — ek aam parivar, ek chhipa hua raaz, aur ek aisa sawal "
            "jiska jawab sab taal dete hain. {cast} ki yeh kahani aapko last "
            "second tak baandh ke rakhegi.\n\nAapko kya lagta hai, sach kaun "
            "chhipa raha hai? 💭\n"
            "#HindiKahani #FamilyDrama #Suspense #Kahani #HindiStory"
        ),
        "tags": ["hindi kahani", "family drama", "suspense", "kahani"],
    },
    "en": {
        "titles": [
            "{title} 😱 | The Truth They Hide",
            "{title} | The Twist in the Last 30 Seconds",
            "{title} – The Family Secret",
            "{title} | Someone Is Lying",
            "{title} – The Truth Comes Out at Night",
            "{title} | What Is the Family Hiding?",
        ],
        "formulas": [
            "the locked door",
            "the hidden secret",
            "the last question",
            "the night secret",
            "someone is lying",
            "the truth comes out",
        ],
        "description": (
            "{title} — an ordinary family, one hidden secret, and a question "
            "everyone avoids. This story with {cast} will keep you hooked "
            "until the last second.\n\nWho do you think is hiding the truth? 💭\n"
            "#HindiStory #FamilyDrama #Suspense #Kahani #HindiKahani"
        ),
        "tags": ["hindi story", "family drama", "suspense", "kahani"],
    },
}


def _fallback(context: dict, count: int, exclude: list[str], start: int = 0) -> list[dict]:
    shelf = _FALLBACK.get(context.get("language") or "hi") or _FALLBACK["hi"]
    title = context.get("title") or "Kahani"
    cast = ", ".join(context.get("cast") or []) or "परिवार"
    sets: list[dict] = []
    offset = start
    for i in range(max(count * 2, 10)):
        index = offset + i
        candidate = {
            "title": shelf["titles"][index % len(shelf["titles"])].format(title=title),
            "description": shelf["description"].format(title=title, cast=cast),
            "formula": shelf["formulas"][index % len(shelf["formulas"])],
            "tags": list(shelf["tags"]),
        }
        if any(candidate["title"].lower() == item.lower() for item in exclude):
            continue
        exclude = exclude + [candidate["title"]]
        sets.append(candidate)
        if len(sets) >= count:
            break
    return sets


def _chat_model(model: str | None) -> str | None:
    from .story_planner import choose_model

    if config.STORY_PROVIDER in {"auto", "gemini"} and gemini_client.available():
        return model if gemini_client.looks_like_gemini(model) else config.GEMINI_MODEL
    return choose_model(model)


# ---------------------------------------------------------------------------
# Thumbnails: real frames, never composed cards
# ---------------------------------------------------------------------------
def _frame_score(path: Path) -> float:
    """Edge energy minus exposure penalty: sharp, well-lit frames win."""
    try:
        with Image.open(path) as raw:
            grey = raw.convert("L").resize((320, 180), Image.Resampling.BILINEAR)
            edges = grey.filter(ImageFilter.FIND_EDGES)
            energy = ImageStat.Stat(edges).var[0]
            mean = ImageStat.Stat(grey).mean[0]
    except OSError:
        return 0.0
    exposure = max(0.0, 1.0 - abs(mean - 118.0) / 118.0)
    return round((max(0.0, energy) ** 0.5) * exposure, 2)


def hook_frames(
    video: Path,
    folder: Path,
    *,
    times: tuple[float, ...] = HOOK_FRAME_TIMES,
) -> list[dict]:
    """Extract the opening frames untouched; index 0 is the hover hook."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    video = Path(video)
    stamp = ""
    try:
        stat = video.stat()
        stamp = f"{stat.st_size}:{int(stat.st_mtime)}"
    except OSError:
        pass
    marker = folder / "hook_frames.json"
    if stamp:
        try:
            cached = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = {}
        if cached.get("stamp") != stamp:
            for path in folder.glob("hook_frame_*.jpg"):
                path.unlink(missing_ok=True)
            marker.write_text(json.dumps({"stamp": stamp}), encoding="utf-8")
    frames: list[dict] = []
    for index, seconds in enumerate(times):
        path = folder / f"hook_frame_{index}.jpg"
        if not path.is_file():
            try:
                subprocess.run(
                    [
                        config.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", f"{seconds:.2f}", "-i", str(video),
                        "-frames:v", "1",
                        "-vf", f"scale={THUMB_SIZE[0]}:{THUMB_SIZE[1]}",
                        "-q:v", "2", str(path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                get_logger().warning("Hook frame %s failed: %s", seconds, exc)
                continue
        if path.is_file():
            frames.append(
                {
                    "index": index,
                    "time": round(float(seconds), 2),
                    "thumb": path.as_posix(),
                    "score": _frame_score(path),
                    "exact": index == 0,
                }
            )
    return frames


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def suggest(
    context: dict,
    *,
    count: int = 5,
    exclude: list[str] | None = None,
    model: str | None = None,
) -> dict:
    """Return `count` packaging sets, LLM-first with a deterministic fallback."""
    exclude = [str(item) for item in (exclude or []) if str(item).strip()]
    note = ""
    sets: list[dict] = []
    source = "llm"
    try:
        chosen = _chat_model(model)
        if not chosen:
            raise RuntimeError("no text model available")
        from .story_planner import _chat

        raw = _chat(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": _prompt(context, count, exclude)},
            ],
            chosen,
            _schema(),
            temperature=0.9,
            num_predict=3000,
            think=False,
        )
        sets = _parse(raw)[:count]
    except Exception as exc:  # noqa: BLE001
        get_logger().warning("Publish suggestions fell back to templates: %s", exc)
        note = f"LLM unavailable: {exc}"
        source = "fallback"

    if len(sets) < count:
        start = len(exclude) + len(sets)
        sets += _fallback(context, count - len(sets), exclude + [s["title"] for s in sets], start=start)
    return {"ok": True, "sets": sets[:count], "source": source, "note": note}


# A few heuristics keep Auto pick useful without an extra model round-trip.
_POWER_HI = ("राज", "रहस्य", "सच", "खुलासा", "आखिर", "क्यों", "कौन", "छिपा", "असली")
_POWER_EN = ("secret", "truth", "hidden", "why", "who", "twist", "last", "shocking")


def _score_title(title: str, language: str) -> float:
    text = title.lower()
    power = _POWER_HI if language == "hi" else _POWER_EN
    score = 4.0
    score += 1.4 * sum(1 for word in power if word in text)
    if "?" in title:
        score += 1.0
    if "|" in title or "–" in title or "-" in title:
        score += 0.4
    words = len(re.findall(r"\S+", title))
    if 5 <= words <= 11:
        score += 1.2
    if len(title) > 70:
        score -= 2.0
    return round(score, 2)


def _score_description(text: str) -> float:
    score = 3.0
    words = len(re.findall(r"\S+", str(text)))
    if 30 <= words <= 80:
        score += 1.5
    if "?" in text:
        score += 0.8
    if "#" in text:
        score += 0.8
    if "💭" in text or "😱" in text:
        score += 0.3
    return round(score, 2)


def score_sets(sets: list[dict], language: str) -> list[dict]:
    for item in sets:
        item["score"] = {
            "title": _score_title(item.get("title", ""), language),
            "description": _score_description(item.get("description", "")),
        }
    return sets


def auto_pick(
    sets: list[dict],
    language: str,
    frames: list[dict] | None = None,
) -> dict:
    """Pick the strongest title and description, plus this film's best frame."""
    if not sets:
        return {"ok": False, "message": "Generate some suggestions first."}
    scored = score_sets(sets, language)
    title_index = max(range(len(scored)), key=lambda i: scored[i]["score"]["title"])
    desc_index = max(range(len(scored)), key=lambda i: scored[i]["score"]["description"])
    frame_index = 0
    if frames:
        # Frame 0 is the exact hover match, so another frame has to be clearly
        # sharper (15%+) before it is allowed to break the hand-off.
        best_index = max(
            range(len(frames)), key=lambda i: float(frames[i].get("score") or 0)
        )
        base = next((f for f in frames if f.get("index") == 0), frames[0])
        base_score = float(base.get("score") or 0)
        best_score = float(frames[best_index].get("score") or 0)
        frame_index = best_index if best_score > base_score * 1.15 else 0
    best = scored[title_index]
    return {
        "ok": True,
        "title_index": title_index,
        "description_index": desc_index,
        "thumbnail_index": frame_index,
        "title": best["title"],
        "description": scored[desc_index]["description"],
        "frames": frames or [],
        "scores": scored,
    }
