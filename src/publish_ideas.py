"""Publishing packages for a finished film.

Given a rendered video's manifest and storyboard, this module writes the text
that goes around a YouTube upload: five different title + description +
thumbnail-headline sets, more sets on demand, and a composed 1280x720
thumbnail preview for each set.

Text generation is Gemini-first (the same client the story writer uses) and
falls back to a small deterministic shelf, so the publish page always works on
a machine with no key and no local model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from . import config, gemini_client
from .text_shaper import _text_mask, font_for, wrap_text
from .utils import get_logger

THUMB_SIZE = (1280, 720)

# Distinct accent colours keep five previews from looking like the same card.
_ACCENTS = [
    (245, 194, 107),
    (79, 179, 169),
    (228, 105, 95),
    (155, 140, 240),
    (103, 196, 138),
]

SYSTEM = (
    "You are the YouTube growth editor for a Hindi family-suspense cartoon "
    "channel. You write honest, high-retention packaging: a curious title, a "
    "warm description with a question, and a thumbnail headline that reads at "
    "a glance on a phone. Never promise anything the story does not contain. "
    "Return only JSON."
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
                        "thumbnail_headline": {"type": "string"},
                        "hook": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["title", "description", "thumbnail_headline", "hook"],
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
        headline = _clean(row.get("thumbnail_headline"))
        hook = _clean(row.get("hook"))
        tags = [
            _clean(tag).lstrip("#")
            for tag in (row.get("tags") or [])
            if _clean(tag)
        ][:8]
        description = description.replace("\\n", "\n")
        if title and len(description.split()) >= 6 and headline:
            sets.append(
                {
                    "title": title[:110],
                    "description": description[:1200],
                    "thumbnail_headline": headline[:42],
                    "hook": hook[:60],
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
        language_rule = "Write the title, description, headline and hook in clear English."
        example = (
            'Example: {"title": "The Secret Behind the Locked Door 😱", '
            '"description": "A new bride notices one door nobody opens... What is '
            'the family hiding? Watch till the last second. 💭\\n\\n'
            '#HindiStory #FamilyDrama #Suspense", '
            '"thumbnail_headline": "THE LOCKED DOOR", "hook": "The truth is inside", '
            '"tags": ["family drama", "hindi story", "suspense"]}'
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
            '"thumbnail_headline": "GHAR KA RAJ", "hook": "Sab jhoot bol rahe hain", '
            '"tags": ["hindi kahani", "family drama", "suspense"]}'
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
            '"thumbnail_headline": "घर का राज", "hook": "सब झूठ बोल रहे हैं", '
            '"tags": ["हिंदी कहानी", "फैमिली ड्रामा", "सस्पेंस"]}'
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
        "- thumbnail_headline: 2-4 punchy words, at most 24 characters, readable "
        "in under a second. No hashtags, no quotes.\n"
        "- hook: 3-6 words that sit small under the headline, creating a question.\n"
        "- tags: 3-6 plain search tags without '#'.\n"
        f"{example}\n"
        f"{avoid}\n"
        'Return only JSON: {"sets":[{"title":"","description":"",'
        '"thumbnail_headline":"","hook":"","tags":[]}]}'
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
        "headlines": [
            "घर का राज",
            "सच क्या है?",
            "आखिरी सच",
            "कोई झूठ बोल रहा है",
            "रात का रहस्य",
            "सामने आएगा सच",
        ],
        "hooks": [
            "आखिरी सेकंड तक देखिए",
            "परिवार क्या छिपा रहा है?",
            "सच सबके सामने आएगा",
            "ये राज किसने छिपाया?",
            "आप सोच भी नहीं सकते",
            "जवाब आखिर में मिलेगा",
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
        "headlines": [
            "Ghar Ka Raaz",
            "Sach Kya Hai?",
            "Aakhri Sach",
            "Koi Jhooth Bol Raha Hai",
            "Raat Ka Rahasya",
            "Sach Samne Aayega",
        ],
        "hooks": [
            "Last second tak dekhiye",
            "Parivar kya chhipa raha hai?",
            "Sach sabke samne aayega",
            "Yeh raaz kisne chhipaya?",
            "Aap soch bhi nahi sakte",
            "Jawab aakhir mein milega",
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
        "headlines": [
            "THE FAMILY SECRET",
            "WHAT IS THE TRUTH?",
            "THE LAST TRUTH",
            "SOMEONE IS LYING",
            "THE NIGHT SECRET",
            "THE TRUTH COMES OUT",
        ],
        "hooks": [
            "Watch till the last second",
            "What are they hiding?",
            "The truth will shock you",
            "Who hid this secret?",
            "You will not expect this",
            "The answer comes at the end",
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
            "thumbnail_headline": shelf["headlines"][index % len(shelf["headlines"])],
            "hook": shelf["hooks"][index % len(shelf["hooks"])],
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
# Thumbnails
# ---------------------------------------------------------------------------
def _cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = size
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, int(math.ceil(image.width * scale))), max(1, int(math.ceil(image.height * scale)))),
        Image.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _text_layer(
    text: str,
    size: int,
    color: tuple[int, int, int, int],
    *,
    outline_px: int = 4,
    outline: tuple[int, int, int, int] = (10, 8, 4, 210),
) -> Image.Image | None:
    mask, _baseline, _pad = _text_mask(text, str(font_for(text)), int(size))
    box = mask.getbbox()
    if not box:
        return None
    mask = mask.crop(box)
    layer = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    if outline_px > 0:
        rim = mask.filter(ImageFilter.MaxFilter(outline_px * 2 + 1))
        rim_layer = Image.new("RGBA", mask.size, outline)
        rim_layer.putalpha(rim.point(lambda value: int(value * (outline[3] / 255))))
        layer = Image.alpha_composite(layer, rim_layer)
    fill = Image.new("RGBA", mask.size, color)
    fill.putalpha(mask)
    return Image.alpha_composite(layer, fill)


def _fit_headline(text: str, max_width: int, max_lines: int = 3) -> tuple[list[str], int]:
    font = str(font_for(text))
    for size in range(104, 40, -4):
        lines = wrap_text(text, font, size, max_width)
        if len(lines) <= max_lines and all(
            wrap_text(line, font, size, max_width) == [line] for line in lines
        ):
            return lines, size
    return wrap_text(text, font, 44, max_width)[:max_lines], 44


def render_thumbnail(
    base: Path | None,
    out_path: Path,
    headline: str,
    hook: str,
    *,
    language: str = "hi",
    badge: str | None = None,
    variant: int = 0,
) -> Path:
    """Compose a 1280x720 thumbnail preview: art plate + readable headline."""
    width, height = THUMB_SIZE
    if base and Path(base).is_file():
        try:
            with Image.open(base) as raw:
                zoom = 1.0 + (variant % 5) * 0.045
                work = _cover(
                    raw.convert("RGB"),
                    (int(width * zoom), int(height * zoom)),
                ).convert("RGBA")
                left = int(max(0, work.width - width) * 0.72)
                top = int(max(0, work.height - height) * 0.40)
                plate = work.crop((left, top, left + width, top + height))
        except OSError:
            plate = Image.new("RGBA", THUMB_SIZE, (20, 24, 34, 255))
    else:
        plate = Image.new("RGBA", THUMB_SIZE, (18, 22, 32, 255))

    # Darken the frame and add a left-side wash so the text always reads.
    shade = Image.new("RGBA", THUMB_SIZE, (6, 9, 15, 120))
    plate = Image.alpha_composite(plate, shade)
    gradient = Image.linear_gradient("L").rotate(90, expand=True).resize((width, height))
    wash = Image.new("RGBA", THUMB_SIZE, (7, 11, 18, 255))
    wash.putalpha(gradient.point(lambda value: int(value * 0.84)))
    plate = Image.alpha_composite(plate, wash)

    draw = ImageDraw.Draw(plate)
    accent = _ACCENTS[variant % len(_ACCENTS)]
    draw.rectangle((64, 92, 70, 628), fill=(*accent, 255))

    # Small channel badge at the top left.
    label = badge or ("हिंदी कहानी" if language == "hi" else "HINDI STORY")
    label_layer = _text_layer(label, 26, (24, 20, 12, 255), outline_px=0)
    if label_layer is not None:
        pad = 14
        chip_w = label_layer.width + pad * 2
        chip_h = label_layer.height + pad
        chip = Image.new("RGBA", (chip_w, chip_h), (0, 0, 0, 0))
        ImageDraw.Draw(chip).rounded_rectangle(
            (0, 0, chip_w - 1, chip_h - 1), radius=chip_h // 2, fill=(*accent, 245)
        )
        plate.alpha_composite(chip, (92, 116))
        plate.alpha_composite(label_layer, (92 + pad, 116 + pad // 2))

    lines, size = _fit_headline(headline or "कहानी", 760)
    y = 196
    for line in lines:
        layer = _text_layer(line, size, (255, 255, 255, 255), outline_px=5)
        if layer is None:
            y += int(size * 1.1)
            continue
        plate.alpha_composite(layer, (94, y))
        y += layer.height + int(size * 0.10)

    if hook:
        hook_layer = _text_layer(hook, 34, (*accent, 255), outline_px=3)
        if hook_layer is not None:
            plate.alpha_composite(hook_layer, (96, min(y + 14, height - hook_layer.height - 54)))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plate.convert("RGB").save(out_path, "JPEG", quality=90, optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _thumb_slug(headline: str, hook: str, variant: int = 0) -> str:
    digest = hashlib.sha1(f"{headline}|{hook}|{variant}".encode("utf-8")).hexdigest()[:10]
    return f"thumb_{digest}"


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


def build_thumbnails(
    sets: list[dict],
    base: Path | None,
    folder: Path,
    *,
    language: str = "hi",
    start_index: int = 0,
) -> list[dict]:
    """Render one preview per set and attach `thumb` + `thumb_url` keys."""
    folder = Path(folder)
    for index, item in enumerate(sets):
        variant = start_index + index
        name = _thumb_slug(item.get("thumbnail_headline", ""), item.get("hook", ""), variant)
        path = folder / f"{name}.jpg"
        try:
            render_thumbnail(
                base,
                path,
                item.get("thumbnail_headline", ""),
                item.get("hook", ""),
                language=language,
                variant=variant,
            )
            item["thumb"] = path.as_posix()
        except Exception as exc:  # noqa: BLE001
            get_logger().warning("Thumbnail preview failed: %s", exc)
            item["thumb"] = ""
    return sets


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


def _score_thumb(headline: str, hook: str) -> float:
    score = 3.5
    words = len(re.findall(r"\S+", str(headline)))
    if 2 <= words <= 4:
        score += 1.4
    if len(str(headline)) <= 24:
        score += 0.8
    if hook:
        score += 0.6
    return round(score, 2)


def score_sets(sets: list[dict], language: str) -> list[dict]:
    for item in sets:
        item["score"] = {
            "title": _score_title(item.get("title", ""), language),
            "description": _score_description(item.get("description", "")),
            "thumbnail": _score_thumb(
                item.get("thumbnail_headline", ""), item.get("hook", "")
            ),
        }
    return sets


def auto_pick(sets: list[dict], language: str) -> dict:
    """Pick the strongest title, description and thumbnail independently."""
    if not sets:
        return {"ok": False, "message": "Generate some suggestions first."}
    scored = score_sets(sets, language)
    title_index = max(range(len(scored)), key=lambda i: scored[i]["score"]["title"])
    desc_index = max(range(len(scored)), key=lambda i: scored[i]["score"]["description"])
    thumb_index = max(range(len(scored)), key=lambda i: scored[i]["score"]["thumbnail"])
    best = scored[title_index]
    return {
        "ok": True,
        "title_index": title_index,
        "description_index": desc_index,
        "thumbnail_index": thumb_index,
        "title": best["title"],
        "description": scored[desc_index]["description"],
        "thumbnail_headline": scored[thumb_index]["thumbnail_headline"],
        "hook": scored[thumb_index]["hook"],
        "scores": scored,
    }
