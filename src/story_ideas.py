"""Story-idea suggestions for the dashboard.

A small curated shelf gives a new user something strong to click immediately;
the local LLM can then generate fresh variations in the same high-retention
family-suspense style.
"""
from __future__ import annotations

import re

from . import config, gemini_client

# title, logline, twist
CURATED = {
    "hi": [
        (
            "ससुराल का बंद कमरा",
            "नई बहू को ससुराल में एक बंद कमरा मिलता है। हर रात उस कमरे से किसी के रोने की आवाज़ आती है, और सास हर बात टाल देती है।",
            "कमरे में कोई भूत नहीं — सास अपने खोए हुए बेटे को वहाँ छिपाकर रखती है।",
        ),
        (
            "आधी रात की थाली",
            "घर की रसोई से हर रात खाने की थाली गायब हो जाती है। परिवार इसे भूत समझकर पूजा करवाता है, पर नई बहू को कुछ और शक है।",
            "दादी जी रोज़ खाना गरीबों को देती हैं — और उस रात असली चोर छत पर मिलता है।",
        ),
        (
            "मेहंदी में छिपा नाम",
            "सगाई से एक रात पहले दुल्हन की मेहंदी में एक ऐसा नाम उभरता है जिसे परिवार का कोई सदस्य नहीं जानता।",
            "नाम उस लड़की का है जिसे परिवार ने सालों पहले अपनाया था और फिर भुला दिया।",
        ),
        (
            "माँ के फोन पर बेटे की आवाज़",
            "एक माँ को हर रात फोन पर अपने मृत बेटे की आवाज़ सुनाई देती है। परिवार डर से कांपता है, पर बहू को लगता है यह कोई जाल है।",
            "आवाज़ बेटे की नहीं, उसके दोस्त की है जो परिवार से पैसे ऐंठ रहा है।",
        ),
        (
            "सातवें दिन का व्रत",
            "सास हर सातवें दिन घर की पूजा करती है और एक कमरे को बंद कर देती है। नई बहू उस दिन कमरे में कुछ ऐसा देखती है जो सब छिपाते हैं।",
            "कमरे में बीमार ससुर हैं, जिन्हें परिवार मरा हुआ बताकर संपत्ति बचा रहा है।",
        ),
        (
            "गोद भराई का संदूक",
            "गोद भराई के तोहफों में एक भारी संदूक आता है जिस पर किसी का नाम नहीं। रात में उसमें से आवाज़ आती है।",
            "संदूक में परिवार की खोई हुई बेटी के कागज़ात हैं — और वह ज़िंदा है।",
        ),
        (
            "शादी का जोड़ा",
            "दुल्हन का शादी का जोड़ा हर रात अलग जगह मिलता है। सास इसे अपशकुन कहती है, पर जोड़े की जेब में रोज़ एक पर्ची मिलती है।",
            "पर्ची दूल्हे की पहली मंगेतर लिखती है, जिसे सास ने शादी से पहले भगा दिया था।",
        ),
        (
            "पड़ोसी की दीवार",
            "नई बहू को पड़ोस की दीवार से हर रात रोने की आवाज़ आती है। सास कहती है वहाँ कोई नहीं रहता।",
            "दीवार के उस पार सास की बहन बंद है, जिसे परिवार ने गुमशुदा बता रखा है।",
        ),
    ],
    "en": [
        (
            "The Locked Room",
            "A new bride finds one room in her in-laws' house always locked. Every night she hears someone crying inside, but the family changes the subject.",
            "There is no ghost — the mother-in-law is hiding the son she was told died.",
        ),
        (
            "The Midnight Thali",
            "A plate of food disappears from the kitchen every night. The family blames a ghost, but the new bride suspects something closer to home.",
            "Grandmother has been feeding the poor — and the real thief is found on the roof.",
        ),
        (
            "The Name in the Henna",
            "The night before the engagement, a name appears in the bride's henna that nobody in the family recognises.",
            "It belongs to a girl the family adopted years ago and then erased from memory.",
        ),
        (
            "A Mother's Phone Call",
            "Every night a mother hears her dead son's voice on the phone. The family is terrified, but the daughter-in-law thinks it is a trick.",
            "The voice belongs to his friend, blackmailing the family for money.",
        ),
        (
            "The Seventh-Day Fast",
            "Every seventh day the mother-in-law locks one room and performs a private puja. The new bride finally looks inside.",
            "The sick father-in-law is alive — the family declared him dead to keep his property.",
        ),
        (
            "The Baby-Shower Chest",
            "A heavy chest arrives with the baby-shower gifts, with no name on it. That night, sounds come from inside.",
            "It holds the papers of the family's lost daughter — and she is still alive.",
        ),
        (
            "The Wedding Outfit",
            "The bride's wedding outfit turns up in a different place every morning. The mother-in-law calls it a bad omen, but a note is always in its pocket.",
            "The groom's first fiancée writes the notes — the mother-in-law drove her away.",
        ),
        (
            "The Neighbour's Wall",
            "Every night the new bride hears crying through the neighbour's wall. The mother-in-law insists the house is empty.",
            "The mother-in-law's own sister is locked inside, written off as missing.",
        ),
    ],
    "hinglish": [
        (
            "Band Kamra",
            "Nayi bahu ko sasural mein ek band kamra milta hai. Har raat wahan se rone ki awaaz aati hai, par saas baat tal deti hai.",
            "Kamre mein bhoot nahi — saas apne gumshuda bete ko chhupa kar rakhti hai.",
        ),
        (
            "Aadhi Raat Ki Thali",
            "Rasoi se har raat khane ki thali gayab ho jaati hai. Parivar bhoot samajhta hai, par bahu ko kuch aur shak hai.",
            "Dadi ji roz khana gareebon ko deti hain — aur asli chor chhat par milta hai.",
        ),
        (
            "Mehndi Mein Naam",
            "Sagai se pehle dulhan ki mehndi mein ek naam ubharta hai jo parivar mein koi nahi jaanta.",
            "Naam us ladki ka hai jise parivar ne saalon pehle apnaya tha aur phir bhula diya.",
        ),
        (
            "Maa Ke Phone Par Beta",
            "Ek maa ko har raat apne mare hue bete ki awaaz phone par sunai deti hai. Parivar dar jata hai, par bahu ko yeh jaal lagta hai.",
            "Awaaz bete ki nahi, uske dost ki hai jo parivar se paise ainth raha hai.",
        ),
        (
            "Saatven Din Ka Vrat",
            "Saas har saatven din ghar ki pooja karti hai aur ek kamra band kar deti hai. Nayi bahu us din kamre mein kuch aisa dekhti hai jo sab chhipate hain.",
            "Kamre mein bimar sasur hain, jinhein parivar mara hua batakar sampatti bacha raha hai.",
        ),
        (
            "God Bharai Ka Sandook",
            "God bharai ke tohfon mein ek bhaari sandook aata hai jis par kisi ka naam nahi. Raat mein usmein se awaaz aati hai.",
            "Sandook mein parivar ki khoi hui beti ke kagazat hain — aur woh zinda hai.",
        ),
        (
            "Shaadi Ka Joda",
            "Dulhan ka shaadi ka joda har raat alag jagah milta hai. Saas ise apashakun kehti hai, par jode ki jeb mein roz ek parchi milti hai.",
            "Parchi dulhe ki pehli mangetar likhti hai, jise saas ne shaadi se pehle bhaga diya tha.",
        ),
        (
            "Padosi Ki Deewar",
            "Nayi bahu ko pados ki deewar se har raat rone ki awaaz aati hai. Saas kehti hai wahan koi nahi rehta.",
            "Deewar ke us paar saas ki behen band hai, jise parivar ne gumshuda bata rakha hai.",
        ),
    ],
}

SYSTEM = (
    "You are a story editor for a Hindi family-suspense YouTube channel. "
    "You write high-retention, 3-4 minute stories with 4 characters, a warm "
    "domestic setup, rising suspicion, and a sharp twist in the final 20 seconds. "
    "No supernatural explanation unless it is later revealed to be human. "
    "Return only JSON."
)


def curated(language: str) -> list[dict]:
    rows = CURATED.get(language) or CURATED["en"]
    return [
        {"title": title, "logline": logline, "twist": twist}
        for title, logline, twist in rows
    ]


# Plots the shelf already covers; a fresh idea must not repeat them.
_BANNED_PLOTS: tuple[str, ...] = (
    "locked room",
    "room is locked",
    "room stays locked",
    "food disappears",
    "food goes missing",
    "missing food",
    "dead son",
    "dead person",
    "dead relative",
    "call from the dead",
    "hidden relative",
    "hides her son",
    "hiding the son",
    "keeps her son hidden",
)


def _drop_repeats(ideas: list[dict]) -> list[dict]:
    kept = []
    for idea in ideas:
        text = f"{idea['title']} {idea['logline']} {idea['twist']}".lower()
        if any(phrase in text for phrase in _BANNED_PLOTS):
            continue
        kept.append(idea)
    return kept


def _idea_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "ideas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "logline": {"type": "string"},
                        "twist": {"type": "string"},
                    },
                    "required": ["title", "logline", "twist"],
                },
            }
        },
        "required": ["ideas"],
    }


_META_LABEL = re.compile(r"(?i)\b(?:विचार|कहानी|ट्विस्ट|twist|logline|idea)\s*[:\-—]")


def _clean_text(text: str) -> str:
    """Drop label leaks and stray whitespace from model-written fields."""
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    value = _META_LABEL.split(value)[0].strip(" ,;:-–—")
    return value


def _two_sentences(text: str) -> str:
    parts = [p for p in re.split(r"(?<=[।.!?])\s+", text.strip()) if p.strip()]
    return " ".join(parts[:2]).strip()


def _parse_ideas(raw: str) -> list[dict]:
    from .story_planner import _extract_json

    data = _extract_json(raw)
    rows = data.get("ideas") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("model returned no ideas array")
    ideas = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = _clean_text(row.get("title"))
        logline = _two_sentences(_clean_text(row.get("logline")))
        twist = _clean_text(row.get("twist"))
        if title and len(logline.split()) >= 6:
            ideas.append({"title": title, "logline": logline, "twist": twist})
    if not ideas:
        raise ValueError("model returned no usable ideas")
    return ideas


def _ask(
    model: str,
    messages: list[dict],
    schema: dict,
    temperature: float,
    *,
    think: bool = False,
    retries: int = 2,
) -> list[dict]:
    from .story_planner import _chat

    # One retry with a stricter instruction covers the occasional truncated or
    # malformed JSON from small local models.
    attempt_messages = list(messages)
    last_error: Exception | None = None
    attempts = (temperature, min(temperature, 0.4))[: max(1, retries)]
    for temperature_try in attempts:
        raw = _chat(
            attempt_messages,
            model,
            schema,
            temperature=temperature_try,
            num_predict=4096 if think else 1800,
            think=think,
        )
        try:
            return _parse_ideas(raw)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            attempt_messages = attempt_messages + [
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. Reply with one "
                    "compact JSON object and nothing else.",
                }
            ]
    raise last_error or RuntimeError("model returned no ideas")


def _llm_ideas(language: str, model: str | None, count: int = 3) -> list[dict]:
    from .story_planner import choose_model

    if config.STORY_PROVIDER in {"auto", "gemini"} and gemini_client.available():
        chosen = model if gemini_client.looks_like_gemini(model) else config.GEMINI_MODEL
    else:
        chosen = choose_model(model)
        if not chosen:
            return []
    schema = _idea_schema()
    examples = "\n".join(
        f"{i + 1}) {row['title']} — {row['logline']} | Twist: {row['twist']}"
        for i, row in enumerate(curated("en")[:2])
    )
    prompt = (
        f"Two examples of the house style:\n{examples}\n\n"
        f"Write {count} NEW 3-minute family-suspense stories in English. "
        "Every idea follows the same formula:\n"
        "1. A warm, ordinary Indian home scene: Sunday lunch, paying the electricity bill, "
        "packing for a cousin's wedding, serving tea to a neighbour.\n"
        "2. One small everyday detail is wrong and nobody explains it: an extra thali, a "
        "receipt with tomorrow's date, a shirt washed every night, a chair pulled out at an "
        "empty place.\n"
        "3. Two or three dialogue beats where the family laughs it off and the newcomer "
        "keeps doubting them.\n"
        "4. The twist is human and emotional, and makes that small detail mean something new.\n\n"
        "Hard rules:\n"
        "- No ghosts, no monsters, no supernatural.\n"
        "- Never use these plots: a locked room, food going missing, a call from a dead "
        "person, a relative hidden inside the house.\n"
        "- The secret protects someone or hides a shame; it is not only about money.\n"
        "- 4 named characters, one or two rooms, filmable with simple props.\n"
        "- title 2-5 words, logline 30-45 words in two sentences, twist 15-30 words.\n"
        'Return only JSON: {"ideas":[{"title":"...","logline":"...","twist":"..."}]}'
    )
    draft_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        # Reasoning gives the small model noticeably better story logic, but it
        # can spend the whole token budget thinking; fall back to a direct pass.
        ideas = _ask(chosen, draft_messages, schema, 0.9, think=True, retries=1)[:count]
    except Exception:  # noqa: BLE001
        ideas = _ask(chosen, draft_messages, schema, 0.9, think=False)[:count]
    # Small models happily reuse the four plots the prompt forbids; drop those
    # and let the curated shelf take over rather than show a stale idea.
    ideas = _drop_repeats(ideas)[:count]
    if not ideas:
        raise ValueError("model only reused banned plots")
    if language == "en":
        return ideas

    # The 8B model writes far better English than Hindi, so draft in English
    # and translate the finished beats in a second pass.  The story planner
    # still writes the actual dialogue in the chosen language.
    import json

    if language == "hi":
        hi_examples = "\n".join(
            f"{i + 1}) {row['title']} — {row['logline']} | ट्विस्ट: {row['twist']}"
            for i, row in enumerate(curated("hi")[:2])
        )
        translate_prompt = (
            f"Examples of the simple Hindi we want:\n{hi_examples}\n\n"
            "Translate the JSON below into that same everyday Hindi in Devanagari script. "
            "Rules:\n"
            "- Translate every English word. No English word should remain in Latin letters, "
            "and do not use bookish Sanskrit words.\n"
            "- Use household words: नई बहू (not bride), सास, ससुर, देवर, ननद, रसोई, "
            "आँगन, थाली, रोटी, दालान, ससुराल.\n"
            "- Keep the same three keys: title, logline, twist. Do not add, remove or merge "
            "ideas. Keep every beat of the meaning.\n"
            "- Return only the translated JSON.\n"
            + json.dumps({"ideas": ideas}, ensure_ascii=False)
        )
    else:
        translate_prompt = (
            "Translate this JSON into natural Hinglish: Roman-script Hindi mixed with a few "
            "English words, the way young Indian family members text each other. Keep the "
            "same keys: title, logline, twist. Do not add or remove ideas. Return only the "
            "translated JSON.\n"
            + json.dumps({"ideas": ideas}, ensure_ascii=False)
        )
    translated = _ask(
        chosen,
        [
            {
                "role": "system",
                "content": "You are a careful Hindi translator. You never invent new "
                "story beats; you translate the given fields faithfully and return JSON.",
            },
            {"role": "user", "content": translate_prompt},
        ],
        schema,
        0.35,
        think=False,
    )
    return translated[:count]


_TITLE_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "and", "to", "for", "with",
    "का", "की", "के", "को", "में", "से", "और", "एक", "पर", "है", "हैं", "ने", "वाला", "वाली",
}


def _title_tokens(title: str) -> set[str]:
    words = re.findall(r"[A-Za-z\u0900-\u097F]+", str(title or "").lower())
    return {w for w in words if w not in _TITLE_STOPWORDS}


def _duplicate_of(idea: dict, others: list[dict]) -> bool:
    """True when two ideas are built on the same object, e.g. two thali stories."""
    mine = _title_tokens(idea.get("title", ""))
    if not mine:
        return False
    for other in others:
        if other is idea:
            continue
        if mine & _title_tokens(other.get("title", "")):
            return True
    return False


def suggest(
    language: str,
    *,
    use_llm: bool = True,
    model: str | None = None,
) -> dict:
    language = language if language in CURATED else "en"
    shelf = curated(language)
    if not use_llm:
        return {"ok": True, "ideas": shelf, "source": "curated"}
    try:
        fresh = _llm_ideas(language, model)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": True,
            "ideas": shelf,
            "source": "curated",
            "note": f"LLM unavailable: {exc}",
        }
    if not fresh:
        return {"ok": True, "ideas": shelf, "source": "curated"}
    # Small models love to rewrite a shelf idea with a new title; drop anything
    # that is built on the same object, then check the batch against itself.
    unique: list[dict] = []
    for idea in fresh:
        if _duplicate_of(idea, shelf + unique):
            continue
        unique.append(idea)
    if not unique:
        return {"ok": True, "ideas": shelf, "source": "curated"}
    # Keep two curated anchors so the shelf never loses the house style.
    return {"ok": True, "ideas": unique + shelf[:2], "source": "llm"}
