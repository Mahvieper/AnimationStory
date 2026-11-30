"""Local LLM story director (Ollama) with deterministic fallback.

The planner turns a one-line idea or a raw script into a validated
`storyboard.json`.  It never calls a cloud API.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

from . import config, gemini_client
from .ollama_manager import ensure_running, list_models, wait_for_models
from .schemas import (
    CharacterPlacement,
    DialogueTurn,
    Scene,
    Storyboard,
    storyboard_json_schema,
)
from .staging import spread_stage
from .utils import get_logger, save_json

ALIASES = {
    "ramu": "villager_ramu",
    "villager_ramu": "villager_ramu",
    "elder": "elder_man",
    "elder_man": "elder_man",
    "old_man": "elder_man",
    "baba": "elder_man",
    "shyam": "villager_shyam",
    "villager_shyam": "villager_shyam",
}


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
def list_ollama_models(timeout: int = 10) -> list[str]:
    return list_models(timeout=timeout)


def choose_model(preferred: str | None = None) -> str | None:
    models = list_ollama_models()
    if not models:
        # The server may still be warming up right after auto-start.
        models = wait_for_models(8.0)
    if not models:
        return None
    candidates = [preferred] if preferred else []
    candidates += config.LLM_MODEL_PREFERENCE
    for candidate in candidates:
        if not candidate:
            continue
        if candidate in models:
            return candidate
        stem = candidate.split(":")[0]
        for model in models:
            if model.split(":")[0] == stem:
                return model
    return models[0]


def _chat(
    messages: list[dict],
    model: str,
    schema: dict | None,
    *,
    temperature: float = config.LLM_TEMPERATURE,
    num_predict: int = 4096,
    think: bool | None = None,
) -> str:
    """Ask Gemini first when configured, then the local Ollama model."""
    provider = config.STORY_PROVIDER
    if provider in {"auto", "gemini"} and gemini_client.available():
        try:
            return gemini_client.chat(
                messages,
                model=model,
                schema=schema,
                temperature=temperature,
                max_tokens=num_predict,
            )
        except Exception as exc:  # noqa: BLE001
            if provider == "gemini":
                raise
            get_logger().warning(
                "Gemini unavailable (%s); trying the local LLM", exc
            )
    return _ollama_chat(
        messages,
        model,
        schema,
        temperature=temperature,
        num_predict=num_predict,
        think=think,
    )


def _ollama_chat(
    messages: list[dict],
    model: str | None,
    schema: dict | None,
    *,
    temperature: float,
    num_predict: int,
    think: bool | None = None,
) -> str:
    if not model or gemini_client.looks_like_gemini(model):
        # Gemini failed mid-story and left a Gemini model name behind; resolve
        # a real local model before talking to Ollama.
        ready, message = ensure_running()
        if not ready:
            raise RuntimeError(message)
        model = choose_model(None)
        if not model:
            raise RuntimeError(
                "Ollama is running but no models are installed "
                "(try: ollama pull qwen3:8b)"
            )

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": config.LLM_THINK if think is None else bool(think),
        "options": {
            "temperature": temperature,
            "num_ctx": config.LLM_NUM_CTX,
            "num_predict": num_predict,
        },
    }
    if schema is not None:
        payload["format"] = schema
    else:
        payload["format"] = "json"

    response = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json=payload,
        timeout=config.LLM_TIMEOUT,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama HTTP {response.status_code}: {response.text[:500]}")
    data = response.json()
    if data.get("error"):
        raise RuntimeError(f"Ollama error: {data['error']}")
    return (data.get("message") or {}).get("content", "")


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("No JSON object found in model response")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def _slug_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9\u0900-\u097F]+", "_", str(name or "").strip().lower())
    return value.strip("_")[:40] or "villager"


def _canonical_character(
    name: str, allowed: list[str], *, allow_new: bool = False
) -> str:
    raw = _slug_name(name)
    if raw in allowed:
        return raw
    if raw in ALIASES and ALIASES[raw] in allowed:
        return ALIASES[raw]
    for alias, canonical in ALIASES.items():
        if alias in raw and canonical in allowed:
            return canonical
    if "ramu" in raw and "villager_ramu" in allowed:
        return "villager_ramu"
    if "shyam" in raw and "villager_shyam" in allowed:
        return "villager_shyam"
    if ("elder" in raw or "old" in raw) and "elder_man" in allowed:
        return "elder_man"
    if allow_new:
        return raw
    return allowed[0] if allowed else raw


def _canonical_background(name: str, allowed: list[str]) -> str:
    raw = str(name or "").strip().lower()
    raw = re.sub(r"\.png$", "", raw)
    raw = re.sub(r"[\s\-]+", "_", raw)
    if raw in allowed:
        return raw
    if "banyan" in raw or "tree" in raw:
        return "village_banyan_tree" if "village_banyan_tree" in allowed else allowed[0]
    if "hut" in raw or "house" in raw or "village" in raw:
        return "village_huts_day" if "village_huts_day" in allowed else allowed[0]
    return allowed[0] if allowed else raw


def _truncate(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in (". ", "? ", "! ", ", "):
        index = cut.rfind(sep)
        if index > limit * 0.5:
            return cut[: index + len(sep)].strip()
    return cut.rstrip() + "â€¦"


def _strip_speaker_prefix(text: str, labels: set[str]) -> str:
    """Drop a leading ``Name:`` that the model sometimes writes into the line."""
    match = re.match(r"^\s*([A-Za-z][A-Za-z ._'-]{0,23}?)\s*:\s*", text)
    if not match:
        return text
    prefix = match.group(1).strip().lower().replace("_", " ")
    if prefix in labels:
        stripped = text[match.end() :].strip()
        return stripped or text
    return text


def normalize_storyboard(
    storyboard: Storyboard,
    *,
    allowed_characters: list[str] | None = None,
    allowed_backgrounds: list[str] | None = None,
    language: str | None = None,
) -> Storyboard:
    allowed_characters = allowed_characters or config.available_characters()
    allowed_backgrounds = allowed_backgrounds or config.available_backgrounds()
    if language:
        storyboard.language = language  # type: ignore[assignment]

    # A story may invent its own cast.  When it does, every invented name is
    # legal and new characters will be drawn by ``cast_manager`` later.
    invented = [
        _slug_name(m.name) for m in storyboard.cast if str(m.name or "").strip()
    ]
    has_cast = bool(invented)
    dynamic_allowed = list(dict.fromkeys(list(allowed_characters) + invented))

    speaker_labels: set[str] = set()
    for name in dynamic_allowed:
        speaker_labels.add(name.lower().replace("_", " "))
        display = config.character_profile(name).get("display_name", name)
        speaker_labels.add(str(display).lower())
    for member in storyboard.cast:
        if member.name:
            speaker_labels.add(member.name.lower().replace("_", " "))
        if member.display_name:
            speaker_labels.add(member.display_name.lower())
        member.description = _clean_generated_text(member.description)

    # Normalise character profile keys.
    if storyboard.characters:
        remapped = {}
        for name, profile in storyboard.characters.items():
            remapped[_canonical_character(name, dynamic_allowed, allow_new=True)] = profile
        storyboard.characters = remapped

    for index, scene in enumerate(storyboard.scenes, start=1):
        # Stable ids keep scene files, subtitles and manifests aligned even when
        # the LLM invents ids like "1" or "scene-two".
        scene.scene_id = f"scene_{index:02d}"
        scene.background = _canonical_background(scene.background, allowed_backgrounds)
        scene.setting = _clean_generated_text(scene.setting)
        if not scene.setting:
            scene.setting = scene.background.replace("_", " ")
        placements = []
        seen = set()
        for placement in scene.characters_on_stage:
            name = _canonical_character(
                placement.name, dynamic_allowed, allow_new=True
            )
            if name in seen:
                continue
            placement.name = name
            placement.x_pos = max(0.08, min(0.92, placement.x_pos))
            placement.y_pos = max(0.74, min(0.97, placement.y_pos))
            # Keep the cast visually consistent and inside the camera crop.
            placement.scale = max(0.85, min(1.1, placement.scale))
            placements.append(placement)
            seen.add(name)
        if not placements:
            seed_names = invented[:2] if invented else allowed_characters[:2]
            placements = [
                CharacterPlacement(name=name, x_pos=0.32, y_pos=0.92, scale=0.95)
                for name in seed_names
            ]
        scene.characters_on_stage = placements

        turns = []
        seen_text: set[str] = set()
        # Honour every authored turn.  The old 3-turn slice silently gutted
        # hand-written long-form scenes (a 9-line scene rendered as 3 lines).
        # LLM output is already bounded by the storyboard schema.
        for turn in scene.dialogue_turns:
            speaker = _canonical_character(
                turn.speaker, dynamic_allowed, allow_new=True
            )
            turn.speaker = speaker
            text = _strip_speaker_prefix(_truncate(turn.text), speaker_labels)
            key = re.sub(r"[\W_]+", " ", text.lower()).strip()
            if key and key in seen_text:
                continue
            seen_text.add(key)
            turn.text = text
            turn.pause_after = max(0.15, min(1.2, turn.pause_after))
            if not any(p.name == speaker for p in scene.characters_on_stage):
                scene.characters_on_stage.append(
                    CharacterPlacement(
                        name=speaker,
                        x_pos=0.5,
                        y_pos=0.92,
                        scale=0.95,
                        facing="right",
                    )
                )
            turns.append(turn)
        if not turns:
            speaker = scene.characters_on_stage[0].name
            fallback_text = "Let us begin."
            for candidate in scene.dialogue_turns:
                cleaned = _strip_speaker_prefix(_truncate(candidate.text), speaker_labels)
                if cleaned:
                    speaker = _canonical_character(
                        candidate.speaker, dynamic_allowed, allow_new=True
                    )
                    fallback_text = cleaned
                    break
            turns = [
                DialogueTurn(
                    speaker=speaker,
                    text=fallback_text,
                    emotion="neutral",
                    gesture="explain",
                    pause_after=0.4,
                )
            ]
        scene.dialogue_turns = turns

        # Narration is read by one off-screen storyteller, so keep it clean,
        # short and free of speaker tags.
        clean_narration: list[str] = []
        seen_narration: set[str] = set()
        for line in scene.narration:
            text = _truncate(str(line).strip())
            if not text:
                continue
            key = re.sub(r"[\W_]+", " ", text.lower()).strip()
            if key and key in seen_narration:
                continue
            seen_narration.add(key)
            clean_narration.append(text)
        scene.narration = clean_narration[:2]

    # Guarantee visual variety: at least two backgrounds and two cameras.
    if len(storyboard.scenes) >= 2:
        used_backgrounds = {scene.background for scene in storyboard.scenes}
        if len(used_backgrounds) < 2 and len(allowed_backgrounds) >= 2:
            alternate = next(
                (b for b in allowed_backgrounds if b not in used_backgrounds),
                allowed_backgrounds[0],
            )
            storyboard.scenes[len(storyboard.scenes) // 2].background = alternate
        cameras = {scene.camera_motion for scene in storyboard.scenes}
        if len(cameras) < 2:
            storyboard.scenes[0].camera_motion = "slow_zoom_in"
            storyboard.scenes[-1].camera_motion = "slow_zoom_out"
            if len(storyboard.scenes) > 2:
                storyboard.scenes[1].camera_motion = "pan_left"

    # Guarantee at least two characters somewhere in the story.
    cast = {
        p.name
        for scene in storyboard.scenes
        for p in scene.characters_on_stage
    }
    if len(cast) < 2 and len(storyboard.scenes) > 1:
        pool = invented + [c for c in dynamic_allowed if c not in invented]
        second = next((c for c in pool if c not in cast), None)
        if second:
            storyboard.scenes[1].characters_on_stage.append(
                CharacterPlacement(name=second, x_pos=0.7, y_pos=0.92, scale=0.95)
            )
            storyboard.scenes[1].dialogue_turns.append(
                DialogueTurn(
                    speaker=second,
                    text="I am here with you.",
                    emotion="calm",
                    gesture="nod",
                    pause_after=0.4,
                )
            )

    # Final staging pass: ground the cast and space out overlapping figures.
    for scene in storyboard.scenes:
        spread_stage(scene)
    return storyboard


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------
CAST_BLURBS = {
    "elder_man": "a wise, gentle elder with a white beard and saffron turban.",
    "villager_ramu": "a clever, energetic young farmer in a mustard kurta.",
    "villager_shyam": "Ramu's calm, loyal friend in a green kurta and blue turban.",
}


def plan_shape(
    scene_count: int | None,
    target_seconds: float | None,
) -> tuple[int, int, int]:
    """Return (scenes, min turns per scene, max turns per scene)."""
    scenes = max(1, min(config.MAX_SCENES, int(scene_count or 3)))
    if not target_seconds:
        return scenes, 2, 3
    # A spoken cue runs ~4.6 s once narration, pauses and pads are included.
    # Budget the whole film in cues, then subtract the 1-2 narration lines so
    # the returned range is dialogue turns only.
    cues_total = max(scenes * 3, round(float(target_seconds) / 4.6))
    per_scene = cues_total / float(scenes)
    turns = per_scene - 2.0
    # Models reliably pick the bottom of the requested range, so bias it up
    # one turn to land near the target instead of ~15% under it.
    low = max(2, min(10, int(round(turns)) + 1))
    high = max(low, min(12, low + 1))
    return scenes, low, high


def _system_prompt(
    scene_count: int,
    line_min: int,
    line_max: int,
    characters: list[str],
    target_seconds: float | None,
    style: str | None,
    fixed_cast: bool = False,
) -> str:
    cast = "\n".join(
        f"- {name}: "
        + (
            CAST_BLURBS.get(name)
            or config.character_profile(name).get("description")
            or "a village character."
        )
        for name in characters
    )
    if fixed_cast:
        cast_intro = (
            "Fixed cast - use EXACTLY these characters and no others:\n"
            f"{cast}\n\n"
            "Do not invent, rename or add characters. Every speaker must be one of them.\n"
        )
        cast_rule = (
            f"- The cast is fixed: define exactly {len(characters)} character"
            f"{'s' if len(characters) != 1 else ''} in \"cast\", using the names listed\n"
            "  above unchanged, and reuse their given display_name, gender and age.\n"
        )
    else:
        cast_intro = (
            "Existing villagers you may reuse (prefer one when it fits the role):\n"
            f"{cast}\n\n"
            "You are NOT limited to those villagers. If no existing villager fits, invent a\n"
            "new one and describe them clearly: the pipeline draws and voices new characters\n"
            "automatically. Invent only when the role needs it, so stories reuse the village\n"
            "regulars where they can. Every story must still feel like a different episode.\n"
        )
        cast_rule = (
            "- Define 2 to 6 characters in \"cast\". Give each a unique natural Indian name, a\n"
            "  display_name, a short visual description (age, clothes, hair, build), gender\n"
            "  (male/female) and age (child/young/middle/elder). Vary genders and ages.\n"
            "  The \"name\" field must be lowercase ASCII with underscores (for example\n"
            "  \"kamla\", \"chandu_merchant\"); put the Devanagari/Hindi spelling in \"display_name\".\n"
        )
    pace = ""
    if target_seconds:
        pace = (
            f"- The finished video should run about {int(target_seconds)} seconds, so "
            f"keep the dialogue count close to the turn limits below.\n"
        )
    tone = f"- Art direction and tone: {style.strip()}\n" if style and style.strip() else ""
    return f"""You are the director of a warm, family-friendly 2D village cartoon.
Return ONLY a JSON object that matches the provided schema. Do not write prose.

{cast_intro}
Backgrounds are painted by AI from the free-text "setting" field, so describe each
place richly: time of day, weather, landmarks, props, colours (for example
"a dry stone well at noon, cracked earth, two huts, a neem tree"). Write every
"setting" description in English even when the dialogue is Hindi or Hinglish,
because the background painter only understands English. The "background"
field is only the fallback plate name; pick "village_banyan_tree" or
"village_huts_day" unless the setting clearly matches the other one.

Rules:
- Create exactly {scene_count} scene{'s' if scene_count != 1 else ''} that tell one complete mini-story: setup, turn, resolution.
{cast_rule}- Put 1 to 3 characters on stage in every scene, with readable positions, using
  names from the cast exactly as written.
- Open every scene with 1 to 2 lines in "narration": a warm third-person
  storyteller sets the place and moves the plot ("उस सुबह अंजली ने रसोई में एक
  और थाली देखी।"). Never put quoted character dialogue or a speaker name inside
  narration. Keep each narration line under 20 words.
- Narration must be specific to that scene's place and action, and must never
  repeat a sentence used in another scene.
- Write {line_min} to {line_max} dialogue turns per scene. Keep every line under 18 words.
{pace}{tone}- Make the dialogue natural, specific and characterful. Avoid generic filler.
- Use a visibly DIFFERENT location for every scene (well, market, forest path,
  riverbank, temple courtyard, school, rooftop...). Do not repeat the same setting.
- Never repeat a word or phrase in a loop. Each setting and description is one
  clean sentence of 8-18 words; if you cannot think of more detail, stop.
- Use at least two DIFFERENT settings and two moods across the story when there are 2+ scenes.
- Pick a mood for each scene from: morning, day, evening, night, festival, tense, sad, celebration, mystery.
- Pick an ambience from: birds, market, river, rain, wind, night, temple, crowd, fire.
- Story shape: the first scene sets up the problem, the middle shows the clever plan being prepared, the last shows the plan working and the village benefiting.
- The first scene must open IN the conflict, not before it: someone is already
  scared, accused, caught or staring at the thing they fear. The first spoken
  line should be a reaction ("रुको!", "ये क्या है?", "तुमने क्या किया?") that
  makes sense when a viewer joins mid-panic.
- End the final scene with a short closing line (a lesson or a happy summary), not a question.
- Set "hook" to ONE or TWO words the viewer sees on the opening frame
  (a shout or a question like "रुको!", "कौन?", "देखो!"). It must be a word a
  character would blurt out, never a sentence and never the story title.
- Use camera_motion only: static, slow_zoom_in, slow_zoom_out, pan_left, pan_right.
- Use emotion only: neutral, happy, excited, sad, angry, wise, worried, surprised, calm, playful.
- Use gesture only: idle, wave, point, explain, explain_both, nod, shrug.
- x_pos 0.08-0.92, y_pos 0.74-0.97, scale 0.65-1.25, facing left or right.
- pause_after 0.2-1.0 seconds.
- If the requested language is Hindi, write dialogue in Devanagari script.
- If the requested language is Hinglish, write natural Roman Hindi mixed with English.
"""


def _user_prompt(
    idea_or_script: str,
    language: str,
    *,
    is_script: bool,
    characters: list[str],
    backgrounds: list[str],
    scene_count: int,
    line_min: int,
    line_max: int,
    target_seconds: float | None = None,
    style: str | None = None,
    fixed_cast: bool = False,
) -> str:
    kind = "raw script" if is_script else "story idea"
    instruction = (
        "Adapt the script into scenes, preserving its dialogue and story beats."
        if is_script
        else "Turn the idea into an original mini-story."
    )
    language_rule = {
        "en": "Write every narration and dialogue line in clear, natural English only.",
        "hi": "Write every narration and dialogue line in Hindi using Devanagari script.",
        "hinglish": "Write every narration and dialogue line in Hinglish: Roman-script Hindi mixed with English.",
    }.get(language, f"Write every narration and dialogue line in {language}.")
    shape = (
        f"Shape: exactly {scene_count} scene{'s' if scene_count != 1 else ''}, "
        f"{line_min} to {line_max} dialogue turns per scene"
    )
    if target_seconds:
        shape += f", about {int(target_seconds)} seconds of finished video"
    shape += ".\n"
    style_line = f"Tone/style: {style.strip()}\n" if style and style.strip() else ""
    if fixed_cast:
        cast_line = (
            f"Fixed cast (use exactly these, no new characters): {', '.join(characters)}\n"
        )
        invent_line = ""
    else:
        cast_line = (
            f"Recurring villagers you MAY reuse (not required): {', '.join(characters)}\n"
        )
        invent_line = (
            "Invent a varied cast of 2 to 6 characters suited to this story, with a mix of\n"
            "genders and ages (old woman, young woman, village woman, boy, young man,\n"
            "middle-aged man, old man, etc.). Every character must have a distinct voice.\n"
        )
    return (
        f"Language: {language}\n"
        f"{cast_line}"
        f"Fallback background plates (use when they fit): {', '.join(backgrounds)}\n\n"
        f"{kind.upper()}:\n{idea_or_script.strip()}\n\n"
        f"{instruction}\n"
        f"{invent_line}"
        "Describe each scene setting richly in ENGLISH for an AI background painter.\n"
        f"{language_rule}\n"
        f"{shape}"
        f"{style_line}"
        "Do not put the speaker's name inside the dialogue text; the speaker field already says who talks.\n"
        "Remember: output only the JSON storyboard."
    )


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", str(text or "")))


_WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F']+")


def _loops(text: str) -> bool:
    """Detect a locally repeated word block: 'hair of the hair of the'."""
    words = _WORD_RE.findall(str(text or "").lower())
    if len(words) < 6:
        return False
    for start in range(len(words)):
        for period in range(1, 7):
            end = start + 2 * period
            if end > len(words):
                break
            if words[start : start + period] == words[start + period : end]:
                return True
    return False


def _clean_generated_text(text: str) -> str:
    """Drop comma-separated clauses the local model looped while writing."""
    value = " ".join(str(text or "").split())
    if not value:
        return ""
    parts = [part.strip(" .") for part in re.split(r",|;", value)]
    kept = [part for part in parts if part and not _loops(part)]
    if not kept:
        return ""
    cleaned = ", ".join(kept)
    # Keep the sentence's own capital/punctuation style simple.
    return cleaned[:1].upper() + cleaned[1:]


def _translate_to_english(texts: list[str], model: str, *, kind: str) -> list[str]:
    """Translate a batch of Hindi strings to English via the local model."""
    if not texts:
        return []
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": len(texts),
                "maxItems": len(texts),
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }
    numbered = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(texts))
    messages = [
        {
            "role": "system",
            "content": (
                "You translate Indian-language story text into concise, vivid English. "
                "Preserve concrete visual details (people, clothes, landmarks, time, "
                "weather, props, colours). Never add numbering or prefixes. "
                "Output JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Translate each numbered {kind} to natural English:\n{numbered}\n/no_think"
            ),
        },
    ]
    raw = ""
    last_error: Exception | None = None
    for attempt_schema in (schema, None):
        try:
            raw = _chat(
                messages, model, attempt_schema, temperature=0.3, num_predict=3000
            )
            cleaned: list[str] = []
            data = _extract_json(raw)
            for item in data.get("items", []):
                text = str(item).strip()
                text = re.sub(r"^\s*\d+\s*[\.\)]\s*", "", text)
                text = re.sub(r'^scene[\s_]*\d+\s*"?\s*:\s*"?', "", text, flags=re.I)
                text = text.strip().strip('"').strip()
                cleaned.append(" ".join(text.split()))
            if len(cleaned) == len(texts):
                return cleaned
            last_error = ValueError("translation count mismatch")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"translation failed: {last_error}")


def _english_settings(storyboard: Storyboard, model: str) -> None:
    """Translate Devanagari scene settings and cast descriptions to English."""
    logger = get_logger()
    settings = [
        (index, scene.setting)
        for index, scene in enumerate(storyboard.scenes)
        if _has_devanagari(scene.setting)
    ]
    descriptions = [
        (index, member.description)
        for index, member in enumerate(storyboard.cast)
        if _has_devanagari(member.description)
    ]
    try:
        if settings:
            translated = _translate_to_english(
                [text for _idx, text in settings], model, kind="scene description"
            )
            for (index, _original), english in zip(settings, translated):
                english = _clean_generated_text(english)
                if english:
                    storyboard.scenes[index].setting = english
        if descriptions:
            translated = _translate_to_english(
                [text for _idx, text in descriptions], model, kind="character description"
            )
            for (index, _original), english in zip(descriptions, translated):
                english = _clean_generated_text(english)
                if english:
                    storyboard.cast[index].description = english
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not translate story text to English: %s", exc)
        return
    logger.info(
        "Translated %d scene setting(s) and %d character description(s) to English",
        len(settings),
        len(descriptions),
    )


def plan_with_ollama(
    idea_or_script: str,
    language: str,
    *,
    is_script: bool = False,
    model: str | None = None,
    scene_count: int | None = None,
    target_seconds: float | None = None,
    cast: list[str] | None = None,
    style: str | None = None,
) -> Storyboard:
    logger = get_logger()
    available = config.available_characters()
    if cast:
        characters = [str(name).strip() for name in cast if str(name).strip()] or available
    else:
        characters = available
    fixed_cast = bool(cast)
    backgrounds = config.available_backgrounds()
    scenes, line_min, line_max = plan_shape(scene_count, target_seconds)
    schema = storyboard_json_schema(
        characters, backgrounds, scenes, scenes, max_turns=line_max
    )
    gemini_first = (
        config.STORY_PROVIDER in {"auto", "gemini"} and gemini_client.available()
    )
    if gemini_first:
        chosen = model if gemini_client.looks_like_gemini(model) else config.GEMINI_MODEL
        logger.info("Planning with Gemini: %s", chosen)
    else:
        ready, message = ensure_running()
        if not ready:
            raise RuntimeError(message)
        chosen = choose_model(model)
        if not chosen:
            raise RuntimeError(
                "Ollama is running but no models are installed "
                "(try: ollama pull qwen3:8b)"
            )
        logger.info("Planning with local LLM: %s", chosen)

    messages = [
        {
            "role": "system",
            "content": _system_prompt(
                scenes,
                line_min,
                line_max,
                characters,
                target_seconds,
                style,
                fixed_cast=fixed_cast,
            ),
        },
        {
            "role": "user",
            "content": _user_prompt(
                idea_or_script,
                language,
                is_script=is_script,
                characters=characters,
                backgrounds=backgrounds,
                scene_count=scenes,
                line_min=line_min,
                line_max=line_max,
                target_seconds=target_seconds,
                style=style,
                fixed_cast=fixed_cast,
            ),
        },
    ]

    last_error: Exception | None = None
    attempts = (
        (schema, config.LLM_TEMPERATURE),
        (None, 0.5),
        (schema, 0.25),
    )
    for attempt, (attempt_schema, temperature) in enumerate(attempts, start=1):
        try:
            raw = _chat(
                messages,
                chosen,
                attempt_schema,
                temperature=temperature,
                num_predict=8192 if scenes >= 6 else 4096,
            )
            data = _extract_json(raw)
            storyboard = Storyboard.model_validate(data)
            storyboard = normalize_storyboard(
                storyboard,
                allowed_characters=characters,
                allowed_backgrounds=backgrounds,
                language=language,
            )
            if fixed_cast:
                # The model occasionally ignores the fixed-cast instruction; fold
                # any invented names onto the requested cast so the dashboard's
                # voice picks always survive.
                storyboard = _fit_fallback(storyboard, scenes, cast)
            if style:
                storyboard.style = style
            _english_settings(storyboard, chosen)
            return storyboard
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("LLM attempt %d failed: %s", attempt, exc)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That response was not a valid storyboard. Return the complete "
                        f"JSON object only: exactly {scenes} scene"
                        f"{'s' if scenes != 1 else ''}, {line_min} to {line_max} "
                        "dialogue turns each, no markdown, and keep every line short."
                    ),
                }
            )
    raise RuntimeError(f"Local LLM did not produce a valid storyboard: {last_error}")


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------
FALLBACK_EN = [
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.32, 0.92, 0.98, "right"),
            ("villager_ramu", 0.68, 0.92, 1.0, "left"),
        ],
        [
            ("elder_man", "wise", "explain", "Ramu, the village well has run dry. The merchant sells water at a cruel price."),
            ("villager_ramu", "worried", "point", "Then we must find water ourselves, Elder. The old path behind the banyan tree is still open."),
        ],
    ),
    (
        "village_huts_day",
        "pan_left",
        [
            ("villager_ramu", 0.32, 0.92, 1.0, "right"),
            ("villager_shyam", 0.68, 0.92, 0.98, "left"),
        ],
        [
            ("villager_ramu", "excited", "wave", "Shyam, bring every bamboo basket you can find. We are going to catch a spring!"),
            ("villager_shyam", "worried", "shrug", "The merchant will laugh at us, Ramu. What is your plan?"),
            ("villager_ramu", "playful", "explain", "A clever plan needs no gold, only a little courage and a long bamboo pipe."),
        ],
    ),
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.22, 0.92, 0.98, "right"),
            ("villager_ramu", 0.5, 0.92, 1.0, "left"),
            ("villager_shyam", 0.78, 0.92, 0.96, "left"),
        ],
        [
            ("elder_man", "happy", "explain_both", "The spring is flowing again! The whole village will drink tonight."),
            ("villager_ramu", "playful", "wave", "And the merchant? He traded his gold for a cart of empty baskets."),
            ("villager_shyam", "wise", "nod", "A clever mind is worth more than a full purse."),
        ],
    ),
]

FALLBACK_HI = [
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.32, 0.92, 0.98, "right"),
            ("villager_ramu", 0.68, 0.92, 1.0, "left"),
        ],
        [
            ("elder_man", "wise", "explain", "रामू, गाँव का कुआँ सूख गया है। व्यापारी पानी के दाम आसमान छू रहा है।"),
            ("villager_ramu", "worried", "point", "तो हमें खुद पानी खोजना होगा, बाबा। बरगद के पीछे वाला पुराना रास्ता अभी भी खुला है।"),
        ],
    ),
    (
        "village_huts_day",
        "pan_left",
        [
            ("villager_ramu", 0.32, 0.92, 1.0, "right"),
            ("villager_shyam", 0.68, 0.92, 0.98, "left"),
        ],
        [
            ("villager_ramu", "excited", "wave", "श्याम, जितनी बाँस की टोकरियाँ मिलें, सब ले आओ। हम एक नया झरना पकड़ेंगे!"),
            ("villager_shyam", "worried", "shrug", "व्यापारी हम पर हँसेगा, रामू। तुम्हारी योजना क्या है?"),
            ("villager_ramu", "playful", "explain", "समझदारी की योजना में सोना नहीं, बस थोड़ी हिम्मत और एक लंबा बाँस चाहिए।"),
        ],
    ),
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.22, 0.92, 0.98, "right"),
            ("villager_ramu", 0.5, 0.92, 1.0, "left"),
            ("villager_shyam", 0.78, 0.92, 0.96, "left"),
        ],
        [
            ("elder_man", "happy", "explain_both", "झरना फिर बहने लगा! आज पूरा गाँव ताज़ा पानी पिएगा।"),
            ("villager_ramu", "playful", "wave", "और व्यापारी? उसने अपना सोना खाली टोकरियों से बदल लिया!"),
            ("villager_shyam", "wise", "nod", "समझदार दिमाग़ भरी जेब से ज़्यादा कीमती होता है।"),
        ],
    ),
]


FALLBACK_HINGLISH = [
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.32, 0.92, 0.98, "right"),
            ("villager_ramu", 0.68, 0.92, 1.0, "left"),
        ],
        [
            ("elder_man", "wise", "explain", "Ramu, gaon ka kuan sookh gaya hai. Merchant paani ke double daam maang raha hai."),
            ("villager_ramu", "worried", "point", "Toh hum apna paani khud dhoondenge, Baba. Banyan ke peeche wala purana raasta abhi bhi khula hai."),
        ],
    ),
    (
        "village_huts_day",
        "pan_left",
        [
            ("villager_ramu", 0.32, 0.92, 1.0, "right"),
            ("villager_shyam", 0.68, 0.92, 0.98, "left"),
        ],
        [
            ("villager_ramu", "excited", "wave", "Shyam, jitni bamboo baskets milen, sab le aao. Hum ek naya jharna pakdenge!"),
            ("villager_shyam", "worried", "shrug", "Merchant hum par hasega, Ramu. Tumhara plan kya hai?"),
            ("villager_ramu", "playful", "explain", "Samajhdari ke plan mein gold nahi, bas thodi himmat aur ek lamba bamboo chahiye."),
        ],
    ),
    (
        "village_banyan_tree",
        "slow_zoom_in",
        [
            ("elder_man", 0.22, 0.92, 0.98, "right"),
            ("villager_ramu", 0.5, 0.92, 1.0, "left"),
            ("villager_shyam", 0.78, 0.92, 0.96, "left"),
        ],
        [
            ("elder_man", "happy", "explain_both", "Jharna phir behne laga! Aaj poora gaon taaza paani piyega."),
            ("villager_ramu", "playful", "wave", "Aur merchant? Usne apna gold khaali tokriyon se badal liya!"),
            ("villager_shyam", "wise", "nod", "Samajhdar dimaag bhari jeb se zyada keemti hota hai."),
        ],
    ),
]


# One storyteller line per fallback scene, in the same order as the lists above.
FALLBACK_NARRATION = {
    "en": [
        "The village well had run dry, and the merchant was selling water like gold.",
        "Ramu gathered bamboo baskets and called the whole village to the old path.",
        "By evening, a new spring sang under the banyan tree.",
    ],
    "hi": [
        "गाँव का कुआँ सूख चुका था, और व्यापारी पानी को सोने की तरह बेच रहा था।",
        "रामू ने बाँस की टोकरियाँ जुटाईं और पूरे गाँव को पुराने रास्ते पर बुलाया।",
        "शाम होते-होते बरगद के नीचे एक नया झरना गाने लगा।",
    ],
    "hinglish": [
        "Gaon ka kuan sookh chuka tha, aur merchant paani ko sone ke bhaav bech raha tha.",
        "Ramu ne bamboo baskets jama kiye aur poore gaon ko purane raaste par bulaya.",
        "Shaam hote-hote banyan ke neeche ek naya jharna gaane laga.",
    ],
}


def fallback_storyboard(
    idea_or_script: str = "",
    language: str = "en",
) -> Storyboard:
    source = {
        "hi": FALLBACK_HI,
        "hinglish": FALLBACK_HINGLISH,
    }.get(language, FALLBACK_EN)
    narration_source = FALLBACK_NARRATION.get(
        language, FALLBACK_NARRATION["en"]
    )

    scenes = []
    for index, (background, camera, cast, turns) in enumerate(source, start=1):
        placements = [
            CharacterPlacement(
                name=name, x_pos=x, y_pos=y, scale=scale, facing=facing
            )
            for name, x, y, scale, facing in cast
        ]
        dialogue = [
            DialogueTurn(
                speaker=speaker,
                emotion=emotion,
                gesture=gesture,
                text=text,
                pause_after=0.42,
            )
            for speaker, emotion, gesture, text in turns
        ]
        scenes.append(
            Scene(
                scene_id=f"scene_{index:02d}",
                background=background,
                camera_motion=camera,  # type: ignore[arg-type]
                characters_on_stage=placements,
                narration=(
                    [narration_source[index - 1]]
                    if index - 1 < len(narration_source)
                    else []
                ),
                dialogue_turns=dialogue,
            )
        )

    title = {
        "en": "The Clever Farmer and the Banyan Spring",
        "hi": "चतुर किसान और बरगद का झरना",
        "hinglish": "The Clever Farmer aur Banyan Spring",
    }.get(language, "The Clever Farmer and the Banyan Spring")
    storyboard = Storyboard(
        title=title,
        language=language,  # type: ignore[arg-type]
        scenes=scenes,
    )
    return normalize_storyboard(storyboard, language=language)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
STARTER_ALIASES = {
    "elder_man": ("Baba", "बाबा"),
    "villager_ramu": ("रामू",),
    "villager_shyam": ("श्याम",),
}


def _rename_in_dialogue(storyboard: Storyboard, mapping: dict[str, str]) -> None:
    """Rewrite character names inside fallback dialogue after a cast remap."""
    hindi = storyboard.language == "hi"
    labels: dict[str, str] = {}
    for old, new in mapping.items():
        new_profile = config.character_profile(new)
        target = str(
            (new_profile.get("display_hi") or new_profile.get("display_name", new))
            if hindi
            else new_profile.get("display_name", new)
        )
        old_profile = config.character_profile(old)
        candidates = {
            old,
            old.replace("_", " "),
            old.replace("_", " ").title(),
            str(old_profile.get("display_name", old)),
        }
        if hindi:
            candidates.add(str(old_profile.get("display_hi", "")))
        candidates.update(STARTER_ALIASES.get(old, ()))
        for label in candidates:
            label = str(label).strip()
            if not label:
                continue
            labels[label.lower()] = target
            first = label.split()[0]
            if len(first) > 3:
                labels.setdefault(first.lower(), target)
    if not labels:
        return
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(labels, key=len, reverse=True)) + r")(?!\w)",
        re.IGNORECASE,
    )
    for scene in storyboard.scenes:
        for turn in scene.dialogue_turns:
            turn.text = pattern.sub(
                lambda match: labels[match.group(1).lower()], turn.text
            )
        scene.narration = [
            pattern.sub(lambda match: labels[match.group(1).lower()], line)
            for line in scene.narration
        ]


def _fit_fallback(
    storyboard: Storyboard,
    scene_count: int | None,
    cast: list[str] | None,
) -> Storyboard:
    """Trim the deterministic story to the requested shape."""
    if cast:
        allowed = set(cast)
        # The built-in story stars the starter trio. Any character it uses that
        # the caller did not pick is renamed onto a requested character that the
        # story does not use yet, so the requested cast survives intact.
        present: list[str] = []
        for scene in storyboard.scenes:
            for placement in scene.characters_on_stage:
                if placement.name not in present:
                    present.append(placement.name)
        mapping: dict[str, str] = {}
        # Requested characters already in the built-in story keep their slots;
        # only the remaining requested names are handed to the story's others.
        spare = [name for name in cast if name not in allowed.intersection(present)]
        for name in present:
            if name in allowed:
                continue
            # Spread the built-in speakers across the requested cast so a scene
            # keeps two voices whenever the cast has two characters.
            mapping[name] = (
                spare.pop(0) if spare else cast[len(mapping) % len(cast)]
            )
        if mapping:
            for scene in storyboard.scenes:
                for placement in scene.characters_on_stage:
                    placement.name = mapping.get(placement.name, placement.name)
                for turn in scene.dialogue_turns:
                    turn.speaker = mapping.get(turn.speaker, turn.speaker)
            _rename_in_dialogue(storyboard, mapping)
        for scene in storyboard.scenes:
            scene.characters_on_stage = [
                p for p in scene.characters_on_stage if p.name in allowed
            ]
            scene.dialogue_turns = [
                t for t in scene.dialogue_turns if t.speaker in allowed
            ]
        kept = [s for s in storyboard.scenes if s.characters_on_stage and s.dialogue_turns]
        if kept:
            storyboard.scenes = kept

    if scene_count:
        scenes = max(1, min(config.MAX_SCENES, int(scene_count)))
        if not storyboard.scenes:
            return storyboard
        if len(storyboard.scenes) > scenes:
            storyboard.scenes = storyboard.scenes[:scenes]
        else:
            # Loop earlier beats to reach the requested length.
            index = 0
            while len(storyboard.scenes) < scenes:
                storyboard.scenes.append(
                    storyboard.scenes[index % len(storyboard.scenes)].model_copy(
                        deep=True
                    )
                )
                index += 1
    return normalize_storyboard(
        storyboard,
        allowed_characters=list(cast) if cast else None,
        language=storyboard.language,
    )


def plan_story(
    idea_or_script: str,
    language: str = "en",
    *,
    out_path: Path | None = None,
    is_script: bool = False,
    model: str | None = None,
    use_llm: bool = True,
    scene_count: int | None = None,
    target_seconds: float | None = None,
    cast: list[str] | None = None,
    style: str | None = None,
) -> Storyboard:
    logger = get_logger()
    storyboard: Storyboard | None = None
    if use_llm:
        try:
            storyboard = plan_with_ollama(
                idea_or_script,
                language,
                is_script=is_script,
                model=model,
                scene_count=scene_count,
                target_seconds=target_seconds,
                cast=cast,
                style=style,
            )
            logger.info("Local LLM storyboard accepted")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falling back to deterministic storyboard: %s", exc)
    if storyboard is None:
        storyboard = _fit_fallback(
            fallback_storyboard(idea_or_script, language), scene_count, cast
        )
        if style:
            storyboard.style = style
    if out_path is not None:
        save_json(out_path, storyboard.model_dump())
    return storyboard


def load_storyboard(path: Path, language: str | None = None) -> Storyboard:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    storyboard = Storyboard.model_validate(data)
    return normalize_storyboard(storyboard, language=language)

