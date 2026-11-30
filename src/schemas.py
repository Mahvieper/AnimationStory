"""Validated data models shared by the planner, animator and assembler."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CAMERA_MOTIONS = ("static", "slow_zoom_in", "slow_zoom_out", "pan_left", "pan_right")
FACINGS = ("left", "right")
EMOTIONS = (
    "neutral",
    "happy",
    "excited",
    "sad",
    "angry",
    "wise",
    "worried",
    "surprised",
    "calm",
    "playful",
)
GESTURES = ("idle", "wave", "point", "explain", "explain_both", "nod", "shrug")
SCENE_MOODS = (
    "morning",
    "day",
    "evening",
    "night",
    "festival",
    "tense",
    "sad",
    "celebration",
    "mystery",
)
AMBIENCES = ("birds", "market", "river", "rain", "wind", "night", "temple", "crowd", "fire")


class CastMember(BaseModel):
    """A dynamically invented character, drawn and voiced on demand."""

    model_config = ConfigDict(extra="ignore")

    name: str
    display_name: str = ""
    description: str = ""
    gender: str = ""
    age: str = ""
    display_hi: str = ""

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        value = str(value).strip().lower().replace(" ", "_")
        return value or "villager"

    @field_validator("display_name")
    @classmethod
    def _clean_display(cls, value: str) -> str:
        return " ".join(str(value or "").split())


class CharacterPlacement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    x_pos: float = Field(default=0.5, ge=0.02, le=0.98)
    y_pos: float = Field(default=0.92, ge=0.35, le=1.0)
    scale: float = Field(default=1.0, ge=0.35, le=1.8)
    facing: Literal["left", "right"] = "right"
    depth: float = Field(default=0.0, ge=-1.0, le=1.0)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        return value.strip().lower().replace(" ", "_")


class PropPlacement(BaseModel):
    """A story object (elephant, pots, cart...) drawn into the scene."""

    model_config = ConfigDict(extra="ignore")

    kind: str = "elephant"
    x_pos: float = Field(default=0.5, ge=0.0, le=1.0)
    y_pos: float = Field(default=0.95, ge=0.3, le=1.0)
    scale: float = Field(default=1.0, ge=0.15, le=2.5)
    flip: bool = False
    behind: bool = True
    auto: bool = True
    name: str = ""

    @field_validator("kind")
    @classmethod
    def _clean_kind(cls, value: str) -> str:
        value = str(value).strip().lower().replace(" ", "_")
        return value or "elephant"


class DialogueTurn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speaker: str
    text: str
    emotion: str = "neutral"
    gesture: str = "idle"
    pause_before: float = Field(default=0.18, ge=0.0, le=3.0)
    pause_after: float = Field(default=0.35, ge=0.0, le=3.0)

    @field_validator("speaker")
    @classmethod
    def _clean_speaker(cls, value: str) -> str:
        return value.strip().lower().replace(" ", "_")

    @field_validator("text")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        value = " ".join(str(value).split())
        if not value:
            raise ValueError("dialogue text cannot be empty")
        return value

    @field_validator("emotion")
    @classmethod
    def _clean_emotion(cls, value: str) -> str:
        value = (value or "neutral").strip().lower()
        return value if value in EMOTIONS else "neutral"

    @field_validator("gesture")
    @classmethod
    def _clean_gesture(cls, value: str) -> str:
        value = (value or "idle").strip().lower()
        return value if value in GESTURES else "idle"


class Scene(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scene_id: str
    background: str = "village_banyan_tree"
    setting: str = ""
    mood: str = "day"
    ambience: str = "birds"
    background_image: str | None = None
    camera_motion: Literal[
        "static", "slow_zoom_in", "slow_zoom_out", "pan_left", "pan_right"
    ] = "static"
    characters_on_stage: list[CharacterPlacement] = Field(min_length=1)
    props: list[PropPlacement] = Field(default_factory=list)
    # Off-screen storyteller lines.  The narrator reads these before the
    # scene's dialogue, so one voice can carry the plot while the cast talks.
    narration: list[str] = Field(default_factory=list)
    dialogue_turns: list[DialogueTurn] = Field(min_length=1)

    @field_validator("scene_id")
    @classmethod
    def _clean_scene_id(cls, value: str) -> str:
        value = str(value).strip()
        return value or "scene"

    @field_validator("mood")
    @classmethod
    def _clean_mood(cls, value: str) -> str:
        value = (value or "day").strip().lower()
        return value if value in SCENE_MOODS else "day"

    @field_validator("ambience")
    @classmethod
    def _clean_ambience(cls, value: str) -> str:
        value = (value or "birds").strip().lower()
        return value if value in AMBIENCES else "birds"


class CharacterProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    display_name: str
    display_hi: str = ""
    voice_en: str = "am_onyx"
    voice_hi: str = "hm_omega"
    xtts_speaker: str = ""
    xtts_speaker_wav: str = ""
    voice_engine: str = "auto"
    # One-run backend pin from the dashboard voice picker ("chatterbox",
    # "xtts" or "kokoro").  Empty means let the engine choose.
    engine_override: str = ""
    gender: str = ""
    age: str = ""
    description: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=1.6)
    pitch: float = Field(default=1.0, ge=0.7, le=1.35)
    accent: str = "#F2C14E"


class Storyboard(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = "Untitled Village Story"
    language: Literal["en", "hi", "hinglish"] = "en"
    # One or two words burnt into the cold-open frame and used as the poster.
    hook: str = ""
    style: str = "flat 2D vector cartoon, warm Indian village palette"
    # "Storytime" look: one narrator voices the whole cast, the camera holds a
    # waist-up two-shot, and mouths cycle through three cutout shapes.  Off by
    # default so existing storyboards keep their current staging and voices.
    storytime: bool = False
    # Character whose voice narrates every role when ``storytime`` is on.
    # Empty means "whoever speaks first".
    narrator: str = ""
    cast: list[CastMember] = Field(default_factory=list)
    characters: dict[str, CharacterProfile] = Field(default_factory=dict)
    scenes: list[Scene] = Field(min_length=1)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        value = " ".join(str(value).split())
        return value or "Untitled Village Story"

    @model_validator(mode="after")
    def _ensure_unique_scene_ids(self) -> "Storyboard":
        seen: set[str] = set()
        for index, scene in enumerate(self.scenes, start=1):
            base = scene.scene_id
            candidate = base
            suffix = 2
            while candidate in seen:
                candidate = f"{base}_{suffix}"
                suffix += 1
            scene.scene_id = candidate
            seen.add(candidate)
        return self


def storyboard_json_schema(
    characters: list[str],
    backgrounds: list[str],
    min_scenes: int = 3,
    max_scenes: int = 5,
    max_turns: int = 4,
) -> dict:
    """Flat JSON schema for Ollama structured outputs.

    Character names are free strings because the director invents a fresh cast
    for every story; the pipeline draws any character it has not seen before.
    Kept free of $defs/$ref so small local models can follow it.
    """
    background_enum = sorted(set(backgrounds))
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "language": {"type": "string", "enum": ["en", "hi", "hinglish"]},
            "hook": {"type": "string"},
            "cast": {
                "type": "array",
                "minItems": 2,
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "display_name": {"type": "string"},
                        "display_hi": {"type": "string"},
                        "description": {"type": "string"},
                        "gender": {
                            "type": "string",
                            "enum": ["male", "female"],
                        },
                        "age": {
                            "type": "string",
                            "enum": ["child", "young", "middle", "elder"],
                        },
                    },
                    "required": [
                        "name",
                        "display_name",
                        "description",
                        "gender",
                        "age",
                    ],
                    "additionalProperties": False,
                },
            },
            "scenes": {
                "type": "array",
                "minItems": min_scenes,
                "maxItems": max_scenes,
                "items": {
                    "type": "object",
                    "properties": {
                        "scene_id": {"type": "string"},
                        "background": {"type": "string", "enum": background_enum},
                        "setting": {"type": "string"},
                        "mood": {
                            "type": "string",
                            "enum": list(SCENE_MOODS),
                        },
                        "ambience": {
                            "type": "string",
                            "enum": list(AMBIENCES),
                        },
                        "camera_motion": {
                            "type": "string",
                            "enum": list(CAMERA_MOTIONS),
                        },
                        "characters_on_stage": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 4,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "x_pos": {
                                        "type": "number",
                                        "minimum": 0.08,
                                        "maximum": 0.92,
                                    },
                                    "y_pos": {
                                        "type": "number",
                                        "minimum": 0.72,
                                        "maximum": 0.97,
                                    },
                                    "scale": {
                                        "type": "number",
                                        "minimum": 0.65,
                                        "maximum": 1.25,
                                    },
                                    "facing": {
                                        "type": "string",
                                        "enum": ["left", "right"],
                                    },
                                },
                                "required": ["name", "x_pos", "y_pos", "scale", "facing"],
                                "additionalProperties": False,
                            },
                        },
                        "narration": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 2,
                            "items": {"type": "string"},
                        },
                        "dialogue_turns": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": max(1, int(max_turns)),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "speaker": {"type": "string"},
                                    "text": {"type": "string"},
                                    "emotion": {
                                        "type": "string",
                                        "enum": list(EMOTIONS),
                                    },
                                    "gesture": {
                                        "type": "string",
                                        "enum": list(GESTURES),
                                    },
                                    "pause_after": {
                                        "type": "number",
                                        "minimum": 0.0,
                                        "maximum": 2.0,
                                    },
                                },
                                "required": [
                                    "speaker",
                                    "text",
                                    "emotion",
                                    "gesture",
                                    "pause_after",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "scene_id",
                        "background",
                        "setting",
                        "mood",
                        "ambience",
                        "camera_motion",
                        "characters_on_stage",
                        "narration",
                        "dialogue_turns",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["title", "language", "cast", "scenes"],
        "additionalProperties": False,
    }
