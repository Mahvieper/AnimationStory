"""Optional Google Gemini text client (free tier) for story writing.

The pipeline stays local-first.  When a Gemini key is configured, the story
director asks Gemini for the script first because it writes far better Hindi
than the small local models; if Gemini is missing, busy, out of quota or
unreachable, the caller falls back to Ollama and then to the deterministic
storyboard.

Only text is requested here - no images, audio or video leave the machine.
"""
from __future__ import annotations

import json
import time
from typing import Any

import requests

from . import config
from .utils import get_logger

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

# Tried in order after the configured model.  Free-tier Gemini occasionally
# answers 503 for one model while another is free, so a short list is worth it.
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

# 400 can mean a rejected response schema, so it is retried once without it.
_PERMANENT = {401, 403}
_BUSY = {404, 408, 409, 429, 500, 502, 503, 504}

# Gemini response schemas accept a subset of JSON Schema.  Numeric bounds and
# array length limits are legal but the free tier rejects them once a schema is
# nested (\"too many states for serving\"), so they are dropped here and enforced
# locally by Pydantic instead.
_DROP_KEYS = {
    "additionalProperties",
    "$defs",
    "$ref",
    "pattern",
    "examples",
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "uniqueItems",
}


def available() -> bool:
    """True when a key is configured and the provider allows Gemini."""
    return bool(config.GEMINI_API_KEY) and config.STORY_PROVIDER in {"auto", "gemini"}


def looks_like_gemini(model: str | None) -> bool:
    return (model or "").strip().lower().startswith("gemini")


def models_to_try(preferred: str | None = None) -> list[str]:
    ordered: list[str] = []
    for candidate in [preferred if looks_like_gemini(preferred) else None, config.GEMINI_MODEL, *FALLBACK_MODELS]:
        name = (candidate or "").strip()
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def _sanitize(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {
            key: _sanitize(value)
            for key, value in schema.items()
            if key not in _DROP_KEYS
        }
    if isinstance(schema, list):
        return [_sanitize(item) for item in schema]
    return schema


def _contents(messages: list[dict]) -> tuple[str, list[dict]]:
    system = "\n\n".join(
        str(message.get("content") or "").strip()
        for message in messages
        if message.get("role") == "system" and str(message.get("content") or "").strip()
    )
    turns: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        text = str(message.get("content") or "")
        turns.append(
            {
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": text}],
            }
        )
    return system, turns


def _response_text(response: requests.Response) -> str:
    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = (data.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError(f"Gemini returned no candidates ({feedback or 'empty response'})")
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    text = "".join(str(part.get("text") or "") for part in parts).strip()
    if not text:
        finish = candidates[0].get("finishReason") or "unknown"
        raise RuntimeError(f"Gemini returned an empty reply (finishReason={finish})")
    return text


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    schema: dict | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    timeout: float | None = None,
) -> str:
    """Return one JSON/text completion from Gemini, or raise RuntimeError."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    logger = get_logger()
    system, contents = _contents(messages)
    if not contents:
        raise RuntimeError("Gemini request had no user message")

    timeout = float(timeout or config.GEMINI_TIMEOUT)
    # Storyboards are long (a six-minute film can need 8-10k output tokens);
    # every current Gemini text model allows well over 16k output tokens.
    token_budget = max(16384, int(max_tokens))

    last_error: Exception | None = None
    for attempt in range(2):
        for name in models_to_try(model):
            generation: dict[str, Any] = {
                "temperature": float(config.LLM_TEMPERATURE if temperature is None else temperature),
                "maxOutputTokens": token_budget,
                "responseMimeType": "application/json",
            }
            use_schema = schema is not None
            if use_schema:
                generation["responseSchema"] = _sanitize(schema)

            payload: dict[str, Any] = {"contents": contents, "generationConfig": generation}
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}

            try:
                response = requests.post(
                    f"{API_ROOT}/models/{name}:generateContent",
                    headers={
                        "x-goog-api-key": config.GEMINI_API_KEY,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                logger.warning("Gemini %s unreachable: %s", name, exc)
                continue

            if response.status_code == 200:
                logger.info("Story written by Gemini (%s)", name)
                return _response_text(response)

            detail = (response.text or "")[:300]
            last_error = RuntimeError(f"Gemini {name} HTTP {response.status_code}: {detail}")

            if response.status_code == 400 and use_schema:
                # Some schemas are rejected by the free tier; JSON mode alone
                # still gives valid output because the prompt demands JSON.
                logger.warning("Gemini %s rejected the schema; retrying without it", name)
                generation.pop("responseSchema", None)
                payload["generationConfig"] = generation
                try:
                    retry = requests.post(
                        f"{API_ROOT}/models/{name}:generateContent",
                        headers={
                            "x-goog-api-key": config.GEMINI_API_KEY,
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=timeout,
                    )
                except requests.RequestException as exc:
                    last_error = exc
                    continue
                if retry.status_code == 200:
                    logger.info("Story written by Gemini (%s, no schema)", name)
                    return _response_text(retry)
                detail = (retry.text or "")[:300]
                last_error = RuntimeError(f"Gemini {name} HTTP {retry.status_code}: {detail}")
                if retry.status_code in _PERMANENT:
                    raise last_error
                continue

            if response.status_code in _PERMANENT:
                raise last_error
            if response.status_code == 400 and "api key" in detail.lower():
                raise last_error
            if response.status_code not in _BUSY:
                logger.warning("Gemini %s failed: %s", name, detail)

        if attempt == 0:
            time.sleep(1.5)

    raise last_error or RuntimeError("Gemini did not answer")
