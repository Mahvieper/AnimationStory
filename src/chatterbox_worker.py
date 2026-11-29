"""Resident Chatterbox Multilingual worker for the cartoon pipeline.

The pipeline's own venv does not install torch, so this worker runs inside the
dedicated ``.venv-chatterbox`` environment and speaks the same JSON-lines
protocol as the XTTS worker:

    {"text": "...", "language": "hi", "speaker_wav": "C:/.../Anita.wav",
     "exaggeration": 0.5, "cfg_weight": 0.5, "out": "C:/.../line.wav"}

    {"ok": true, "duration": 4.21, "sample_rate": 24000}

Chatterbox is a zero-shot voice-cloning model: the reference WAV sets the
timbre, and ``exaggeration`` / ``cfg_weight`` shape the delivery.  Reference
conditioning is cached per (wav, exaggeration) so a 12-line story only pays
the cloning cost once per character.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

PROTOCOL = sys.stdout
sys.stdout = sys.stderr  # keep library chatter away from the protocol stream

import torch  # noqa: E402
import torchaudio as ta  # noqa: E402


def _emit(payload: dict) -> None:
    PROTOCOL.write(json.dumps(payload, ensure_ascii=False) + "\n")
    PROTOCOL.flush()


def main() -> int:
    device = (sys.argv[1] if len(sys.argv) > 1 else "cuda").lower()
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    except Exception as exc:  # noqa: BLE001
        _emit(
            {
                "ok": False,
                "error": f"load failed: {exc}",
                "trace": traceback.format_exc()[-2000:],
            }
        )
        return 1

    _emit(
        {
            "event": "ready",
            "device": device,
            "sample_rate": int(getattr(model, "sr", 24000)),
        }
    )

    conds_cache: dict[tuple[str, float], object] = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            _emit({"ok": False, "error": f"bad json: {exc}"})
            continue
        if request.get("command") in {"shutdown", "exit"}:
            break
        try:
            text = " ".join(str(request.get("text", "")).split())
            if not text:
                raise ValueError("empty text")
            language = str(request.get("language", "hi"))
            speaker_wav = str(request.get("speaker_wav") or "").strip()
            if not speaker_wav or not Path(speaker_wav).is_file():
                raise RuntimeError(f"reference voice missing: {speaker_wav}")
            exaggeration = float(request.get("exaggeration", 0.5))
            cfg_weight = float(request.get("cfg_weight", 0.5))
            out = Path(request["out"])
            out.parent.mkdir(parents=True, exist_ok=True)

            key = (str(Path(speaker_wav).resolve()), round(exaggeration, 3))
            if key not in conds_cache:
                model.prepare_conditionals(
                    speaker_wav, exaggeration=exaggeration
                )
                conds_cache[key] = model.conds
            model.conds = conds_cache[key]

            with torch.inference_mode():
                wav = model.generate(
                    text,
                    language_id=language,
                    audio_prompt_path=None,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                )
            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu()
            else:
                wav = torch.as_tensor(wav).detach().cpu()
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            ta.save(str(out), wav, int(getattr(model, "sr", 24000)))
            _emit(
                {
                    "ok": True,
                    "duration": round(wav.shape[-1] / float(getattr(model, "sr", 24000)), 3),
                    "sample_rate": int(getattr(model, "sr", 24000)),
                    "speaker": Path(speaker_wav).stem,
                    "path": str(out),
                }
            )
        except Exception as exc:  # noqa: BLE001
            _emit(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-1500:],
                }
            )

    try:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    _emit({"event": "bye"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
