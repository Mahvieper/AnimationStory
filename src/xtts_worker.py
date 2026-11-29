"""Resident XTTS v2 worker for the cartoon pipeline.

The pipeline's own venv intentionally does not install torch/coqui-tts.  This
worker runs inside the existing XTTS-WebUI venv (which already has torch + the
v2 model) and speaks a tiny JSON-lines protocol over stdin/stdout:

    {"text": "...", "language": "hi", "speaker": "Ana Florence",
     "speed": 1.0, "out": "C:/.../line.wav"}

    {"ok": true, "duration": 4.21, "sample_rate": 24000}

The model is loaded once per pipeline run.  Run shutdown/EOF to release VRAM.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

PROTOCOL = sys.stdout
sys.stdout = sys.stderr  # keep library chatter away from the protocol stream

import torch  # noqa: E402
import soundfile as sf  # noqa: E402


def _emit(payload: dict) -> None:
    PROTOCOL.write(json.dumps(payload, ensure_ascii=False) + "\n")
    PROTOCOL.flush()


def _load(model_dir: Path, device: str):
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(str(model_dir / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        use_deepspeed=False,
        speaker_file_path=str(model_dir / "speakers_xtts.pth"),
        checkpoint_dir=str(model_dir),
    )
    # The v2.0.x tokenizer used by the installed coqui build has no Hindi
    # sentence-split limit even though the model supports Hindi.
    try:
        model.tokenizer.char_limits.setdefault("hi", 180)
    except Exception:
        pass
    if device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
    else:
        model.to("cpu")
    model.eval()
    return model


def main() -> int:
    model_dir = Path(sys.argv[1])
    device = (sys.argv[2] if len(sys.argv) > 2 else "cuda").lower()
    try:
        model = _load(model_dir, device)
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": f"load failed: {exc}", "trace": traceback.format_exc()[-2000:]})
        return 1

    try:
        names = sorted(model.speaker_manager.speakers)
    except Exception:
        names = []
    _emit({"event": "ready", "speakers": names, "device": device})

    latents: dict[str, tuple] = {}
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
            speed = float(request.get("speed", 1.0))
            out = Path(request["out"])
            out.parent.mkdir(parents=True, exist_ok=True)

            key = request.get("speaker") or request.get("speaker_wav") or ""
            if key not in latents:
                if request.get("speaker_wav"):
                    gpt_cond, speaker_emb = model.get_conditioning_latents(
                        audio_path=[str(request["speaker_wav"])]
                    )
                else:
                    speaker = request.get("speaker") or names[0]
                    if speaker not in model.speaker_manager.speakers:
                        speaker = names[0]
                    gpt_cond, speaker_emb = model.speaker_manager.speakers[
                        speaker
                    ].values()
                latents[key] = (gpt_cond, speaker_emb)
            gpt_cond, speaker_emb = latents[key]

            with torch.inference_mode():
                result = model.inference(
                    text,
                    language,
                    gpt_cond_latent=gpt_cond,
                    speaker_embedding=speaker_emb,
                    temperature=float(request.get("temperature", 0.65)),
                    length_penalty=float(request.get("length_penalty", 1.0)),
                    repetition_penalty=float(request.get("repetition_penalty", 2.0)),
                    top_k=int(request.get("top_k", 50)),
                    top_p=float(request.get("top_p", 0.85)),
                    enable_text_splitting=True,
                    speed=speed,
                )
            wav = torch.tensor(result["wav"]).reshape(-1).cpu().numpy()
            sf.write(str(out), wav, 24000, subtype="PCM_16")
            _emit(
                {
                    "ok": True,
                    "duration": round(len(wav) / 24000.0, 3),
                    "sample_rate": 24000,
                    "speaker": request.get("speaker", ""),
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
    except Exception:
        pass
    _emit({"event": "bye"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
