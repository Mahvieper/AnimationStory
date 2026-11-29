# System Audit — Local Cartoon Story Pipeline

**Audit date:** 2026-11-25
**Host:** Windows desktop (`C:\Users\Mahesh`)
**Target project:** `F:\AI\cartoon-story-pipeline`

This document records what the machine already had, what was reused, what was
installed for this project, and why each choice was made. Nothing in the
pipeline calls a cloud service.

---

## 1. Hardware

| Component | Detected value |
|---|---|
| OS | Windows 11 Pro 10.0.26200 (build 26200) |
| CPU | AMD Ryzen 5 5600X — 6 cores / 12 threads |
| RAM | 15.9 GB visible |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GB VRAM |
| GPU driver | 32.0.16.1656 (NVIDIA 616.56), CUDA 13.4 |
| System disk | `C:` |
| Work disk | `F:` — 275.8 GB free of 1.86 TB |
| Display | 1920×1080 class (pipeline targets 1080p30) |

**Headroom note:** roughly 5 GB of VRAM is already used by the desktop
(compositor, browser, etc.), leaving ~3 GB for models. That ruled out the
installed image models (see §6).

---

## 2. Software already present

| Tool | Version / location | Reused? |
|---|---|---|
| Python | 3.12.6 (`python`) | Yes — base for the venv |
| pip | 24.x | Yes |
| Git | installed | Yes (for reference repos) |
| Node.js | 22.16 | Not needed |
| FFmpeg | 7.0.1 full build (gyan.dev) | **Yes** — all encoding/muxing |
| ffprobe | bundled with FFmpeg | **Yes** — verification |
| Ollama | local service `127.0.0.1:11434` | **Yes** — story director |
| Rhubarb Lip Sync | not installed | **Installed** (v1.14.0) |
| ImageMagick | not installed | Not needed |
| Blender | not installed | Not needed |

### FFmpeg capabilities verified

```
h264_nvenc   NVIDIA NVENC H.264 encoder      (hardware, used for final master)
h264_amf     AMD AMF H.264 encoder           (fallback)
h264_qsv     Intel Quick Sync H.264 encoder  (fallback)
libx264      software H.264                  (intermediate scene encodes)
libass       ASS rendering (no HarfBuzz inside libass in this build)
libharfbuzz  HarfBuzz 8.x (drawtext only - not linked into libass)
libfribidi   bidirectional layout            (not linked into libass)
rubberband   pitch shifting                  (per-character pitch)
```

A two-frame probe encode confirmed `h264_nvenc` works on this machine, so the
final master is GPU-encoded. Intermediate scene clips use `libx264` because the
frame pipe is already CPU-bound.

---

## 3. Local language models (Ollama)

| Model | Size | Role |
|---|---|---|
| `qwen2.5-coder:7b` | 4.7 GB | Primary story director (structured JSON) |
| `qwen2:1.5b` | 934 MB | Fallback director |

Both are served by the already-running local Ollama instance. No model was
downloaded for this project.

**Measured:** a complete 3-scene storyboard (title, backgrounds, camera moves,
character placement, 8–12 dialogue turns, emotions and gestures) is returned and
validated in **17–20 s**; a three-attempt plan (schema retries at higher
temperature, then a deterministic fallback) stays under 50 s.

If Ollama is stopped or returns invalid JSON, the planner automatically falls
back to a deterministic built-in story, so the pipeline never blocks.

---

## 4. Local text-to-speech

| Item | Location | Notes |
|---|---|---|
| Kokoro 82M ONNX | `F:\AI\kokoro\kokoro-v1.0.onnx` (310 MB) | Reused, not re-downloaded |
| Voice bank | `F:\AI\kokoro\voices-v1.0.bin` | 5 voices (English + Hindi) |
| Full voice bank | `models\kokoro\voices-v1.0.bin` (28 MB) | Downloaded once for distinct cast voices |

**Measured (RTF = compute time ÷ audio length, lower is better):**

| Voice | Language | Audio | Compute | RTF |
|---|---|---|---|---|
| `am_onyx` (elder) | en-us | 4.48 s | 5.15 s cold | 1.15 |
| `am_adam` (Ramu) | en-us | 3.39 s | 1.22 s | **0.36** |
| `am_michael` (Shyam) | en-us | 3.18 s | 1.12 s | **0.35** |
| `hm_omega` (elder) | hi | 5.03 s | 2.05 s | **0.41** |

Cold start is the ONNX session initialisation; steady-state synthesis is
faster than real time, so a 60-second video needs well under a minute of TTS.

English and Hindi were both verified end-to-end. Windows SAPI is available as a
last-resort English fallback if the ONNX model is missing.

---

## 5. Lip sync

| Item | Value |
|---|---|
| Tool | Rhubarb Lip Sync **v1.14.0** (Windows x64) |
| Installed to | `bin\rhubarb\rhubarb.exe` |
| Recognizer | `phonetic` (no PocketSphinx model needed) |
| Export | JSON mouth cues |
| Measured | ~1–2 s per dialogue line |

A deterministic energy/spectral-centroid viseme estimator is built in as a
fallback so the pipeline still animates if Rhubarb is deleted or fails on a
clip.

---

## 6. Existing image-generation assets (evaluated, not used)

`C:\ComfyUI_windows_portable` contains:

| File | Size |
|---|---|
| `models\diffusion_models\z_image_*.safetensors` | ~11.5 GB |
| `models\text_encoders\qwen_3_4b.safetensors` | ~7.5 GB |
| `models\vae\ae.safetensors` | small |

Z-Image Turbo plus its Qwen3-4B text encoder needs more VRAM than the ~3 GB
left after the desktop. Loading it would thrash system RAM and slow the whole
pipeline for marginal benefit on a stylised 2D look.

**Decision:** the starter art is generated procedurally with Pillow/NumPy —
zero downloads, deterministic, and perfectly matched to the puppet rig
(separate mouth shapes, eyes, arms and parallax layers). A ComfyUI hook can be
added later; the asset contract is documented in `README.md`.

Other local AI projects (`F:\AI\cartoon-studio`, `F:\AI\story-to-youtube`,
`F:\AI\ai-mythology-reels`, `F:\Voice\xtts-webui`) were inspected for patterns
(rig layout, FFmpeg graphs, Ollama calls) but no code or models were copied.

---

## 7. Fonts

| Font | Source | Use |
|---|---|---|
| Poppins Bold / SemiBold / Regular | Google Fonts (OFL) | Latin subtitles |
| Noto Sans Devanagari Bold / Regular | Noto fonts (OFL) | Hindi subtitles |
| Nirmala UI | Windows system | fallback |

Pillow in this environment reports `features.check("raqm") == False` and this
FFmpeg build's libass has no HarfBuzz, so neither can shape Devanagari: matras
came out around dotted circles and `क्ष` never formed a conjunct. Subtitles are
therefore shaped with `uharfbuzz` and rasterised with `freetype-py` into
transparent PNG cues that FFmpeg composites during mastering; an ASS file is
still written for editing/export.

---

## 8. Reuse summary

| Need | Reused | Newly added |
|---|---|---|
| Story planning | Ollama `qwen2.5-coder:7b` | prompt + schema + fallback |
| Voices | Kokoro ONNX + 310 MB model | full 28 MB voice bank |
| Lip sync | — | Rhubarb 1.14.0 |
| Video encode | FFmpeg 7.0.1 + NVENC | filter graphs |
| Subtitles | uharfbuzz + freetype-py (new wheels) | ASS export + shaped PNG cues |
| Art | — | procedural Pillow assets |
| Music/SFX | — | NumPy synthesis |

Total new download footprint: **≈ 115 MB** (Rhubarb 87 MB + voices 28 MB),
plus ~1.5 MB of fonts. No duplicate model downloads.

---

## 9. Verified end-to-end results

| Stage | Result |
|---|---|
| LLM storyboard | 3 scenes / 8–12 turns in 17–20 s |
| Multi-voice TTS | 3 distinct English voices; 3 Hindi characters (2 male voices + pitch offset) |
| Rhubarb | JSON mouth cues, 9 shapes A–H/X |
| Scene render | 1080p30, ~0.11 s per frame |
| Final master | 37.9 s English demo / 20.7 s Hindi demo, H.264 NVENC + AAC 48 kHz stereo, `yuv420p` |
| Subtitles | shaped PNG overlays, 9 English + 4 Devanagari cues verified |

See `output/demo_story.mp4` (English, 3 scenes) and `output/hindi_demo.mp4`
(Hindi, 2 scenes) with their `.manifest.json` files for the verified demos
produced by this audit.
