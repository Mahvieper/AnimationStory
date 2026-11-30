# Cartoon Story Pipeline

A **100% local** 2D cartoon storytelling video pipeline for Windows.

Give it a one-line idea (or a script, or a storyboard JSON) and it produces a
finished 1080p30 MP4 with:

* an LLM-written, validated storyboard with an invented, varied cast (Gemini first, then Ollama)
* one distinct natural Hindi voice per character (Chatterbox Multilingual when
  installed, XTTS v2 with 58 speakers next, Kokoro 82M ONNX as the last resort)
* AI-painted backgrounds from your local ComfyUI (Flux.2 Klein GGUF), with the
  cast composited on top
* mood-driven music, ambience beds and SFX that follow each scene
* language-aware lip sync (Rhubarb for English, energy visemes for Hindi, with a
  built-in fallback)
* blinking, breathing, head bobs and gesture arms (Pillow puppet rigs)
* Ken Burns camera moves and crossfades
* burned-in subtitles in English, Hindi (Devanagari) or Hinglish
* hardware H.264 encoding (NVENC, with AMF/QSV/software fallbacks)

No cloud APIs, no telemetry, no account keys.

---

## Quick start

```powershell
cd F:\AI\cartoon-story-pipeline
.\setup.ps1                # venv + deps + Rhubarb + voices + fonts + art
.\.venv\Scripts\python.exe main.py --idea "A clever farmer outsmarts a greedy merchant under the village banyan tree" --lang en
```

Output lands in `output\<slug>.mp4` with a sidecar `*.manifest.json`.
When ComfyUI and a cloning TTS install are available they are used automatically
(AI backgrounds and one natural Hindi voice per character); both are optional,
so the same command still works offline with drawn plates and Kokoro voices.

A ready-made verified demo is included at `output/demo_story.mp4` (3 scenes,
37.9 s, English) with a frame contact sheet in
`output/demo_story_contact_sheet.jpg`, plus a Hindi run at
`output/hindi_demo.mp4` (2 scenes, 20.7 s, Devanagari subtitles + Hindi voices).
`output/dynamic_demo.mp4` shows the newer flow: an LLM-invented Hindi cast,
four distinct XTTS voices, two ComfyUI/Flux.2 painted plates and mood audio.
`output/custom_voice_demo.mp4` (2 scenes, 36 s) uses the cloned voices: Anita,
Dadaji and Bunty Funny speak alongside a built-in child voice, with two AI
plates and normalised audio (≈−14.9 LUFS).

---

## Requirements

| Requirement | Notes |
|---|---|
| Windows 10/11 x64 | tested on Windows 11 26200 |
| Python 3.10+ | 3.12.6 used here |
| FFmpeg 7.x on `PATH` | libass is only a fallback; subtitles normally burn in as shaped PNG overlays |
| Gemini free tier (optional) | writes the script first when `GEMINI_API_KEY` is set; Ollama and a built-in story are the fallbacks |
| Ollama (optional) | local LLM stories; started automatically when needed, falls back to a built-in story if unavailable |
| ComfyUI + Flux.2 GGUF (optional) | paints a background per scene; falls back to the bundled plates |
| Chatterbox Multilingual (optional, preferred) | best local Hindi clone via `.venv-chatterbox`; install with `python -m venv .venv-chatterbox` then `.venv-chatterbox\Scripts\pip install chatterbox-tts` |
| XTTS v2 install (optional) | natural Hindi cast voices via `F:\Voice\xtts-webui`; used when Chatterbox is absent |
| Kokoro 82M (optional) | lightweight offline fallback when no cloning engine is available |
| NVIDIA/AMD/Intel GPU (optional) | for fast final encoding |

`setup.ps1` creates `.venv`, installs `requirements.txt`, downloads Rhubarb and
the Kokoro voice bank if missing, fetches OFL fonts, and generates the starter
art. It reuses `F:\AI\kokoro\kokoro-v1.0.onnx` when present.

### Preview the voice engine

`Start-Chatterbox.bat` opens a small local page (http://127.0.0.1:7861/) for
auditioning Chatterbox lines before a render: type text, pick a reference WAV
from `assets/voices`, choose the language, and adjust exaggeration / cfg weight.
It drives the same resident worker as the film pipeline, so a line that sounds
right here sounds the same in a scene, and it needs no extra Python packages.

The **Clone a voice** card records or uploads 5–20 s of speech (anything longer
is trimmed to 45 s automatically), normalises it to a clean 24 kHz mono WAV,
saves it to `assets/voices/uploads` with a sidecar JSON (so the story dashboard
can cast it), and plays both the reference and a cloned line side by side.
Recording needs microphone permission; a file upload works everywhere.

The **Cloned & cast voices** panel lists everything the film dashboard can
cast, not just this page's uploads: the WAVs in the XTTS `speakers` folder
(Viraj, Bunty Funny, Anita, Dadaji) and any `*_ref.wav` clip in
`assets/voices` are included, so a cast reference can be auditioned here
before a render.

```powershell
.\Start-Chatterbox.bat
# or, to keep a terminal and choose a port/device:
.\.venv-chatterbox\Scripts\python.exe scripts\chatterbox_dashboard.py --port 7861 --open
```

The model loads on the first line (~1 min on the audited machine) unless you
pass `--preload`. Clips land in `output/chatterbox_preview/`. If a film is
rendering, the GPU is busy — wait for it, or add `--device cpu`.

---

## Command line

```
python main.py (--idea TEXT | --script TEXT | --script-file PATH | --storyboard PATH)
               [--lang en|hi|hinglish]
               [--output PATH] [--workdir PATH]
               [--model NAME] [--provider auto|gemini|ollama] [--no-llm]
               [--scenes 1-8] [--target-seconds N] [--cast a,b,c]
               [--style TEXT] [--voices-file PATH]
               [--no-subtitles] [--no-assets] [--no-ai-backgrounds] [--no-xtts]
               [--storytime] [--force] [--encoder NAME] [--stills] [--preview-only] [--verbose]
```

| Flag | Meaning |
|---|---|
| `--idea` | one-line premise for the story writer |
| `--script` / `--script-file` | adapt an existing script |
| `--storyboard` | skip the LLM and use a `storyboard.json` |
| `--lang` | `en`, `hi` (Devanagari) or `hinglish` (Roman Hindi) |
| `--scenes` | force a scene count (1–6) |
| `--target-seconds` | approximate finished length; sets dialogue density |
| `--cast` | comma-separated character names the story may use |
| `--style` | tone / art-direction hint inserted into the LLM prompt |
| `--model` | Gemini or Ollama model name to prefer |
| `--provider` | `auto` (Gemini first, Ollama fallback), `gemini`, or `ollama` |
| `--voices-file` | JSON per-character voice, speed and pitch overrides |
| `--no-llm` | use the deterministic built-in story |
| `--no-ai-backgrounds` | skip ComfyUI painting and use the bundled plates |
| `--no-xtts` | force the Kokoro/SAPI fallback instead of XTTS voices |
| `--storytime` | one narrator for every role, waist-up staging, nine-viseme mouths |
| `--no-narration` | ignore storyteller lines and render dialogue only |
| `--narrator` | character name whose voice reads the narration |
| `--force` | re-synthesize audio and re-render every frame |
| `--preview-only` | render one still per scene and stop |
| `--stills` | keep stills for inspection after a full run |
| `--encoder` | force `h264_nvenc`, `h264_amf`, `h264_qsv` or `libx264` |

### Web dashboard

```powershell
.\\.venv\\Scripts\\python.exe dashboard.py --open
# http://127.0.0.1:8765
```

Or double-click **`Start-Dashboard.bat`** in the project folder. It starts the
same server, opens the browser, and simply re-opens the page if the dashboard
is already running.

A local control room for the pipeline, standard library only (no new
dependencies). Pick an idea, script or saved storyboard; set the approximate
video length before the script is written (scene count follows it), choose
language, cast and per-character voices (English + Hindi banks, XTTS speakers,
speed, pitch); set tone; toggle AI backgrounds, natural XTTS voices, captions,
preview stills, force re-render and the FFmpeg encoder. **Draft from idea** asks
the story writer for a storyboard and drops the flattened script into the editor
so you can tweak it before generating.

Auto-cast is on by default: the storyboard reuses known villagers and draws any
new character it invents. **Show cast** writes the storyboard first, returns the
actual cast, and opens a voice picker for every character in step 2. The render
then reuses that exact storyboard, so the story and the chosen voices stay in
sync. A saved storyboard also picks up its companion `*_voices.json` file when
one exists. Step 2 always includes a **कथावाचक** (storyteller) card, so the
narration voice can be a separate voice from the library or the same voice as
any character.

The cast panel lists every rig in `assets/characters/` with its description and
EN/HI voices. **Create characters from a description** takes a count plus one
line per character and draws new puppets locally (~3 s each), then adds them to
the cast already ticked. When auto-cast is off, characters the storyboard can
use are exactly the ones ticked — the LLM prompt, the schema enum and the
deterministic fallback all follow that selection.

While a job runs the dashboard streams `main.py`'s log, shows stage, percent,
ETA, scene and frame counters, and keeps working if you reload the page. It
has start/stop buttons (stop kills the child process tree). **Results** lists
every finished film found in `output/` plus each new render, with an inline
player, a download link, **Publish** and **Delete**. Delete removes the MP4,
its manifest, workdir (renders, audio, backgrounds, cues, stills), voice
snapshot, any publish package and related logs, so a bad experiment leaves no
trace. Form state is remembered in `localStorage`; the server binds to
`127.0.0.1` and only serves files under `output/` and `stories/`.

**Publish** opens `/publish?video=<id>` in a new page. It asks the writer for
five YouTube packages — a viral title, a warm description with hashtags, and
the curiosity formula the title uses — while the *thumbnail* is simply the
film's own opening frames. **Generate 5 more** appends another batch; title
and description can each be taken from a different set; **Auto pick** compares
every field and selects the strongest combination; **Finalize publishing**
writes `output/publish/<id>/publish.json`, `title.txt`, `description.txt` and
`thumbnail.jpg`. Text comes from Gemini when configured and falls back to
house-style templates offline.

### Publishing to YouTube

Once a channel is connected, **Finalize** can also upload the master straight
from this machine: resumable upload, the film's frame-0 thumbnail, Hindi as the
default language, category *Entertainment*, and the privacy you pick (Public by
default). Tick **Upload after finalize** on the publish page to chain it, or
press **▶ Upload to YouTube** on the saved package later. On the main dashboard,
**Auto-publish after render** skips the review step entirely: when a render
finishes, the pipeline generates five packages, auto-picks the best
title/description/frame, saves the package and uploads it. It is off by default
and unavailable until YouTube is connected.

One-time setup (nothing is committed to git):

1. In [Google Cloud Console](https://console.cloud.google.com/), create a
   project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen (External, add yourself as a test user).
   While the app is in *Testing*, refresh tokens expire after 7 days — publish
   the app to stop that.
3. Credentials → **Create credentials → OAuth client ID → Desktop app**, then
   download the JSON to `secrets/youtube_client_secret.json`.
4. Press **Connect** in the dashboard or publish page and approve in the browser
   that opens. The refresh token lands in `secrets/youtube_token.json`.
   From a terminal the same flow is `python scripts/youtube_auth.py`
   (`--check` only reports status).

Environment overrides: `CSP_YOUTUBE_CLIENT_SECRET`, `CSP_YOUTUBE_TOKEN`,
`CSP_YOUTUBE_PRIVACY` (public/unlisted/private), `CSP_YOUTUBE_CATEGORY`, and
`CSP_YOUTUBE_AUTO_UPLOAD=0` to disable the auto-publish default. The CLI can
upload a single render with `python main.py ... --youtube
[--youtube-privacy unlisted]`.

YouTube caps uploads at roughly six videos per day per project (quota 1600
units each); the dashboard reports that as a plain message instead of a stack
trace.

### The hover hook

Every render opens on a 1.9 s cold-open shot built from scene 1's art: a tight
close-up of the lead with the rig's widest mouth, no blink, a short push-in, a
contrast/colour grade with vignette, one or two words stamped bottom-left
(`storyboard.hook`, else a mood-appropriate "रुको!" / "कौन?"), and a gasp +
whoosh sting. The shot is prepended in `src/video_assembler.py`, which shifts
subtitle cues and pre-shaped cue images by its length. `thumbnail.jpg` is then
extracted as **frame 0 of the finished MP4** — no crop, caption or re-grade —
so the poster in the results grid and the first frame of playback are the same
picture and hover-to-play has nothing to jump between. Generation rules for
the story LLM: start at peak conflict, one expressive hero, at most three
focal points, and a 1–2 word hook. Skip the shot with `--no-hook`.

### Examples

```powershell
# Two scenes, ~25 s, only the elder and Ramu, gentle fable tone
python main.py --idea "A clever farmer shares the well water" --scenes 2 `
               --target-seconds 25 --cast elder_man,villager_ramu `
               --style "warm village fable for kids"

# Hindi, Devanagari subtitles + Hindi voices
python main.py --idea "बरगद के पेड़ के नीचे चालाक किसान" --lang hi

# Hinglish
python main.py --idea "A farmer ka clever plan" --lang hinglish

# Re-render an existing storyboard without the LLM
python main.py --storyboard stories/llm_storyboard.json --no-llm --force

# Fast art/pose check (no video encode)
python main.py --idea "test" --no-llm --preview-only

# Force the offline voice/art fallbacks
python main.py --idea "A village fable" --lang hi --no-xtts --no-ai-backgrounds
```

---

## Pipeline stages

```
main.py
  │
  ├─ story_planner.py     Ollama JSON-schema storyboard → validate → normalise
  │                       (invented cast, rich settings, moods, fallback story)
  │
  ├─ cast_manager.py      canonical cast names → draw missing rigs → assign a
  │     └─ voice_bank.py      unique XTTS speaker (gender/age aware), Kokoro
  │                           fallback
  │
  ├─ comfy_backgrounds.py  one Flux.2 Klein painting per scene from its English
  │                        setting + mood (ComfyUI auto-start, graceful fallback)
  │
  ├─ staging.py           ground the cast and spread overlapping figures
  │
  ├─ production.py        per-line TTS + Rhubarb + exact scene timing
  │     ├─ voice_engine.py    XTTS resident worker → Kokoro/SAPI fallback,
  │     │                     emotion styling, trim/normalise, pitch, pan
  │     └─ lipsync_engine.py  Rhubarb JSON cues, or energy viseme fallback
  │
  ├─ animator.py          puppet renderer → raw RGB frames → FFmpeg pipe
  │     ├─ AI background plate, or drawn plate + parallax foreground
  │     ├─ rig.json layers: body, head, eyes×2, mouth×9, arms×4 poses×2 sides
  │     ├─ blinking, breathing, talking head bob, gesture cross-fades
  │     ├─ age-aware figure height, contact shadows, mood grade + vignette
  │     └─ camera: static / zoom in / zoom out / pan left / pan right
  │
  ├─ audio_mixer.py       mood BGM + ambience bed + ducking + dialogue pan + SFX
  │
  ├─ subtitles.py         ASS export + shaped PNG cue overlays
  ├─ text_shaper.py       HarfBuzz shaping + FreeType raster (Devanagari-safe)
  │
  └─ video_assembler.py   xfade + acrossfade chain → cue overlay → NVENC
```

Everything between stages is a file on disk (`output/<slug>_work/`), so a
failed run can be resumed without redoing finished scenes.

---

## Output layout

```
output/
  demo_story.mp4                 final master
  demo_story.manifest.json       duration, streams, encoder, timings
  demo_work/
    storyboard.json              validated storyboard (cast, settings, moods)
    timeline.json                scene/clip timings and mouth-cue counts
    voices.json                  final cast → engine/speaker/pitch assignment
    voice_manifest.json          which voice each character used
    backgrounds/                 AI-painted plate per scene
    subtitles.ass
    cues/cue_001.png ...         shaped subtitle overlays burned into the master
    audio/                       one WAV per dialogue line (24 kHz mono)
    lipsync/                     one JSON per dialogue line
    scenes/scene_01.mp4|wav ...  per-scene clips (libx264 intermediate)
    stills/                      optional preview frames
    thumbnail.jpg
```

---

## Asset pack

Generated by `python -m src.asset_generator [--force]`:

```
assets/
  backgrounds/
    village_banyan_tree.png      + _fg.png  (parallax foreground grass)
    village_huts_day.png         + _fg.png
    vignette.png
  characters/
    elder_man/  villager_ramu/  villager_shyam/
      body.png  head.png  eyes_open.png  eyes_closed.png
      mouth_A..H.png  mouth_X.png
      arm_left_idle|wave|point|explain.png
      arm_right_idle|wave|point|explain.png
      rig.json
  audio/bgm/village_morning.wav  village_evening.wav
  audio/sfx/whoosh.wav  twinkle.wav  thud.wav
  fonts/Poppins-*.ttf  NotoSansDevanagari-*.ttf
```

### `rig.json` contract

```jsonc
{
  "canvas": [900, 1350],
  "head_anchor": [210, 96],
  "head_size": [480, 480],
  "body": "body.png",
  "head": "head.png",
  "eyes": { "open": "eyes_open.png", "closed": "eyes_closed.png" },
  "mouths": { "A": "mouth_A.png", "...": "...", "X": "mouth_X.png" },
  "arms": { "left": { "idle": "...", "wave": "...", "point": "...", "explain": "..." },
            "right": { "...": "..." } },
  "voice": { "en": "am_onyx", "hi": "hm_omega", "speed": 0.9, "pitch": 0.95 },
  "accent": "#E8A33D"
}
```

The animator positions a character by its **feet** (`y_pos`) and its
**horizontal centre** (`x_pos`), then scales it so the visible body is
`720 × scale` pixels tall at 1080p. That means a hand-drawn or AI-generated
replacement only has to respect the canvas and head anchor to drop in.

### Adding a character

The fast way — describe the character and let the factory draw the rig:

```powershell
# One character from a description
.\\.venv\\Scripts\\python.exe -m src.character_factory --name "Meera" `
    --desc "kind woman, green kurta, bun and bindi"

# Cast several at once (blank descriptions get archetypes)
.\\.venv\\Scripts\\python.exe -m src.character_factory --count 3 `
    --desc "plump merchant, maroon kurta, gold sash, curled moustache" `
    --desc "young guard, blue turban, red sash"

# See everything installed (starter + custom)
.\\.venv\\Scripts\\python.exe -m src.character_factory --list
```

The factory reads roles (elder, woman, boy, merchant, potter, guard, teacher…),
colours (turban / kurta / dhoti, in English, Roman Hindi or Devanagari), age,
beard and extras such as `bindi`, `tilak` and `shawl`. A child (`age="child"`)
gets a larger head, no bindi and no facial hair, and the animator shrinks the
whole figure, so the cast reads as a child next to adults. It reuses
`asset_generator.build_character`, so the rig contract, canvas and voice
metadata are identical to the starters. It never overwrites the three starter
folders, and identical descriptions are reused instead of redrawn.

Every character folder also carries a `description` and `custom: true` in its
`rig.json`, which the dashboard shows on the cast card and the LLM prompt uses
as the character's blurb.

For Hindi, a character gets a `display_hi` name so fallback dialogue reads in
Devanagari: role-named characters become `व्यापारी`, `कुम्हार`, `सिपाही`… and a
name written in Devanagari is kept as-is. A Latin proper name such as `Meera`
stays Latin in Hindi fallback text — pass `--display "मीरा"` if you want
Devanagari (the LLM path writes its own names).

### AI character sheets (ComfyUI + Flux.2)

If a local ComfyUI is installed with Flux.2 Klein, the factory can draw a whole
character from a sentence and slice it into the same rig format:

```powershell
# One AI character (ComfyUI starts automatically if it is not running)
.\\.venv\\Scripts\\python.exe -m src.comfy_characters --name "ai_vikram" `
    --display "Vikram" --desc "plump merchant, red turban, curled moustache" `
    --gender male --age middle

# Slice a sheet you already have (no GPU needed) — handy for testing
.\\.venv\\Scripts\\python.exe -m src.comfy_characters --sheet output\\sheets\\vikram.png `
    --name "ai_vikram" --desc "plump merchant" --gender male --out assets\\characters\\ai_vikram

# Slicer self-test: synthesises a sheet, cuts it, writes output\\selftest\\preview.png
.\\.venv\\Scripts\\python.exe -m src.comfy_characters --self-test
```

Enable it for normal casting with `CSP_AI_CHARACTERS=1`, with
`--ai-characters` on the film CLI, or with the **AI characters (3/4 sheets)**
toggle in the dashboard. It stays opt-in so a machine without a GPU can still
draw instantly. When generation fails, or the sheet breaks the rig contract,
the factory falls back to the drawn rig unless `ai_strict=True`.

Existing rigs are reused by name, so an earlier hand-drawn cast keeps its
frontal art even when AI is on. Pass `--repaint-characters` (or keep **Repaint
hand-drawn cast** ticked in the dashboard) to replace those rigs with 3/4
sheets; the old folder is copied to `output/character_backups/<name>-<stamp>`
first.

How a sheet becomes a rig:

1. Flux.2 Klein draws one 3/4-view full body on chroma green
   (`AI_CHARACTER_WIDTH` × `AI_CHARACTER_HEIGHT`, default 832×1216). With
   `--init-image` the exact stage pose is used as an img2img base, and a
   ControlNet OpenPose/Depth graph is used when `CSP_COMFY_CHAR_CONTROLNET`
   points at an installed model. The sheet must face right: the animator
   mirrors it to turn the character left, so a near-frontal face makes the
   staged turn read as if the character is looking at the camera.
2. The background is keyed out (green or white, with a spill-safe fringe) and
   the head, neck, shoulders, torso and any detached arms are measured from the
   alpha profile.
3. The head is cropped into the 480 px box and the model's face is kept. The
   slicer looks for the eyes (a dark pupil inside a white sclera, falling back
   to the whites themselves when long hair swallows a pupil) and for a grin's
   teeth, then adds only what the animator needs: a feathered blink patch with
   a lash line over the real eyes, and the nine `mouth_*` layers placed on the
   real mouth (shapes `A`/`X` are transparent so the drawn closed mouth shows).
   The moustache is cut out of the face and pasted back on top of every open
   mouth, so talking never erases it. If no eyes can be found, the rig falls
   back to a fully repainted vector face.
4. The body and head are aligned to `head_anchor`/`head_size`, so
   `rig.json`, the animator and the dashboard treat it exactly like a drawn
   character.
5. The rig borrows a cloned reference WAV from a starter of the same gender
   (`viraj_kisan`, `anita_behen`, …), so the cast manager can keep the new
   character on Chatterbox instead of dropping to a stock XTTS speaker.

Limits worth knowing:

- The model often paints the arms into the kurta. When the arms are not
  separate connected components the slicer keeps them on the body and writes
  empty `arm_*` layers (`arms_separable: false` in `rig.json`), so the
  character animates head, eyes and mouth but does not gesture. Asking for
  "arms away from the body" in `--desc` sometimes helps.
- A head between 20 % and 45 % of the figure height is accepted; anything else
  is rejected (or forced with `--allow-any`).
- ControlNet needs real OpenPose/Depth models in
  `C:\AI\comfyui\models\controlnet`; without them the graph is skipped.

Settings: `CSP_AI_CHARACTERS`, `CSP_CHAR_WIDTH`, `CSP_CHAR_HEIGHT`,
`CSP_CHAR_STEPS`, `CSP_CHAR_SEED`, `CSP_CHAR_DENOISE`, `CSP_CHAR_RETRIES`,
`CSP_CHAR_CONTROLNET` — see `src/config.py`.

Manual route:

1. Create `assets/characters/<name>/` with the layers above.
2. Write a `rig.json` (copy an existing one and edit).
3. Add the name to `VOICE_CATALOG` in `src/config.py` (or rely on `rig.json`).
4. The planner automatically sees it through `config.available_characters()`.

To remove a generated character, delete its folder under
`assets/characters/`. Nothing else references it by name.

### Adding a background

Drop a 1920×1080 PNG into `assets/backgrounds/` (optionally a matching
`_fg.png`). It appears in `config.available_backgrounds()` immediately. These
drawn plates are also the fallback when ComfyUI is unavailable.

### AI backgrounds

When ComfyUI is running (or can be started from `C:/AI/comfyui`), each scene's
free-text `setting` and `mood` become one Flux.2 Klein GGUF prompt. The painted
plate is copied into `<workdir>/backgrounds/` and used for that scene; the cast
is composited on top with contact shadows and age-aware sizing. If painting
fails, the scene falls back to its drawn plate without stopping the job. Use
`--no-ai-backgrounds` to skip the stage entirely.

Configure paths and model files with `CSP_COMFY_DIR`, `CSP_COMFYUI_URL`,
`CSP_COMFY_UNET`, `CSP_COMFY_CLIP`, `CSP_COMFY_VAE`, plus `CSP_BG_WIDTH` and
`CSP_BG_HEIGHT`; XTTS lives under `CSP_XTTS_HOME`.

Ollama is started automatically when the LLM is needed and the server is not
already running (`src/ollama_manager.py` finds `ollama.exe` on `PATH` or in the
usual install folders and launches `ollama serve`). Set
`CSP_OLLAMA_AUTOSTART=0` to disable that, `CSP_OLLAMA_BIN` to point at a
specific executable, or `CSP_OLLAMA_START_TIMEOUT` (default `45` seconds) to
change the warm-up wait. The dashboard also starts it when the page loads, so
the model menu fills in.

### Story writer: Gemini first, Ollama fallback

If `GEMINI_API_KEY` is set, the planner asks Gemini for the storyboard before
it touches Ollama. Gemini writes noticeably better Hindi and usually answers in
15-40 seconds, so the small local model is only started when Gemini is missing,
busy, out of quota or unreachable. The built-in story remains the last resort.

`src/gemini_client.py` reads the key from the environment first, then from
`C:\AI\story-to-youtube-new\.env` (override with `CSP_GEMINI_ENV`), so the same
free key can be shared between both projects. Only text is requested; images,
voices and video stay local.

| Setting | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | from the env file | free key from https://aistudio.google.com/apikey |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | preferred text model |
| `CSP_GEMINI_TIMEOUT` | `180` | seconds per request |
| `CSP_STORY_PROVIDER` | `auto` | `auto`, `gemini` or `ollama` |
| `--provider` | `auto` | per-run override of the same choice |

The dashboard shows the active writer in the engine pill (`gemini · model` or
`ollama · model`); **New ideas** uses the same order. If Gemini fails mid-story,
the run falls back to Ollama and logs a warning instead of losing the render.

### Music, ambience and SFX

Each storyboard scene carries a `mood` and an `ambience`. `config.MOOD_PALETTE`
maps the mood to a BGM track, an ambience bed and a punctuation SFX, so a tense
well scene sounds different from a festive ending. All beds are synthesized
locally by `asset_generator.py` (nine BGM moods, nine ambience beds and eleven
SFX).

---

## Storytime look

`--storytime` (or the **Storytime look** switch in the dashboard) turns a
storyboard into the single-narrator cutout format:

- one narrator voice reads every role (first woman who speaks, or the
  character named in the storyboard's `narrator` field),
- the camera holds a waist-up two-shot instead of cutting to close-ups,
- characters turn toward whoever is speaking (and speakers turn toward the
  person they answer), so a conversation is staged face to face,
- mouths follow the nine Preston-Blair visemes from the rig's mouth layers at
  roughly 3 changes per second.

It can also be baked into a storyboard with `"storytime": true`. Blinks,
gesture swaps and head tilts already run in both modes.

## Narration

New stories are written with a storyteller. Every scene carries one or two
`narration` lines, which one off-screen narrator voice reads before the
characters speak:

```json
"narration": [
  "उस सुबह अंजली ने रसोई में एक और थाली रखी देखी।"
]
```

The narrator is the character named in `"narrator"`, otherwise the first woman
who speaks. Narration is never staged as a character: no body, no mouth
animation, and its subtitle is italic with no speaker tag. Turn it off with
`--no-narration` or the dashboard's **Narrator tells the story** switch.

## Languages and voices

The cast is invented per story. `cast_manager.py` gives every character a
unique voice for the requested language:

| Engine | How it is used |
| XTTS v2 (preferred) | 58 built-in speaker latents plus your cloned reference voices; deterministic gender/age-aware casting picks a different voice for every character in a story and reuses the same voice for recurring characters |
| Kokoro 82M ONNX | fallback; two Hindi voices per gender, so extra characters get a distinct pitch/speed offset |
| Windows SAPI | last-resort fallback if neither voice bank is available |

The XTTS model runs in a resident worker (`src/xtts_worker.py`) inside the
XTTS-WebUI venv, so the model is loaded once per job instead of once per line.
Hindi needs a tokenizer limit that the installed Coqui build omits; the worker
sets `char_limits["hi"]` at start-up.

`voices.json` in the work directory records the final assignment:
`engine`, `speaker`, `speaker_wav`, `gender`, `age`, `speed` and `pitch` per
character, and the same data appears in the master manifest. Override a voice
for one run with `--voices-file` or from the dashboard.

### Cloned voices

Every WAV in the XTTS-WebUI `speakers` folder becomes a casting candidate.
`assets/voices/custom_speakers.json` gives them a friendly name and the gender
and age they were recorded for:

```json
{
  "voices": [
    { "name": "Viraj", "file": "Viraj.wav", "gender": "male", "age": "young" },
    { "name": "Dadaji", "file": "Dadaji.wav", "gender": "male", "age": "elder" }
  ]
}
```

Casting prefers a cloned voice when its gender and age match the character,
uses each voice at most once per story, and falls back to the 58 built-in
latents for other roles. Unlisted WAVs are auto-discovered (gender/age inferred
from the filename). In the dashboard the clones appear under **My cloned
voices** in every character's speaker menu. Set `CSP_CUSTOM_VOICES=0` to cast
from the built-in latents only, or `CSP_XTTS_SPEAKERS` if the speaker folder
lives somewhere else.

Hinglish uses English voices unless a line is written in Devanagari, in which
case it switches to Hindi. Emotion nudges speed and pitch (e.g. `excited` +8 %
speed, `sad` −8 %). Pitch is applied with FFmpeg `rubberband` when available,
otherwise an `asetrate`/`atempo` fallback.

---

## Lip sync

Rhubarb runs with `-r phonetic` and exports JSON. The nine Preston-Blair
shapes map directly to the rig's mouth images:

```
A  closed / MBP        E  slightly open
B  slightly open       F  teeth on lip
C  open                G  fricative
D  wide open           H  wide with teeth
X  idle / rest
```

If Rhubarb is missing or fails, `lipsync_engine.py` estimates visemes from
short-time RMS energy and spectral centroid at 30 fps and writes the same JSON
shape, so downstream code is unaffected.

## Voice check

Every dialogue and narration line passes through `audio_qc.py` after synthesis
(and again when a cached take is reused). It measures the finished WAV and only
rebuilds it when a real artefact is present:

| Defect | Detection | Repair |
|---|---|---|
| broadband hiss | `astats` noise floor above −42 dB | `afftdn` tied to the measured floor |
| mains hum | steady 50/60 Hz sine (least-squares projection) | narrow notches at the tone and its octave |
| DC offset | mean not on zero | 35 Hz high-pass |
| clipping | flat tops near full scale | reported only (the take must be re-synthesised) |

Breaths, plosives and fricatives are left alone. A clean line is not re-encoded
at all; a repair keeps the exact sample count and restores the original
dialogue level, and is rolled back if it does not measurably improve the file.
The run summary is logged (`Voice check: 2 of 5 lines cleaned (noise ×2)`) and
written to `work/audio/voice_check.json`.

Tune it with `CSP_VOICE_NOISE_CHECK=0` (off), `CSP_VOICE_NOISE_FLOOR` (dB),
`CSP_VOICE_HUM` (dB), `CSP_VOICE_DC` and `CSP_VOICE_CLIP`. To check or clean an
existing workdir by hand:

```powershell
.\.venv\Scripts\python.exe -m src.audio_qc output\dashboard_story_work\audio
```

---

## Subtitles

`subtitles.py` writes two things:

1. an **ASS file** (`work/subtitles.ass`) for editing/export, and
2. one **transparent PNG per cue** (`work/cues/cue_NNN.png`) that is actually
   burned in.

Burn-in goes through the PNGs because neither this FFmpeg's libass build nor
stock Pillow performs complex-script shaping: Devanagari matras landed on
dotted circles and `क्ष` never formed a conjunct. `text_shaper.py` shapes each
line with HarfBuzz (`uharfbuzz`) and rasterises the glyphs with FreeType
(`freetype-py`), so conjuncts, reordered matras and the Devanagari bold face all
render correctly. Each cue gets a rounded translucent plate, a speaker tag in
the character's accent colour, and a soft drop shadow; the assembler fades the
overlay in/out over 0.14 s and composites it over the crossfaded timeline.

Disable with `--no-subtitles`.

---

## Performance on the audited machine

| Stage | Throughput |
|---|---|
| Storyboard (qwen2.5-coder:7b) | ~17–20 s for 3 scenes |
| TTS | ~0.35–0.41× real time per line |
| Rhubarb | ~1–2 s per line |
| Frame render | ~0.11 s/frame at 1080p30 (~8 fps) |
| Subtitle overlays | ~0.1 s per cue, then 4–17 s of NVENC assembly |
| Final encode | NVENC, faster than real time |

A 30-second, 3-scene story takes ~2 min 40 s end to end on the RTX 3060 Ti /
Ryzen 5 5600X (43 s story: 3 min 30 s). Re-runs with existing scene clips only
redo assembly (~6 s).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Executable not found: ffmpeg` | put FFmpeg on `PATH`, or set it in `src/config.py` |
| `Kokoro model not found` | run `setup.ps1`, or place the ONNX file in `models\kokoro\` |
| LLM storyboard rejected | the pipeline auto-starts Ollama; check `ollama list`, or set `CSP_OLLAMA_BIN` if it is not in a standard folder |
| Hindi text shows as boxes | confirm `assets/fonts/NotoSansDevanagari-*.ttf` exists, and that `uharfbuzz` + `freetype-py` are installed |
| NVENC fails | pass `--encoder libx264` (auto-detection normally handles this) |
| Arms pop between poses | expected: gesture cross-fades last ~0.3 s |
| Scene re-uses old audio | pass `--force` after editing a storyboard |

Logs are written to `logs/run_<timestamp>.log`.

---

## Local-only guarantees

* No HTTP calls except to local services: `127.0.0.1:11434` (Ollama) and
  `127.0.0.1:8188` (ComfyUI).
* Downloads happen only in `setup.ps1` / `bootstrap.py`, never during a render.
* Models are read from local paths; the pipeline works with the network
  unplugged once set up.

---

## Project layout

```
cartoon-story-pipeline/
  main.py                 CLI
  dashboard.py            local web UI + job runner (stdlib HTTP server)
  templates/dashboard.html  single-file front-end, no CDN
  bootstrap.py            dependency/model/asset installer
  setup.ps1               PowerShell wrapper
  requirements.txt
  SYSTEM_AUDIT.md         hardware/software audit and decisions
  src/
    config.py             paths, voices, encoders, subtitle style
    schemas.py            pydantic storyboard models + Ollama JSON schema
    utils.py              logging, ffprobe, encoder probing, downloads
    art.py                supersampled Pillow drawing primitives
    asset_generator.py    backgrounds, character rigs, BGM/SFX
    character_factory.py  description -> new layered character rigs
    story_planner.py      Ollama director + deterministic fallback
    ollama_manager.py     on-demand local Ollama start + readiness wait
    cast_manager.py       dynamic cast creation, canonical names, voice casting
    voice_bank.py         deterministic unique speaker selection
    xtts_worker.py        resident XTTS worker process
    xtts_engine.py        client for the resident worker
    comfy_backgrounds.py  ComfyUI client + Flux.2 background workflow
    staging.py            grounding and non-overlapping stage layout
    voice_engine.py       XTTS/Kokoro/SAPI routing, emotion styling
    lipsync_engine.py     Rhubarb + energy fallback
    production.py         TTS/viseme orchestration and scene timing
    audio_qc.py           voiceover check: hiss/hum/DC repair, clip report
    timeline.py           dataclasses for timed clips/scenes
    animator.py           1080p puppet renderer + FFmpeg pipe
    audio_mixer.py        mood BGM, ambience, ducking, dialogue panning, SFX
    subtitles.py          ASS export + cue overlays
    text_shaper.py        HarfBuzz shaping + FreeType raster for subtitles
    video_assembler.py    xfade/acrossfade + overlay burn-in + final encode
  scripts/preview_assets.py   contact sheet for the art pack
  scripts/make_contact_sheet.py  sample frames from a finished video
  scripts/rebuild_mouths.py   re-bake every rig's nine mouth layers from draw_mouth
  stories/                saved storyboards and sample ideas
  assets/ models/ bin/ output/ logs/
```
