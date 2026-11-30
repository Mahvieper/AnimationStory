"""Central configuration for the local cartoon story pipeline.

All paths are derived from the project root so the pipeline can be moved.
Existing model caches are reused where possible; nothing is downloaded at
import time.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
BACKGROUNDS_DIR = ASSETS_DIR / "backgrounds"
CHARACTERS_DIR = ASSETS_DIR / "characters"
VOICES_DIR = ASSETS_DIR / "voices"
AUDIO_DIR = ASSETS_DIR / "audio"
BGM_DIR = AUDIO_DIR / "bgm"
AMBIENCE_DIR = AUDIO_DIR / "ambience"
SFX_DIR = AUDIO_DIR / "sfx"
FONTS_DIR = ASSETS_DIR / "fonts"
MODELS_DIR = BASE_DIR / "models"
BIN_DIR = BASE_DIR / "bin"
OUTPUT_DIR = BASE_DIR / "output"
STORIES_DIR = BASE_DIR / "stories"
LOGS_DIR = BASE_DIR / "logs"
SRC_DIR = BASE_DIR / "src"

PIPELINE_VERSION = "1.0.0"
PIPELINE_NAME = "Cartoon Story Pipeline"

# ---------------------------------------------------------------------------
# Video / render defaults
# ---------------------------------------------------------------------------
VIDEO_WIDTH = int(os.environ.get("CSP_WIDTH", "1920"))
VIDEO_HEIGHT = int(os.environ.get("CSP_HEIGHT", "1080"))
FPS = int(os.environ.get("CSP_FPS", "30"))
TRANSITION_SECONDS = float(os.environ.get("CSP_TRANSITION", "0.6"))
SCENE_INTRO_PAD = 1.1
SCENE_OUTRO_PAD = 0.75
DEFAULT_PAUSE_BEFORE = 0.18
DEFAULT_PAUSE_AFTER = 0.35
MAX_SCENE_SECONDS = float(os.environ.get("CSP_MAX_SCENE_SECONDS", "45"))
# A 6-minute story needs eight ~45 s scenes; the storyboard writer, schema and
# dashboard all read this cap so longer films stay possible.
MAX_SCENES = int(os.environ.get("CSP_MAX_SCENES", "8"))

# Character placement: a scale of 1.0 means this many pixels of visible
# character height at 1080p.  Keeps the cast readable without filling frame.
CHARACTER_BASE_HEIGHT = 720.0

# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
PREFERRED_ENCODERS = ("h264_nvenc", "h264_amf", "h264_qsv", "libx264")
INTERMEDIATE_CRF = "16"
FINAL_CQ = "19"
FINAL_BITRATE = "12M"

# ---------------------------------------------------------------------------
# AI backgrounds (ComfyUI + Flux.2 Klein GGUF)
# ---------------------------------------------------------------------------
COMFYUI_URL = os.environ.get("CSP_COMFYUI_URL", "http://127.0.0.1:8188")
if not COMFYUI_URL.startswith("http"):
    COMFYUI_URL = "http://" + COMFYUI_URL
COMFYUI_DIR = next(
    (
        path
        for path in (
            Path(os.environ["CSP_COMFY_DIR"]) if os.environ.get("CSP_COMFY_DIR") else None,
            Path("C:/AI/comfyui"),
            Path("C:/ComfyUI_windows_portable"),
        )
        if path is not None and path.is_dir() and (path / "main.py").exists()
    ),
    None,
)
COMFYUI_PYTHON = (
    COMFYUI_DIR / ".venv" / "Scripts" / "python.exe" if COMFYUI_DIR else None
)
COMFYUI_AUTOSTART = os.environ.get("CSP_COMFY_AUTOSTART", "1") not in {"0", "false", "no"}
COMFYUI_TIMEOUT = int(os.environ.get("CSP_COMFY_TIMEOUT", "600"))
AI_BACKGROUNDS = os.environ.get("CSP_AI_BACKGROUNDS", "1") not in {"0", "false", "no"}
AI_BACKGROUND_WIDTH = int(os.environ.get("CSP_BG_WIDTH", "1536"))
AI_BACKGROUND_HEIGHT = int(os.environ.get("CSP_BG_HEIGHT", "864"))
AI_BACKGROUND_STEPS = int(os.environ.get("CSP_BG_STEPS", "6"))
AI_BACKGROUND_SEED = int(os.environ.get("CSP_BG_SEED", "20261127"))
AI_BACKGROUND_STYLE = (
    "flat 2D vector cartoon background art for a family-friendly Indian village "
    "animated film, clean bold shapes, soft painterly light, warm terracotta, "
    "mustard and teal palette, storybook illustration, wide cinematic establishing "
    "shot, empty background plate, clear open ground band across the bottom third, "
    "no people, no characters, no text, no watermark"
)
COMFY_UNET = os.environ.get("CSP_COMFY_UNET", "flux-2-klein-4b-Q4_K_M.gguf")
COMFY_CLIP = os.environ.get("CSP_COMFY_CLIP", "Qwen3-4B-Q4_K_M.gguf")
COMFY_CLIP_TYPE = os.environ.get("CSP_COMFY_CLIP_TYPE", "flux2")
COMFY_VAE = os.environ.get("CSP_COMFY_VAE", "flux2-vae.safetensors")
AI_BACKGROUND_RETRIES = int(os.environ.get("CSP_BG_RETRIES", "2"))

# ---------------------------------------------------------------------------
# AI character rigs (ComfyUI + Flux.2)
# ---------------------------------------------------------------------------
# Off by default: auto-cast stays instant with the hand-drawn rigs.  Set
# CSP_AI_CHARACTERS=1 to let new characters be painted by the local model.
AI_CHARACTERS = os.environ.get("CSP_AI_CHARACTERS", "0") not in {"0", "false", "no"}
AI_CHARACTER_WIDTH = int(os.environ.get("CSP_CHAR_WIDTH", "832"))
AI_CHARACTER_HEIGHT = int(os.environ.get("CSP_CHAR_HEIGHT", "1216"))
AI_CHARACTER_STEPS = int(os.environ.get("CSP_CHAR_STEPS", "8"))
AI_CHARACTER_SEED = int(os.environ.get("CSP_CHAR_SEED", "20261129"))
AI_CHARACTER_DENOISE = float(os.environ.get("CSP_CHAR_DENOISE", "0.78"))
AI_CHARACTER_RETRIES = int(os.environ.get("CSP_CHAR_RETRIES", "2"))
# Optional ControlNet (OpenPose/Depth) checkpoint name in ComfyUI's models dir.
COMFY_CHAR_CONTROLNET = os.environ.get("CSP_CHAR_CONTROLNET", "").strip()

# ---------------------------------------------------------------------------
# Local LLM (Ollama)
# ---------------------------------------------------------------------------
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
LLM_MODEL_PREFERENCE = [
    os.environ.get("CSP_LLM_MODEL", "").strip(),
    "qwen3:8b",
    "qwen2.5-coder:7b",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "qwen2:1.5b",
    "llama3.1:8b",
]
LLM_TIMEOUT = int(os.environ.get("CSP_LLM_TIMEOUT", "600"))
LLM_TEMPERATURE = float(os.environ.get("CSP_LLM_TEMPERATURE", "0.65"))
LLM_NUM_CTX = int(os.environ.get("CSP_LLM_CTX", "8192"))
# Thinking models (qwen3, deepseek-r1) spend the whole token budget on a hidden
# reasoning trace and blow past the request timeout.  Off by default; set
# CSP_LLM_THINK=1 to let the model reason first.
LLM_THINK = os.environ.get("CSP_LLM_THINK", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
# Launch a local Ollama server automatically when a story needs the LLM.
OLLAMA_AUTOSTART = os.environ.get("CSP_OLLAMA_AUTOSTART", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
OLLAMA_START_TIMEOUT = float(os.environ.get("CSP_OLLAMA_START_TIMEOUT", "45"))


# ---------------------------------------------------------------------------
# Optional cloud text model (Gemini free tier), used before Ollama
# ---------------------------------------------------------------------------
def _dotenv_value(path: Path, key: str) -> str:
    """Read one ``KEY=value`` line without importing a dotenv package."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    return ""


# The sibling story-to-youtube project already holds a working free key; reuse
# it instead of asking for the same secret twice.  CSP_GEMINI_ENV points the
# lookup somewhere else, and a real environment variable always wins.
GEMINI_ENV_FILE = Path(
    os.environ.get("CSP_GEMINI_ENV", r"C:\AI\story-to-youtube-new\.env")
)
GEMINI_API_KEY = (
    os.environ.get("GEMINI_API_KEY", "").strip()
    or _dotenv_value(GEMINI_ENV_FILE, "GEMINI_API_KEY")
).strip()
GEMINI_MODEL = (
    os.environ.get("GEMINI_MODEL", "").strip()
    or _dotenv_value(GEMINI_ENV_FILE, "GEMINI_MODEL")
    or "gemini-3.1-flash-lite"
).strip()
GEMINI_TIMEOUT = float(os.environ.get("CSP_GEMINI_TIMEOUT", "180"))
# auto = Gemini first, then Ollama; gemini = only Gemini; ollama = local only.
STORY_PROVIDER = (os.environ.get("CSP_STORY_PROVIDER", "auto") or "auto").strip().lower()
if STORY_PROVIDER not in {"auto", "gemini", "ollama"}:
    STORY_PROVIDER = "auto"

# ---------------------------------------------------------------------------
# YouTube upload (optional)
# ---------------------------------------------------------------------------
# Two files live outside git: the OAuth client the user creates once in Google
# Cloud Console, and the refresh token written by scripts/youtube_auth.py (or
# the dashboard's Connect button).
SECRETS_DIR = BASE_DIR / "secrets"
YOUTUBE_CLIENT_SECRET = Path(
    os.environ.get("CSP_YOUTUBE_CLIENT_SECRET", str(SECRETS_DIR / "youtube_client_secret.json"))
)
YOUTUBE_TOKEN = Path(
    os.environ.get("CSP_YOUTUBE_TOKEN", str(SECRETS_DIR / "youtube_token.json"))
)
YOUTUBE_PRIVACY = (os.environ.get("CSP_YOUTUBE_PRIVACY", "public") or "public").strip().lower()
if YOUTUBE_PRIVACY not in {"public", "unlisted", "private"}:
    YOUTUBE_PRIVACY = "public"
YOUTUBE_CATEGORY = (os.environ.get("CSP_YOUTUBE_CATEGORY", "24") or "24").strip()
# Opt-in: upload straight after a render without visiting the publish page.
# The normal path is Finalize → upload, so this defaults to off.
YOUTUBE_AUTO_UPLOAD = os.environ.get("CSP_YOUTUBE_AUTO_UPLOAD", "0").strip().lower() not in {
    "0",
    "false",
    "no",
}

# ---------------------------------------------------------------------------
# Local TTS (Kokoro ONNX)
# ---------------------------------------------------------------------------
def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        try:
            if path and path.exists():
                return path
        except OSError:
            continue
    return None


KOKORO_MODEL = _first_existing(
    [
        MODELS_DIR / "kokoro" / "kokoro-v1.0.onnx",
        Path("F:/AI/kokoro/kokoro-v1.0.onnx"),
        Path("F:/kokoro/kokoro-v1.0.onnx"),
    ]
)
KOKORO_VOICES = _first_existing(
    [
        MODELS_DIR / "kokoro" / "voices-v1.0.bin",
        Path("F:/AI/kokoro/voices-v1.0.bin"),
    ]
)
KOKORO_SAMPLE_RATE = 24000

# ---------------------------------------------------------------------------
# Natural multilingual voices (Coqui XTTS v2, already installed locally)
# ---------------------------------------------------------------------------
XTTS_HOME = next(
    (
        path
        for path in (
            Path(os.environ["CSP_XTTS_HOME"]) if os.environ.get("CSP_XTTS_HOME") else None,
            Path("F:/Voice/xtts-webui"),
        )
        if path is not None and path.is_dir()
    ),
    None,
)
XTTS_PYTHON = (
    XTTS_HOME / "venv" / "Scripts" / "python.exe" if XTTS_HOME else None
)
XTTS_MODEL_DIR = (
    next(
        (
            path
            for path in (
                XTTS_HOME / "models" / "v2.0.3",
                XTTS_HOME / "models" / "v2.0.2",
                XTTS_HOME / "models" / "v2.0.1",
            )
            if (path / "model.pth").exists()
        ),
        None,
    )
    if XTTS_HOME
    else None
)
XTTS_WORKER = SRC_DIR / "xtts_worker.py"
XTTS_ENABLED = bool(
    XTTS_PYTHON
    and XTTS_PYTHON.exists()
    and XTTS_MODEL_DIR
    and XTTS_WORKER.exists()
)
XTTS_DEVICE = os.environ.get("CSP_XTTS_DEVICE", "cuda")
XTTS_TIMEOUT = int(os.environ.get("CSP_XTTS_TIMEOUT", "600"))

# ---------------------------------------------------------------------------
# Chatterbox Multilingual (preferred when installed)
# ---------------------------------------------------------------------------
# A dedicated venv keeps Chatterbox's pinned torch/transformers stack away
# from the pipeline's own environment.  Install with:
#   python -m venv .venv-chatterbox
#   .venv-chatterbox\Scripts\pip install chatterbox-tts
CHATTERBOX_HOME = next(
    (
        path
        for path in (
            Path(os.environ["CSP_CHATTERBOX_HOME"])
            if os.environ.get("CSP_CHATTERBOX_HOME")
            else None,
            BASE_DIR / ".venv-chatterbox",
        )
        if path is not None and (path / "Scripts" / "python.exe").exists()
    ),
    None,
)
CHATTERBOX_PYTHON = (
    CHATTERBOX_HOME / "Scripts" / "python.exe" if CHATTERBOX_HOME else None
)
CHATTERBOX_WORKER = SRC_DIR / "chatterbox_worker.py"
CHATTERBOX_ENABLED = bool(
    CHATTERBOX_PYTHON
    and CHATTERBOX_PYTHON.exists()
    and CHATTERBOX_WORKER.exists()
)
CHATTERBOX_DEVICE = os.environ.get("CSP_CHATTERBOX_DEVICE", "cuda")
CHATTERBOX_TIMEOUT = int(os.environ.get("CSP_CHATTERBOX_TIMEOUT", "900"))

TTS_MODE = os.environ.get("CSP_TTS", "auto").strip().lower()
# auto | chatterbox | xtts | kokoro
KOKORO_SAMPLE_RATE = 24000

# ---------------------------------------------------------------------------
# Custom reference voices
# ---------------------------------------------------------------------------
# Cloned voices are reference WAVs saved in the XTTS ``speakers`` folder.  A
# small manifest (assets/voices/custom_speakers.json) names them and records
# the gender/age casting should match; unlisted WAVs are auto-discovered.
CUSTOM_VOICES = os.environ.get("CSP_CUSTOM_VOICES", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
CUSTOM_SPEAKERS_FILE = VOICES_DIR / "custom_speakers.json"
CUSTOM_SPEAKERS_DIR = (
    Path(os.environ["CSP_XTTS_SPEAKERS"])
    if os.environ.get("CSP_XTTS_SPEAKERS")
    else (XTTS_HOME / "speakers" if XTTS_HOME else None)
)

# Per-run voice overrides (set from the CLI/dashboard). Applied on top of the
# catalogue and rig.json, so a UI pick always wins for the current job.
VOICE_OVERRIDES: dict[str, dict] = {}
VOICE_FIELDS = (
    "display_name",
    "display_hi",
    "voice_en",
    "voice_hi",
    "xtts_speaker",
    "xtts_speaker_wav",
    "voice_engine",
    "engine_override",
    "gender",
    "age",
    "speed",
    "pitch",
    "accent",
)


def set_voice_overrides(overrides: dict[str, dict] | None) -> None:
    VOICE_OVERRIDES.clear()
    for name, values in (overrides or {}).items():
        if isinstance(values, dict):
            VOICE_OVERRIDES[str(name)] = dict(values)

# Full v1.0 voice catalogue (subset used by the three starter villagers).
VOICE_CATALOG = {
    "elder_man": {
        "display_name": "Elder Man",
        "display_hi": "बाबा",
        "voice_en": "am_onyx",
        "voice_hi": "hm_omega",
        "xtts_speaker": "Kumar Dahl",
        "voice_engine": "auto",
        "gender": "male",
        "age": "elder",
        "speed": 0.90,
        "pitch": 0.90,
        "accent": "#E8A33D",
    },
    "villager_ramu": {
        "display_name": "Ramu",
        "display_hi": "रामू",
        "voice_en": "am_adam",
        "voice_hi": "hm_psi",
        "xtts_speaker": "Viktor Eka",
        "voice_engine": "auto",
        "gender": "male",
        "age": "young",
        "speed": 1.06,
        "pitch": 1.04,
        "accent": "#4FB3A9",
    },
    "villager_shyam": {
        "display_name": "Shyam",
        "display_hi": "श्याम",
        "voice_en": "am_michael",
        "voice_hi": "hm_psi",
        "xtts_speaker": "Andrew Chipper",
        "voice_engine": "auto",
        "gender": "male",
        "age": "young",
        "speed": 1.02,
        "pitch": 1.08,
        "accent": "#7FA7E8",
    },
    "meera": {
        "display_name": "Meera",
        "display_hi": "मीरा",
        "voice_en": "af_heart",
        "voice_hi": "hf_alpha",
        "xtts_speaker": "Ana Florence",
        "voice_engine": "auto",
        "gender": "female",
        "age": "young",
        "speed": 1.02,
        "pitch": 1.06,
        "accent": "#E4695F",
    },
    "merchant": {
        "display_name": "Merchant",
        "display_hi": "व्यापारी",
        "voice_en": "am_onyx",
        "voice_hi": "hm_omega",
        "xtts_speaker": "Gilberto Mathias",
        "voice_engine": "auto",
        "gender": "male",
        "age": "middle",
        "speed": 0.98,
        "pitch": 0.95,
        "accent": "#C9A227",
    },
}

# ---------------------------------------------------------------------------
# Dialogue polish / lip-sync
# ---------------------------------------------------------------------------
# Bump when the voice chain changes so cached lines are re-synthesised and
# cached scene clips (which mux the dialogue) are rebuilt.
VOICE_REVISION = "chatterbox-2"
VOICE_POLISH = os.environ.get("CSP_VOICE_POLISH", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
# Chatterbox reads Hindi a touch slowly.  A small global lift keeps dialogue
# lively; each character's ``speed`` still multiplies on top of it.
CHATTERBOX_TEMPO = float(os.environ.get("CSP_CHATTERBOX_TEMPO", "1.06"))
VOICE_TARGET_RMS_DB = -18.0
VOICE_PEAK_DB = -1.5
VOICE_HIGHPASS_HZ = 75
# Voice check: every synthesised line is measured for artefacts the local TTS
# engines sometimes leave (a steady hiss, mains hum, DC offset, clipping) and
# repaired only when something is actually wrong.
VOICE_NOISE_CHECK = os.environ.get("CSP_VOICE_NOISE_CHECK", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
VOICE_NOISE_FLOOR_DB = float(os.environ.get("CSP_VOICE_NOISE_FLOOR", "-42"))
VOICE_HUM_DB = float(os.environ.get("CSP_VOICE_HUM", "-30"))
VOICE_DC_OFFSET = float(os.environ.get("CSP_VOICE_DC", "0.004"))
VOICE_CLIP_RATIO = float(os.environ.get("CSP_VOICE_CLIP", "0.0005"))
# Rhubarb's phonetic recogniser is English-only.  Hindi lines use the
# language-agnostic energy visemes, and English lines fall back automatically
# when the recognised cues do not follow the waveform.
LIPSYNC_MIN_CORRELATION = 0.45

# Emotion -> (speed multiplier, pitch multiplier)
EMOTION_STYLE = {
    "neutral": (1.00, 1.00),
    "happy": (1.05, 1.02),
    "excited": (1.08, 1.03),
    "sad": (0.92, 0.97),
    "angry": (1.03, 0.96),
    "wise": (0.92, 0.96),
    "worried": (0.95, 0.99),
    "surprised": (1.06, 1.04),
    "calm": (0.95, 0.99),
    "playful": (1.06, 1.03),
}

# ---------------------------------------------------------------------------
# Rhubarb Lip Sync
# ---------------------------------------------------------------------------
RHUBARB = _first_existing(
    [
        BIN_DIR / "rhubarb" / "rhubarb.exe",
        BIN_DIR / "rhubarb.exe",
        Path(shutil.which("rhubarb") or ""),
    ]
)
RHUBARB_VERSION = "1.14.0"
RHUBARB_DOWNLOAD_URL = (
    "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/"
    f"v{RHUBARB_VERSION}/Rhubarb-Lip-Sync-{RHUBARB_VERSION}-Windows.zip"
)

# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
def _font_candidates() -> tuple[list[Path], list[Path], list[Path]]:
    bold = [
        FONTS_DIR / "Poppins-Bold.ttf",
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ]
    regular = [
        FONTS_DIR / "Poppins-Regular.ttf",
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    deva = [
        FONTS_DIR / "NotoSansDevanagari-Bold.ttf",
        FONTS_DIR / "NotoSansDevanagari-Regular.ttf",
        Path("C:/Windows/Fonts/Nirmala.ttc"),
        Path("C:/Windows/Fonts/mangal.ttf"),
    ]
    return bold, regular, deva


FONT_BOLD_CANDIDATES, FONT_REGULAR_CANDIDATES, FONT_DEVA_CANDIDATES = _font_candidates()
FONT_BOLD = _first_existing(FONT_BOLD_CANDIDATES) or Path("C:/Windows/Fonts/arialbd.ttf")
FONT_REGULAR = _first_existing(FONT_REGULAR_CANDIDATES) or Path("C:/Windows/Fonts/arial.ttf")
FONT_DEVA = _first_existing(FONT_DEVA_CANDIDATES) or FONT_REGULAR

# ---------------------------------------------------------------------------
# Background / audio defaults
# ---------------------------------------------------------------------------
DEFAULT_BACKGROUNDS = ["village_banyan_tree", "village_huts_day"]
BGM_TRACKS = [
    "village_morning",
    "village_day",
    "village_evening",
    "village_night",
    "village_festival",
    "village_tense",
    "village_sad",
    "village_celebration",
    "village_mystery",
]
AMBIENCE_TRACKS = [
    "birds",
    "market",
    "river",
    "rain",
    "wind",
    "night",
    "temple",
    "crowd",
    "fire",
]
SFX_TRACKS = [
    "whoosh",
    "twinkle",
    "thud",
    "bell",
    "splash",
    "knock",
    "thunder",
    "clap",
    "gasp",
    "footsteps",
]

# Scene mood -> (background music track, signature ambience, signature sfx)
MOOD_PALETTE = {
    "morning": ("village_morning", "birds", "twinkle"),
    "day": ("village_day", "birds", "whoosh"),
    "evening": ("village_evening", "wind", "bell"),
    "night": ("village_night", "night", "thud"),
    "festival": ("village_festival", "crowd", "bell"),
    "tense": ("village_tense", "wind", "thud"),
    "sad": ("village_sad", "rain", "splash"),
    "celebration": ("village_celebration", "crowd", "clap"),
    "mystery": ("village_mystery", "night", "whoosh"),
}
SCENE_MOODS = tuple(MOOD_PALETTE)
SCENE_AMBIENCES = tuple(AMBIENCE_TRACKS)

# ---------------------------------------------------------------------------
# Subtitle style
# ---------------------------------------------------------------------------
SUBTITLE = {
    "enabled": True,
    "max_width": 1520,
    "bottom_margin": 46,
    "padding_x": 34,
    "padding_y": 22,
    "radius": 22,
    "speaker_size": 28,
    "text_size": 46,
    "line_gap": 8,
    "bg_rgba": (12, 12, 16, 205),
    "border_rgba": (242, 193, 78, 110),
    "text_rgba": (255, 255, 255, 255),
    "speaker_rgba": (242, 193, 78, 255),
    "shadow_rgba": (0, 0, 0, 120),
}


def ensure_directories() -> None:
    for directory in (
        BACKGROUNDS_DIR,
        CHARACTERS_DIR,
        BGM_DIR,
        AMBIENCE_DIR,
        SFX_DIR,
        FONTS_DIR,
        MODELS_DIR / "kokoro",
        BIN_DIR,
        OUTPUT_DIR,
        STORIES_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def available_backgrounds() -> list[str]:
    """Return background stems, excluding parallax/vignette helpers."""
    stems = []
    if BACKGROUNDS_DIR.exists():
        for path in sorted(BACKGROUNDS_DIR.glob("*.png")):
            if path.stem.endswith("_fg") or path.stem in {"vignette", "grain"}:
                continue
            stems.append(path.stem)
    return stems or list(DEFAULT_BACKGROUNDS)


def available_characters() -> list[str]:
    if not CHARACTERS_DIR.exists():
        return list(VOICE_CATALOG)
    names = [p.name for p in sorted(CHARACTERS_DIR.iterdir()) if p.is_dir()]
    return names or list(VOICE_CATALOG)


def character_profile(name: str) -> dict:
    """Merge rig.json voice metadata over the built-in catalogue."""
    profile = dict(VOICE_CATALOG.get(name, {}))
    rig_path = CHARACTERS_DIR / name / "rig.json"
    if rig_path.exists():
        import json

        try:
            rig = json.loads(rig_path.read_text(encoding="utf-8"))
            voice = rig.get("voice", {})
            profile.update(
                {
                    "display_name": rig.get("display_name", profile.get("display_name", name)),
                    "display_hi": rig.get("display_hi") or profile.get("display_hi", ""),
                    "voice_en": voice.get("en", profile.get("voice_en", "am_onyx")),
                    "voice_hi": voice.get("hi", profile.get("voice_hi", "hm_omega")),
                    "xtts_speaker": voice.get(
                        "xtts_speaker", profile.get("xtts_speaker", "")
                    ),
                    "xtts_speaker_wav": voice.get(
                        "xtts_speaker_wav", profile.get("xtts_speaker_wav", "")
                    ),
                    "voice_engine": voice.get(
                        "engine", profile.get("voice_engine", "auto")
                    ),
                    "gender": profile.get("gender") or rig.get("gender", ""),
                    "age": profile.get("age") or rig.get("age", ""),
                    "speed": float(voice.get("speed", profile.get("speed", 1.0))),
                    "pitch": float(voice.get("pitch", profile.get("pitch", 1.0))),
                    "accent": rig.get("accent", profile.get("accent", "#F2C14E")),
                    "description": rig.get("description", ""),
                }
            )
        except (OSError, ValueError):
            pass
    profile.setdefault("display_name", name.replace("_", " ").title())
    profile.setdefault("display_hi", "")
    profile.setdefault("voice_en", "am_onyx")
    profile.setdefault("voice_hi", "hm_omega")
    profile.setdefault("xtts_speaker", "")
    profile.setdefault("xtts_speaker_wav", "")
    profile.setdefault("voice_engine", "auto")
    profile.setdefault("gender", "")
    profile.setdefault("age", "")
    profile.setdefault("speed", 1.0)
    profile.setdefault("pitch", 1.0)
    profile.setdefault("accent", "#F2C14E")
    profile.setdefault("description", "")
    override = VOICE_OVERRIDES.get(name) or {}
    for key in VOICE_FIELDS:
        value = override.get(key)
        if value in (None, ""):
            continue
        profile[key] = value
    profile["speed"] = float(profile["speed"])
    profile["pitch"] = float(profile["pitch"])
    return profile
