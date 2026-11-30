"""Local web dashboard for the cartoon story pipeline.

Run with the project venv:

    .\\.venv\\Scripts\\python.exe dashboard.py
    .\\.venv\\Scripts\\python.exe dashboard.py --port 8765 --open

The server wraps ``main.py``: it builds the CLI arguments from the form, streams
the pipeline log, parses progress out of it and serves the finished MP4 (with
HTTP range support so the browser player can seek).  Everything stays on the
machine and binds to 127.0.0.1 by default.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src import config  # noqa: E402

TEMPLATE = BASE_DIR / "templates" / "dashboard.html"
PUBLISH_TEMPLATE = BASE_DIR / "templates" / "publish.html"

LOG_RE = re.compile(
    r"^(?:(?P<time>\d{2}:\d{2}:\d{2}) \| )?(?P<level>DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)"
    r"\s+\| (?P<msg>.*)$"
)
RE_PREPROD = re.compile(r"Pre-production scene (\d+)/(\d+)")
RE_RENDER = re.compile(r"Rendering (?P<scene>\S+): (?P<frames>\d+) frames")
RE_FRAME = re.compile(r"frame (?P<frame>\d+)/(?P<total>\d+) \((?P<pct>\d+)%\)")
RE_TIMELINE = re.compile(r"Timeline ready: ([\d.]+)s")
RE_MASTER = re.compile(r"Master ready: (?P<name>\S+) \| (?P<head>.*)")
RE_DONE = re.compile(r"DONE in ([0-9:.]+)")
RE_STILLS = re.compile(r"Still: (.+)$")

# One upload at a time per video; the page polls this instead of holding a
# request open for the length of a 200 MB upload.
YOUTUBE_LOCK = threading.Lock()
YOUTUBE_JOBS: dict[str, dict] = {}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", (name or "").strip()).strip("-").lower()
    return slug or "dashboard_story"


def _voicelist() -> dict[str, list[str]]:
    """Group the Kokoro voice bank into English and Hindi choices."""
    fallback_en = [
        "am_onyx", "am_adam", "am_michael", "am_onyx", "am_echo", "am_eric",
        "am_fenrir", "am_liam", "am_puck", "am_santa", "af_heart", "af_bella",
        "af_sarah", "bf_emma", "bm_george", "bm_lewis",
    ]
    fallback_hi = ["hm_omega", "hm_psi", "hf_alpha", "hf_beta"]
    path = Path(config.KOKORO_VOICES)
    if not path.exists():
        return {"en": sorted(set(fallback_en)), "hi": fallback_hi}
    try:
        import numpy as np

        keys = sorted(np.load(path).keys())
    except Exception:  # noqa: BLE001
        return {"en": sorted(set(fallback_en)), "hi": fallback_hi}
    english = [k for k in keys if k[:1] in ("a", "b", "e", "f", "i", "j", "p", "z")]
    hindi = [k for k in keys if k.startswith("h")]
    # Drop non-English banks from the English menu, keep the useful ones.
    english = [k for k in english if k[:1] in ("a", "b", "e")]
    return {"en": english or fallback_en, "hi": hindi or fallback_hi}


def _xtts_voicelist() -> dict[str, list[str]]:
    """The 58 built-in XTTS v2 speaker latents, grouped for the voice menus."""
    from src.voice_bank import FEMALE_SPEAKERS, MALE_SPEAKERS

    male = list(MALE_SPEAKERS)
    female = list(FEMALE_SPEAKERS)
    return {"male": male, "female": female, "all": sorted(male + female)}


def _custom_xtts_voices() -> list[dict]:
    """Reference WAVs saved in the XTTS speakers folder (Viraj, Dadaji, ...)."""
    from src.voice_bank import load_custom_speakers

    return [
        {
            "name": item.name,
            "path": item.wav,
            "gender": item.gender,
            "age": item.age,
            "style": item.style,
        }
        for item in load_custom_speakers()
    ]


def _ollama_models() -> list[str]:
    # Make the model dropdown useful even when Ollama was closed before the
    # dashboard opened.  A failed start still returns an empty list.
    try:
        from src.ollama_manager import ensure_running, wait_for_models

        ensure_running()
        return wait_for_models(8.0)
    except Exception:  # noqa: BLE001
        return []


class Job:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.state = "idle"
        self.stage = "Idle"
        self.percent = 0.0
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.scene_total = 0
        self.scene_index = 0
        self.frame = 0
        self.frames = 0
        self.preview_only = False
        self.output_path: Path | None = None
        self.workdir: Path | None = None
        self.voice_file: Path | None = None
        self.config_used: dict = {}
        self.auto_publish = False
        self.youtube_privacy = config.YOUTUBE_PRIVACY
        self._stop_requested = False
        self._lines: deque[tuple[int, str, str]] = deque(maxlen=1500)
        self._next_idx = 0

    # -- log ---------------------------------------------------------------
    def log_line(self, text: str, level: str = "INFO") -> None:
        with self.lock:
            self._lines.append((self._next_idx, text, level))
            self._next_idx += 1

    def logs_since(self, since: int) -> tuple[list[dict], int]:
        with self.lock:
            rows = [
                {"i": idx, "text": text, "level": level}
                for idx, text, level in self._lines
                if idx >= since
            ]
            return rows, self._next_idx

    # -- progress ----------------------------------------------------------
    def _set_progress(self, percent: float, stage: str | None = None) -> None:
        with self.lock:
            self.percent = max(self.percent, min(100.0, percent))
            if stage:
                self.stage = stage

    def feed(self, raw: str) -> None:
        match = LOG_RE.match(raw)
        level = (match.group("level") if match else "INFO") or "INFO"
        level = {"WARN": "WARNING"}.get(level, level)
        body = (match.group("msg") if match else raw).strip()
        self.log_line(raw, level)
        if not body:
            return

        m = RE_RENDER.search(body)
        if m:
            self.scene_total = max(self.scene_total, self.scene_index + 1)
            self.frame = 0
            self.frames = int(m.group("frames"))
            self.scene_index += 1
            self.scene_total = max(self.scene_total, self.scene_index)
            self._set_progress(
                28 + 64 * (self.scene_index - 1) / max(1, self.scene_total),
                f"Rendering {m.group('scene')} ({self.scene_index}/{self.scene_total or '?'})",
            )
            return
        m = RE_FRAME.search(body)
        if m:
            self.frame = int(m.group("frame"))
            self.frames = int(m.group("total"))
            frac = (self.scene_index - 1 + self.frame / max(1, self.frames)) / max(
                1, self.scene_total
            )
            self._set_progress(
                28 + 64 * frac,
                f"Rendering scene {self.scene_index}/{self.scene_total} — "
                f"frame {self.frame}/{self.frames}",
            )
            return
        m = RE_PREPROD.search(body)
        if m:
            index, total = int(m.group(1)), int(m.group(2))
            self.scene_total = total
            self._set_progress(12 + 14 * (index - 1) / max(1, total), f"Pre-production {index}/{total}")
            return
        m = RE_TIMELINE.search(body)
        if m:
            self._set_progress(27, f"Timeline ready ({float(m.group(1)):.1f}s)")
            return
        if body.startswith("Ollama is not running; starting"):
            self._set_progress(2, "Starting Ollama")
            return
        if body.startswith("Ollama is ready"):
            self._set_progress(3, "Ollama ready")
            return
        if body.startswith("Planning with local LLM"):
            self._set_progress(4, "Writing storyboard with local LLM")
            return
        if body.startswith("Local LLM storyboard accepted"):
            self._set_progress(9, "Storyboard ready")
            return
        if body.startswith("Falling back to deterministic storyboard"):
            self._set_progress(8, "Using the built-in story")
            return
        if body.startswith("Subtitles:") or body.startswith("Subtitle cues:"):
            self._set_progress(94, "Building subtitles")
            return
        if body.startswith("Assembling"):
            self._set_progress(96, "Assembling scenes")
            return
        if body.startswith("Using hardware encoder"):
            self._set_progress(96, "Hardware encoder selected")
            return
        m = RE_MASTER.search(body)
        if m:
            self._set_progress(99, "Finalising master")
            return
        m = RE_DONE.search(body)
        if m:
            self._set_progress(100, "Finished")
            return
        if body.startswith("Preview only"):
            self._set_progress(100, "Preview stills ready")
            return
        if body.startswith("Scene ready:"):
            self._set_progress(self.percent, self.stage)

    # -- lifecycle ---------------------------------------------------------
    def status(self, since: int) -> dict:
        with self.lock:
            now = time.time()
            elapsed = 0.0
            if self.started_at:
                elapsed = (self.ended_at or now) - self.started_at
            eta = None
            if self.state in ("running", "stopping") and 2 < self.percent < 99:
                eta = max(0.0, elapsed * (100 - self.percent) / self.percent - 0)
            manifest = self._manifest()
            stills = self._stills()
            logs, next_idx = self.logs_since(since)
            output = None
            if self.output_path and self.output_path.exists() and not self.preview_only:
                rel = self.output_path.relative_to(BASE_DIR).as_posix()
                output = {
                    "url": f"/files/{rel}",
                    "name": self.output_path.name,
                    "bytes": self.output_path.stat().st_size,
                    "mtime": self.output_path.stat().st_mtime,
                }
            return {
                "state": self.state,
                "stage": self.stage,
                "percent": round(self.percent, 1),
                "elapsed": round(elapsed, 1),
                "eta": round(eta, 1) if eta is not None else None,
                "preview_only": self.preview_only,
                "scene": {
                    "index": self.scene_index,
                    "total": self.scene_total,
                    "frame": self.frame,
                    "frames": self.frames,
                },
                "output": output,
                "manifest": manifest,
                "stills": stills,
                "logs": logs,
                "log_next": next_idx,
                "config": self.config_used,
            }

    def _manifest(self) -> dict | None:
        if not self.output_path:
            return None
        path = self.output_path.with_suffix(".manifest.json")
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        data.pop("timeline", None)
        for key in ("subtitles", "subtitle_cues", "thumbnail", "output", "voices"):
            if data.get(key):
                data[key] = Path(data[key]).name
        return data

    def _stills(self) -> list[dict]:
        if not self.workdir:
            return []
        folder = self.workdir / "stills"
        if not folder.is_dir():
            return []
        rows = []
        for file in sorted(folder.glob("*.png")):
            rel = file.relative_to(BASE_DIR).as_posix()
            rows.append({"name": file.stem, "url": f"/files/{rel}"})
        return rows

    # -- start/stop --------------------------------------------------------
    def start(self, payload: dict) -> tuple[bool, str]:
        source = payload.get("source", "idea")
        language = payload.get("language", "en")
        if language not in ("en", "hi", "hinglish"):
            language = "en"
        idea = (payload.get("idea") or "").strip()
        script = (payload.get("script") or "").strip()
        storyboard = (payload.get("storyboard") or "").strip()
        if source == "idea" and not idea:
            return False, "Write a story idea first."
        if source == "script" and not script:
            return False, "Paste a script first."
        if source == "storyboard" and not storyboard:
            return False, "Choose a saved storyboard."
        preview_only = bool(payload.get("preview_only"))
        auto_publish = bool(payload.get("auto_publish")) and not preview_only
        youtube_privacy = str(payload.get("youtube_privacy") or config.YOUTUBE_PRIVACY).lower()
        if youtube_privacy not in {"public", "unlisted", "private"}:
            youtube_privacy = config.YOUTUBE_PRIVACY
        name = _slugify(payload.get("output_name") or "dashboard_story")
        output_path = (config.OUTPUT_DIR / f"{name}.mp4").resolve()
        workdir = (config.OUTPUT_DIR / f"{name}_work").resolve()

        cmd = [sys.executable, str(BASE_DIR / "main.py")]
        if source == "storyboard":
            story_path = (BASE_DIR / storyboard).resolve()
            if not story_path.is_file():
                return False, f"Storyboard not found: {storyboard}"
            cmd += ["--storyboard", str(story_path)]
        elif source == "script":
            cmd += ["--script", script, "--lang", language]
        else:
            cmd += ["--idea", idea, "--lang", language]

        if source != "storyboard":
            if payload.get("no_llm") or not payload.get("auto_script", True):
                cmd.append("--no-llm")
            scenes = payload.get("scenes")
            if scenes:
                cmd += ["--scenes", str(int(scenes))]
            target = payload.get("target_seconds")
            if target:
                cmd += ["--target-seconds", str(float(target))]
            cast = payload.get("cast") or []
            if cast:
                cmd += ["--cast", ",".join(cast)]
            style = (payload.get("style") or "").strip()
            if style:
                cmd += ["--style", style]

        if not payload.get("captions", True):
            cmd.append("--no-subtitles")
        if not payload.get("ai_backgrounds", True):
            cmd.append("--no-ai-backgrounds")
        if not payload.get("use_xtts", True):
            cmd.append("--no-xtts")
        if payload.get("force"):
            cmd.append("--force")
        if payload.get("storytime"):
            cmd.append("--storytime")
        ai_characters = bool(payload.get("ai_characters"))
        repaint_characters = bool(payload.get("repaint_characters")) and ai_characters
        if ai_characters:
            cmd.append("--ai-characters")
        if repaint_characters:
            cmd.append("--repaint-characters")
        if payload.get("narrate", True) is False:
            cmd.append("--no-narration")
        encoder = payload.get("encoder")
        if encoder and encoder != "auto":
            cmd += ["--encoder", encoder]
        if preview_only:
            cmd.append("--preview-only")
        else:
            cmd.append("--stills")
        cmd += ["--output", str(output_path), "--workdir", str(workdir)]

        voices = payload.get("voices") or {}
        narrator = str(payload.get("narrator") or "").strip()
        narrator_voice = str(payload.get("narrator_voice") or "").strip()
        if narrator_voice:
            # A voice picked from the library is not a rig: give the virtual
            # "narrator" character that voice, then point --narrator at it.
            from src.voice_catalog import find as find_voice
            from src.voice_catalog import profile_for as voice_profile

            entry = find_voice(narrator_voice)
            if entry is not None:
                voices = dict(voices)
                profile = voice_profile(entry)
                speed = payload.get("narrator_speed")
                if speed not in (None, ""):
                    try:
                        profile["speed"] = min(1.4, max(0.6, float(speed)))
                    except (TypeError, ValueError):
                        pass
                voices["narrator"] = profile
                narrator = "narrator"
        if narrator:
            cmd += ["--narrator", narrator]
        voice_file = None
        if voices:
            cleaned = {}
            for char, values in voices.items():
                if not isinstance(values, dict):
                    continue
                entry = {}
                for key in (
                    "voice_en",
                    "voice_hi",
                    "xtts_speaker",
                    "xtts_speaker_wav",
                    "voice_engine",
                    "engine_override",
                ):
                    voice = values.get(key)
                    if isinstance(voice, str) and voice:
                        entry[key] = voice
                for key in ("speed", "pitch"):
                    if values.get(key) not in (None, ""):
                        entry[key] = float(values[key])
                if entry:
                    cleaned[char] = entry
            if cleaned:
                config_dir = config.OUTPUT_DIR / "dashboard"
                config_dir.mkdir(parents=True, exist_ok=True)
                voice_file = config_dir / f"voices_{int(time.time())}.json"
                voice_file.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
                cmd += ["--voices-file", str(voice_file)]

        with self.lock:
            if self.state in ("running", "stopping"):
                return False, "A job is already running."
            if not preview_only:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            workdir.mkdir(parents=True, exist_ok=True)
            self.state = "running"
            self.stage = "Starting"
            self.percent = 1.0
            self.started_at = time.time()
            self.ended_at = None
            self.scene_total = 0
            self.scene_index = 0
            self.frame = 0
            self.frames = 0
            self.preview_only = preview_only
            self.output_path = output_path
            self.workdir = workdir
            self.voice_file = voice_file
            self.auto_publish = auto_publish
            self.youtube_privacy = youtube_privacy
            self.config_used = {
                "source": source,
                "language": language,
                "scenes": payload.get("scenes"),
                "target_seconds": payload.get("target_seconds"),
                "cast": payload.get("cast"),
                "captions": payload.get("captions", True),
                "preview_only": preview_only,
                "ai_characters": ai_characters,
                "repaint_characters": repaint_characters,
                "auto_publish": auto_publish,
                "youtube_privacy": youtube_privacy,
            }
            self._stop_requested = False
            self._lines.clear()
            self._next_idx = 0
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            # Force UTF-8 on the pipe so Devanagari titles and "·" survive.
            env["PYTHONIOENCODING"] = "utf-8"
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:
                self.proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=flags,
                )
            except OSError as exc:
                self.state = "error"
                self.stage = f"Could not start: {exc}"
                return False, str(exc)
            self.log_line("$ " + " ".join(cmd), "COMMAND")
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        return True, (
            f"Started preview for {output_path.name}"
            if preview_only
            else f"Started {output_path.name}"
        )

    def _reader(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    text = line.rstrip("\r\n")
                    if text:
                        self.feed(text)
        finally:
            code = proc.wait()
            with self.lock:
                self.proc = None
                self.ended_at = time.time()
                if self._stop_requested:
                    self.state = "stopped"
                    self.stage = "Stopped"
                elif code == 0:
                    self.state = "done"
                    self.percent = 100.0
                    self.stage = "Finished"
                    if not self.preview_only and self.output_path is not None:
                        try:
                            extras = [self.voice_file] if self.voice_file else []
                            _register_video(self.output_path, extras)
                            if self.auto_publish:
                                threading.Thread(
                                    target=_auto_publish_video,
                                    args=(self.output_path.stem, self.youtube_privacy),
                                    daemon=True,
                                ).start()
                        except Exception as exc:  # noqa: BLE001
                            self.log_line(f"Could not add video to the list: {exc}", "WARNING")
                else:
                    self.state = "error"
                    self.stage = f"Failed (exit {code})"
                self.log_line(self.stage, "INFO" if code == 0 or self._stop_requested else "ERROR")

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            if self.state not in ("running", "stopping") or self.proc is None:
                return False, "Nothing is running."
            self._stop_requested = True
            self.state = "stopping"
            self.stage = "Stopping"
            pid = self.proc.pid
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            try:
                self.proc.terminate()
            except OSError:
                pass
        return True, "Stopping job"


JOB = Job()


# ---------------------------------------------------------------------------
# Finished-video archive
# ---------------------------------------------------------------------------
VIDEO_INDEX = config.OUTPUT_DIR / "videos.json"
VIDEO_LOCK = threading.RLock()


def _rel(path: Path) -> str:
    return path.resolve().relative_to(BASE_DIR).as_posix()


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_videos(records: list[dict]) -> None:
    VIDEO_INDEX.parent.mkdir(parents=True, exist_ok=True)
    tmp = VIDEO_INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(VIDEO_INDEX)


def _thumbnail_for(output: Path, manifest: dict, workdir: Path | None) -> str:
    candidates: list[Path] = []
    raw = manifest.get("thumbnail")
    if raw:
        thumb = Path(str(raw))
        candidates.append(thumb if thumb.is_absolute() else BASE_DIR / thumb)
    if workdir is not None:
        candidates.append(workdir / "thumbnail.jpg")
    for candidate in candidates:
        if candidate.is_file():
            return _rel(candidate)
    return ""


def _video_record(output: Path, extra_resources: list[Path] | None = None) -> dict:
    output = output.resolve()
    slug = output.stem
    manifest_path = output.with_suffix(".manifest.json")
    manifest = _read_json(manifest_path)
    workdir = output.parent / f"{slug}_work"
    if not workdir.is_dir():
        # A film rendered through the CLI can use a different workdir name.
        # The manifest records the real one, so follow those paths.
        workdir = None
        for key in ("timeline", "subtitles", "voices", "subtitle_cues", "thumbnail"):
            raw = manifest.get(key)
            if not raw:
                continue
            candidate = Path(str(raw))
            if not candidate.is_absolute():
                candidate = BASE_DIR / candidate
            folder = candidate if candidate.is_dir() else candidate.parent
            if folder.is_dir() and _inside_output(folder):
                workdir = folder
                break
    resources: list[Path] = [output, manifest_path]
    if workdir is not None:
        resources.append(workdir)
    resources.extend(extra_resources or [])
    for extra in (
        output.parent / f"{slug}_story.json",
        output.parent / "publish" / slug,
        *(output.parent.glob(f"{slug}*.log")),
        *(output.parent.glob(f"{slug}_story.json")),
    ):
        if extra.exists() and extra not in resources:
            resources.append(extra)
    try:
        stamp = output.stat().st_mtime
        size = output.stat().st_size
    except OSError:
        stamp = time.time()
        size = 0
    unique: list[str] = []
    seen: set[str] = set()
    for path in resources:
        if not path.exists():
            continue
        try:
            key = str(path.resolve())
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        unique.append(_rel(path))
    return {
        "id": slug,
        "name": output.name,
        "output": _rel(output),
        "manifest": _rel(manifest_path) if manifest_path.is_file() else "",
        "workdir": _rel(workdir) if workdir is not None else "",
        "thumbnail": _thumbnail_for(output, manifest, workdir),
        "thumbnail_is_frame0": bool(manifest.get("thumbnail_is_frame0")),
        "hook": manifest.get("hook") if isinstance(manifest.get("hook"), dict) else {},
        "title": str(manifest.get("title") or slug.replace("_", " ").title()),
        "language": str(manifest.get("language") or ""),
        "duration": float(manifest.get("duration") or 0.0),
        "scenes": int(manifest.get("scenes") or 0),
        "bytes": size,
        "created": stamp,
        "resources": unique,
        "published": False,
    }


def _seed_videos() -> list[dict]:
    """Load the archive and add any mp4 already sitting in output/."""
    with VIDEO_LOCK:
        records: list[dict] = []
        if VIDEO_INDEX.is_file():
            try:
                raw = json.loads(VIDEO_INDEX.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = []
            if isinstance(raw, list):
                for row in raw:
                    if not isinstance(row, dict):
                        continue
                    output = BASE_DIR / str(row.get("output") or "")
                    if not output.is_file():
                        continue
                    extras = [
                        BASE_DIR / str(item)
                        for item in (row.get("resources") or [])
                        if BASE_DIR / str(item) != output
                    ]
                    fresh = _video_record(output, [path for path in extras if path.exists()])
                    fresh["created"] = row.get("created") or fresh["created"]
                    fresh["published"] = bool(row.get("published"))
                    if row.get("publish_dir"):
                        fresh["publish_dir"] = row["publish_dir"]
                    for key in ("youtube_id", "youtube_url", "youtube_privacy"):
                        if row.get(key):
                            fresh[key] = row[key]
                    records.append(fresh)
        known = {row.get("output") for row in records}
        for output in config.OUTPUT_DIR.glob("*.mp4"):
            rel = _rel(output)
            if rel in known:
                continue
            records.append(_video_record(output))
        records.sort(key=lambda row: float(row.get("created") or 0), reverse=True)
        _write_videos(records)
        return records


def _videos() -> list[dict]:
    with VIDEO_LOCK:
        if not VIDEO_INDEX.is_file():
            return _seed_videos()
        try:
            rows = json.loads(VIDEO_INDEX.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _seed_videos()
    if not isinstance(rows, list):
        return _seed_videos()
    return [row for row in rows if isinstance(row, dict)]


def _poster_for(row: dict, output: Path) -> str:
    """Best still for the results card: stored thumb, then workdir art."""
    thumb = row.get("thumbnail") or ""
    if thumb and (BASE_DIR / thumb).is_file():
        return thumb
    workdir = row.get("workdir") or ""
    if not workdir:
        return ""
    folder = BASE_DIR / workdir
    if not folder.is_dir():
        return ""
    for candidate in (
        folder / "thumbnail.jpg",
        *sorted((folder / "stills").glob("*.png"))[:1],
        *sorted((folder / "backgrounds").glob("*.png"))[:1],
    ):
        if candidate.is_file():
            try:
                return _rel(candidate)
            except ValueError:
                return ""
    return ""


def _video_summaries() -> list[dict]:
    rows = []
    for row in _videos():
        output = BASE_DIR / str(row.get("output") or "")
        if not output.is_file():
            continue
        thumb = _poster_for(row, output)
        try:
            size = output.stat().st_size
            mtime = output.stat().st_mtime
        except OSError:
            continue
        manifest = _read_json(output.with_suffix(".manifest.json"))
        rows.append(
            {
                "id": row.get("id"),
                "name": row.get("name") or output.name,
                "title": str(manifest.get("title") or row.get("title") or output.stem),
                "language": str(manifest.get("language") or row.get("language") or ""),
                "duration": float(manifest.get("duration") or row.get("duration") or 0),
                "scenes": int(manifest.get("scenes") or row.get("scenes") or 0),
                "bytes": size,
                "created": row.get("created") or mtime,
                "mtime": mtime,
                "published": bool(row.get("published")),
                "thumbnail_is_frame0": bool(row.get("thumbnail_is_frame0")),
                "youtube_id": row.get("youtube_id") or "",
                "youtube_url": row.get("youtube_url") or "",
                "youtube_privacy": row.get("youtube_privacy") or "",
                "url": f"/files/{_rel(output)}",
                "thumb_url": f"/files/{thumb}" if thumb else "",
            }
        )
    return rows


def _register_video(output: Path, extra_resources: list[Path] | None = None) -> None:
    output = output.resolve()
    if not output.is_file():
        return
    with VIDEO_LOCK:
        records = _videos()
        fresh = _video_record(output, extra_resources)
        for index, row in enumerate(records):
            if row.get("id") == fresh["id"]:
                fresh["created"] = row.get("created") or fresh["created"]
                fresh["published"] = bool(row.get("published"))
                records[index] = fresh
                break
        else:
            records.insert(0, fresh)
        records.sort(key=lambda row: float(row.get("created") or 0), reverse=True)
        _write_videos(records)


def _find_video(video_id: str) -> dict | None:
    target = str(video_id or "").strip()
    if not target:
        return None
    for row in _videos():
        if str(row.get("id")) == target:
            return row
    return None


def _inside_output(path: Path) -> bool:
    try:
        resolved = path.resolve()
        root = config.OUTPUT_DIR.resolve()
    except OSError:
        return False
    return resolved != root and root in resolved.parents


def _delete_video(video_id: str) -> dict:
    """Remove one film and every artifact that belongs to it."""
    with JOB.lock:
        if JOB.state in ("running", "starting", "stopping") and JOB.output_path:
            running = JOB.output_path.resolve()
        else:
            running = None
    record = _find_video(video_id)
    if record is None:
        return {"ok": False, "message": "That video is not in the list."}

    output = (BASE_DIR / str(record.get("output") or "")).resolve()
    if running is not None and output == running:
        return {"ok": False, "message": "This video is still being rendered. Stop it first."}

    slug = str(record.get("id") or output.stem)
    targets: list[Path] = []
    for raw in [record.get("output"), record.get("manifest"), record.get("workdir")]:
        if raw:
            targets.append(BASE_DIR / str(raw))
    targets.extend(BASE_DIR / str(raw) for raw in (record.get("resources") or []))
    targets.extend(
        [
            config.OUTPUT_DIR / "publish" / slug,
            config.OUTPUT_DIR / f"{slug}_story.json",
        ]
    )
    targets.extend(config.OUTPUT_DIR.glob(f"{slug}*.log"))
    targets.extend(config.OUTPUT_DIR.glob(f"{slug}_story.json"))
    for log in config.OUTPUT_DIR.glob("*.log"):
        if log in targets:
            continue
        try:
            if log.stat().st_size <= 8_000_000 and slug in log.read_text(
                encoding="utf-8", errors="ignore"
            ):
                targets.append(log)
        except OSError:
            continue
    drafts = config.OUTPUT_DIR / "drafts"
    if drafts.is_dir():
        targets.extend(drafts.glob(f"{slug}*.json"))

    freed = 0
    removed = 0
    failures: list[str] = []
    seen: set[str] = set()
    for target in targets:
        try:
            key = str(target.resolve())
        except OSError:
            continue
        if key in seen or not _inside_output(target):
            continue
        seen.add(key)
        if not target.exists():
            continue
        try:
            size = _tree_size(target)
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            freed += size
            removed += 1
        except OSError as exc:
            failures.append(f"{target.name}: {exc}")

    with VIDEO_LOCK:
        rows = [row for row in _videos() if str(row.get("id")) != slug]
        _write_videos(rows)

    message = f"Deleted {slug}. Freed {freed / 1e6:.1f} MB from {removed} item(s)."
    if failures:
        message += f" {len(failures)} item(s) were locked."
    return {
        "ok": not failures,
        "message": message,
        "freed_bytes": freed,
        "removed": removed,
        "failures": failures[:5],
    }


# ---------------------------------------------------------------------------
# Publish packages
# ---------------------------------------------------------------------------
def _publish_context(record: dict) -> tuple[dict, Path | None]:
    from src import publish_ideas

    output = BASE_DIR / str(record.get("output") or "")
    manifest = _read_json(BASE_DIR / str(record.get("manifest") or ""))
    workdir = BASE_DIR / str(record.get("workdir") or "") if record.get("workdir") else None
    storyboard = _read_json(workdir / "storyboard.json") if workdir else {}
    context = publish_ideas.context_from(manifest, storyboard)
    base: Path | None = None
    thumb = record.get("thumbnail")
    if thumb:
        candidate = BASE_DIR / str(thumb)
        if candidate.is_file():
            base = candidate
    if base is None and workdir is not None:
        for candidate in (
            workdir / "thumbnail.jpg",
            *(sorted((workdir / "stills").glob("*.png"))[:1]),
            *(sorted((workdir / "backgrounds").glob("*.png"))[:1]),
        ):
            if candidate.is_file():
                base = candidate
                break
    if base is None and output.is_file():
        base = output
    return context, base


def _publish_suggest(payload: dict) -> dict:
    from src import publish_ideas

    record = _find_video(str(payload.get("video") or ""))
    if record is None:
        return {"ok": False, "message": "Unknown video."}
    context, _base = _publish_context(record)
    try:
        count = max(1, min(10, int(payload.get("count") or 5)))
    except (TypeError, ValueError):
        count = 5
    exclude = payload.get("exclude") or []
    if not isinstance(exclude, list):
        exclude = []
    result = publish_ideas.suggest(
        context,
        count=count,
        exclude=[str(item) for item in exclude],
        model=payload.get("model") or None,
    )
    folder = config.OUTPUT_DIR / "publish" / str(record.get("id"))
    frames = publish_ideas.hook_frames(BASE_DIR / str(record.get("output") or ""), folder)
    for frame in frames:
        frame["thumb_url"] = "/files/" + _rel(Path(frame["thumb"]))
        frame["exact"] = bool(frame.get("exact"))
    sets = publish_ideas.score_sets(result["sets"], context.get("language") or "hi")
    return {
        "ok": True,
        "video": record.get("id"),
        "title": context.get("title"),
        "language": context.get("language"),
        "count": len(sets),
        "source": result.get("source"),
        "note": result.get("note"),
        "sets": sets,
        "frames": frames,
        "thumbnail_is_frame0": bool(record.get("thumbnail_is_frame0")),
    }


def _publish_auto_pick(payload: dict) -> dict:
    from src import publish_ideas

    record = _find_video(str(payload.get("video") or ""))
    if record is None:
        return {"ok": False, "message": "Unknown video."}
    context, _base = _publish_context(record)
    sets = payload.get("sets")
    if not isinstance(sets, list) or not sets:
        return {"ok": False, "message": "Generate some suggestions first."}
    frames = payload.get("frames")
    if not isinstance(frames, list):
        frames = []
    clean = [item for item in sets if isinstance(item, dict) and item.get("title")]
    return publish_ideas.auto_pick(clean, context.get("language") or "hi", frames)


def _publish_finalize(payload: dict) -> dict:
    record = _find_video(str(payload.get("video") or ""))
    if record is None:
        return {"ok": False, "message": "Unknown video."}
    title = str(payload.get("title") or "").strip()
    description = str(payload.get("description") or "").strip()
    if not title or not description:
        return {"ok": False, "message": "Pick a title and a description first."}

    slug = str(record.get("id"))
    folder = config.OUTPUT_DIR / "publish" / slug
    folder.mkdir(parents=True, exist_ok=True)

    thumb_source = str(payload.get("thumb") or "").strip()
    thumb_target = folder / "thumbnail.jpg"

    def _copy_thumb(source: str) -> bool:
        if not source:
            return False
        candidate = Path(source)
        if not candidate.is_absolute():
            candidate = BASE_DIR / source
        try:
            if candidate.is_file() and _inside_output(candidate):
                shutil.copyfile(candidate, thumb_target)
                return True
        except OSError:
            pass
        return False

    if not _copy_thumb(thumb_source):
        # No frame picked: the film's own poster is already frame 0.
        _copy_thumb(str(record.get("thumbnail") or ""))

    tags = [str(tag).strip().lstrip("#") for tag in (payload.get("tags") or []) if str(tag).strip()]
    package = {
        "video": slug,
        "output": record.get("output"),
        "title": title,
        "description": description,
        "tags": tags,
        "thumbnail": _rel(thumb_target) if thumb_target.is_file() else "",
        "thumbnail_time": payload.get("thumb_time"),
        "thumbnail_is_frame0": bool(payload.get("thumbnail_is_frame0")),
        "source": str(payload.get("source") or ""),
        "finalized_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (folder / "publish.json").write_text(
        json.dumps(package, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (folder / "title.txt").write_text(title + "\n", encoding="utf-8")
    (folder / "description.txt").write_text(description + "\n", encoding="utf-8")

    with VIDEO_LOCK:
        rows = _videos()
        for row in rows:
            if str(row.get("id")) == slug:
                row["published"] = True
                row["publish_dir"] = _rel(folder)
                break
        _write_videos(rows)

    result = {
        "ok": True,
        "message": "Publish package saved.",
        "folder": _rel(folder),
        "thumbnail_url": f"/files/{_rel(thumb_target)}" if thumb_target.is_file() else "",
        "package": package,
    }

    if payload.get("upload"):
        record = _find_video(slug)
        privacy = str(payload.get("privacy") or config.YOUTUBE_PRIVACY).lower()
        if privacy not in {"public", "unlisted", "private"}:
            privacy = config.YOUTUBE_PRIVACY
        if record is None:
            result["youtube"] = {"ok": False, "message": "Video vanished from the archive."}
        else:
            result["youtube"] = _start_youtube_upload(record, package, privacy)
            if result["youtube"].get("ok"):
                result["message"] = "Publish package saved; uploading to YouTube."
            else:
                result["message"] += f" YouTube: {result['youtube'].get('message')}"
    return result


# ---------------------------------------------------------------------------
# Process / disk maintenance
# ---------------------------------------------------------------------------
# A process belongs to the pipeline when its command line mentions the project
# folder or one of the resident workers.  ComfyUI lives outside the project, so
# it gets its own marker.
PROCESS_MARKERS = (
    "cartoon-story-pipeline",
    "xtts_worker.py",
    "chatterbox_worker.py",
    "comfyui",
)


def _youtube_module():
    from src import youtube_upload

    return youtube_upload


def _publish_package(video_id: str) -> dict:
    path = config.OUTPUT_DIR / "publish" / str(video_id) / "publish.json"
    if not path.is_file():
        return {}
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def _youtube_status(video_id: str = "") -> dict:
    """Connection state plus this film's upload progress, if any."""
    try:
        info = _youtube_module().status()
    except Exception as exc:  # noqa: BLE001
        info = {
            "configured": False,
            "authorized": False,
            "channel": "",
            "privacy": config.YOUTUBE_PRIVACY,
            "auth_state": "error",
            "auth_message": str(exc),
        }
    info["auto_upload"] = config.YOUTUBE_AUTO_UPLOAD
    job = None
    if video_id:
        with YOUTUBE_LOCK:
            job = dict(YOUTUBE_JOBS.get(video_id) or {}) or None
        if job is None:
            package = _publish_package(video_id)
            uploaded = package.get("youtube") or {}
            if uploaded.get("video_id"):
                job = {
                    "state": "done",
                    "percent": 100.0,
                    "message": "Uploaded",
                    "video_id": uploaded.get("video_id"),
                    "url": uploaded.get("url"),
                    "privacy": uploaded.get("privacy"),
                    "channel": uploaded.get("channel"),
                    "finished_at": package.get("uploaded_at"),
                }
    info["job"] = job
    return info


def _record_youtube(slug: str, payload: dict) -> None:
    """Remember the watch URL on the archive row and in the package."""
    with VIDEO_LOCK:
        rows = _videos()
        for row in rows:
            if str(row.get("id")) == slug:
                row["youtube_id"] = payload.get("video_id")
                row["youtube_url"] = payload.get("url")
                row["youtube_privacy"] = payload.get("privacy")
                break
        _write_videos(rows)
    folder = config.OUTPUT_DIR / "publish" / slug
    path = folder / "publish.json"
    if path.is_file():
        data = _read_json(path)
        if isinstance(data, dict):
            data["youtube"] = payload
            data["uploaded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _start_youtube_upload(record: dict, package: dict, privacy: str) -> dict:
    """Kick off one background upload for a finalised package."""
    module = _youtube_module()
    slug = str(record.get("id"))
    video = BASE_DIR / str(package.get("output") or record.get("output") or "")
    thumb = package.get("thumbnail") or ""
    thumb_path = BASE_DIR / thumb if thumb else None
    if not video.is_file():
        return {"ok": False, "message": "The film file is missing."}
    if not module.authorized():
        return {
            "ok": False,
            "message": "YouTube is not connected. Press Connect and approve access first.",
        }
    with YOUTUBE_LOCK:
        current = YOUTUBE_JOBS.get(slug)
        if current and current.get("state") == "uploading":
            return {"ok": True, "message": "This film is already uploading.", "job": current}
        job = {
            "state": "uploading",
            "percent": 0.0,
            "message": "Preparing upload…",
            "video_id": "",
            "url": "",
            "privacy": privacy,
            "channel": "",
            "started_at": time.time(),
        }
        YOUTUBE_JOBS[slug] = job

    def notify(message: str) -> None:
        with YOUTUBE_LOCK:
            job["message"] = message
        JOB.log_line(f"YouTube: {message}", "INFO")

    def progress(frac: float) -> None:
        with YOUTUBE_LOCK:
            job["percent"] = round(min(100.0, max(0.0, frac * 100.0)), 1)
            if job["state"] == "uploading":
                job["message"] = f"Uploading… {job['percent']:.0f}%"

    def worker() -> None:
        try:
            result = module.upload(
                video,
                title=str(package.get("title") or record.get("title") or "Hindi Kahani"),
                description=str(package.get("description") or ""),
                tags=list(package.get("tags") or []),
                thumbnail=thumb_path,
                privacy=privacy,
                language=str(record.get("language") or "hi"),
                progress=progress,
                notify=notify,
            )
        except Exception as exc:  # noqa: BLE001
            with YOUTUBE_LOCK:
                job.update(state="error", message=str(exc), finished_at=time.time())
            JOB.log_line(f"YouTube upload failed: {exc}", "ERROR")
            return
        payload = result.as_dict()
        with YOUTUBE_LOCK:
            job.update(
                state="done",
                percent=100.0,
                message=f"Live: {result.url}",
                finished_at=time.time(),
                **payload,
            )
        try:
            _record_youtube(slug, payload)
        except Exception as exc:  # noqa: BLE001
            JOB.log_line(f"Could not store the YouTube link: {exc}", "WARNING")
        JOB.log_line(f"YouTube: uploaded {result.url} ({privacy})", "INFO")

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "message": "Upload started.", "job": job}


def _upload_video_to_youtube(payload: dict) -> dict:
    """Upload a film using its saved package (or a supplied one)."""
    record = _find_video(str(payload.get("video") or ""))
    if record is None:
        return {"ok": False, "message": "Unknown video."}
    slug = str(record.get("id"))
    package = _publish_package(slug)
    title = str(payload.get("title") or package.get("title") or "").strip()
    description = str(payload.get("description") or package.get("description") or "").strip()
    if not title or not description:
        return {
            "ok": False,
            "message": "Finalize the title and description first, then upload.",
        }
    merged = {
        "output": package.get("output") or record.get("output"),
        "title": title,
        "description": description,
        "tags": payload.get("tags") or package.get("tags") or [],
        "thumbnail": payload.get("thumb") or package.get("thumbnail") or record.get("thumbnail"),
    }
    privacy = str(payload.get("privacy") or config.YOUTUBE_PRIVACY).lower()
    if privacy not in {"public", "unlisted", "private"}:
        privacy = config.YOUTUBE_PRIVACY
    return _start_youtube_upload(record, merged, privacy)


def _auto_publish_video(slug: str, privacy: str) -> None:
    """Render finished: package the film and upload it without a click."""
    from src import publish_ideas

    try:
        record = _find_video(slug)
        if record is None:
            JOB.log_line("Auto-publish skipped: video is not in the archive.", "WARNING")
            return
        if not _youtube_module().authorized():
            JOB.log_line("Auto-publish skipped: YouTube is not connected.", "WARNING")
            return
        context, _base = _publish_context(record)
        language = context.get("language") or "hi"
        folder = config.OUTPUT_DIR / "publish" / slug
        frames = publish_ideas.hook_frames(
            BASE_DIR / str(record.get("output") or ""), folder
        )
        result = publish_ideas.suggest(context, count=5)
        sets = publish_ideas.score_sets(result["sets"], language)
        if not sets:
            JOB.log_line("Auto-publish skipped: no title suggestions.", "WARNING")
            return
        pick = publish_ideas.auto_pick(sets, language, frames)
        title_set = sets[int(pick.get("title_index") or 0)]
        desc_set = sets[int(pick.get("description_index") or 0)]
        frame = frames[int(pick.get("thumbnail_index") or 0)] if frames else None
        package = _publish_finalize(
            {
                "video": slug,
                "title": title_set.get("title"),
                "description": desc_set.get("description"),
                "tags": desc_set.get("tags") or title_set.get("tags") or [],
                "thumb": (frame or {}).get("thumb") or record.get("thumbnail"),
                "thumb_time": (frame or {}).get("time"),
                "thumbnail_is_frame0": bool((frame or {}).get("exact")),
                "source": result.get("source"),
            }
        )
        if not package.get("ok"):
            JOB.log_line(
                f"Auto-publish could not save the package: {package.get('message')}",
                "WARNING",
            )
            return
        JOB.log_line(f"Auto-publish picked: {title_set.get('title')}", "INFO")
        start = _start_youtube_upload(record, package.get("package") or {}, privacy)
        if not start.get("ok"):
            JOB.log_line(f"Auto-publish upload failed: {start.get('message')}", "ERROR")
    except Exception as exc:  # noqa: BLE001
        JOB.log_line(f"Auto-publish failed: {exc}", "ERROR")


def _list_processes() -> list[dict]:
    """Return Windows processes (pid, parent, name, command line)."""
    if os.name != "nt":
        return []
    script = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine } | "
        "Select-Object ProcessId,ParentProcessId,Name,CommandLine | "
        "ConvertTo-Json -Compress -Depth 3"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    raw = (proc.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def _kill_pipeline_processes() -> dict:
    """Force-stop the render job, ComfyUI and both TTS workers."""
    own = os.getpid()
    rows = _list_processes()
    by_pid: dict[int, dict] = {}
    for row in rows:
        try:
            by_pid[int(row.get("ProcessId") or 0)] = row
        except (TypeError, ValueError):
            continue

    # Never kill this dashboard or any process that launched it (the terminal).
    protected: set[int] = set()
    pid = own
    while pid and pid not in protected:
        protected.add(pid)
        parent = by_pid.get(pid)
        pid = int(parent.get("ParentProcessId") or 0) if parent else 0

    targets: list[int] = []
    for pid, row in by_pid.items():
        if pid in protected:
            continue
        command = str(row.get("CommandLine") or "").lower()
        if any(marker in command for marker in PROCESS_MARKERS):
            targets.append(pid)

    with JOB.lock:
        job_pid = JOB.proc.pid if JOB.proc is not None else None
    if job_pid and job_pid not in protected and job_pid not in targets:
        targets.append(job_pid)

    killed = 0
    for pid in targets:
        try:
            result = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                killed += 1
        except (OSError, subprocess.SubprocessError):
            continue

    with JOB.lock:
        if JOB.state in ("running", "starting", "stopping"):
            JOB._stop_requested = True
            JOB.state = "stopped"
            JOB.stage = "Killed"
            JOB.ended_at = time.time()

    message = f"Stopped {killed} process(es)." if killed else "No pipeline processes were running."
    return {"ok": True, "message": message, "killed": killed}


def _tree_size(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def _cleanup_generated() -> dict:
    """Delete workdirs, dashboard scratch files and ComfyUI images/videos."""
    with JOB.lock:
        busy = JOB.state in ("running", "starting", "stopping")
    if busy:
        return {"ok": False, "message": "Stop the running render before deleting its files."}

    targets: list[Path] = []
    if config.OUTPUT_DIR.is_dir():
        for child in sorted(config.OUTPUT_DIR.iterdir()):
            if child.is_dir() and (child.name.endswith("_work") or child.name == "dashboard"):
                targets.append(child)

    comfy_dir = getattr(config, "COMFYUI_DIR", None)
    if comfy_dir:
        comfy_output = Path(comfy_dir) / "output"
        if comfy_output.is_dir():
            targets.extend(sorted(comfy_output.iterdir()))

    freed = 0
    removed = 0
    failures: list[str] = []
    for target in targets:
        try:
            size = _tree_size(target)
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            freed += size
            removed += 1
        except OSError as exc:
            failures.append(f"{target.name}: {exc}")

    message = f"Removed {removed} item(s), freed {freed / 1e6:.1f} MB."
    if failures:
        message += f" {len(failures)} item(s) could not be removed."
    return {
        "ok": not failures,
        "message": message,
        "freed_bytes": freed,
        "removed": removed,
        "failures": failures[:5],
    }


# ---------------------------------------------------------------------------
# Voice studio + story ideas
# ---------------------------------------------------------------------------
PREVIEW_LOCK = threading.Lock()


def _file_url(path: Path) -> str:
    rel = path.resolve().relative_to(config.BASE_DIR.resolve()).as_posix()
    return "/files/" + rel


def _voice_preview(payload: dict) -> dict:
    """Synthesize (once) and return a short sample for a catalog voice."""
    from src.voice_catalog import PREVIEW_DIR, SAMPLE_TEXT, find, profile_for
    from src.voice_engine import VoiceEngine

    with JOB.lock:
        if JOB.state in ("running", "starting", "stopping"):
            return {"ok": False, "message": "Finish the running render before previewing voices."}

    entry = find(str(payload.get("voice_id") or "").strip())
    if entry is None:
        return {"ok": False, "message": "Unknown voice."}
    language = str(payload.get("language") or entry.get("language") or "hi")
    if language not in SAMPLE_TEXT:
        language = "hi"

    path = PREVIEW_DIR / (f"{entry['id']}.wav" if language == "hi" else f"{entry['id']}-{language}.wav")
    if path.is_file() and path.stat().st_size > 1000:
        return {"ok": True, "url": f"{_file_url(path)}?v={int(path.stat().st_mtime)}", "cached": True, "voice": entry}

    with PREVIEW_LOCK:
        if path.is_file() and path.stat().st_size > 1000:
            return {"ok": True, "url": f"{_file_url(path)}?v={int(path.stat().st_mtime)}", "cached": True, "voice": entry}
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = VoiceEngine()
        try:
            line = engine.synthesize(
                SAMPLE_TEXT[language],
                profile_for(entry),
                path,
                language=language,
            )
        finally:
            engine.close()
    return {
        "ok": True,
        "url": f"{_file_url(path)}?v={int(path.stat().st_mtime)}",
        "cached": False,
        "duration": line.duration,
        "voice": entry,
    }


def _voice_upload(query: dict, body: bytes) -> dict:
    """Store a user's reference WAV and add it to the voice catalog."""
    import soundfile as sf

    from src.voice_catalog import UPLOAD_DIR, save_upload, slugify

    name = str((query.get("name") or ["My voice"])[0]).strip()[:40] or "My voice"
    gender = str((query.get("gender") or ["female"])[0])
    age = str((query.get("age") or ["young"])[0])
    language = str((query.get("language") or ["hi"])[0])

    if not body:
        return {"ok": False, "message": "No audio received."}
    if not body[:4] == b"RIFF":
        return {"ok": False, "message": "Please choose a WAV file (10–30 s of clean speech)."}
    if len(body) < 40_000:
        return {"ok": False, "message": "That clip is too short. Record 10–30 seconds."}
    if len(body) > 30_000_000:
        return {"ok": False, "message": "File is too large (maximum 30 MB)."}

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    raw = UPLOAD_DIR / f"_{slug}_raw.wav"
    target = UPLOAD_DIR / f"{slug}.wav"
    raw.write_bytes(body)
    try:
        info = sf.info(str(raw))
        if info.duration < 4:
            return {"ok": False, "message": "That clip is under 4 seconds. Use 10–30 seconds."}
        if info.duration > 90:
            return {"ok": False, "message": "That clip is over 90 seconds. Use 10–30 seconds."}
        proc = subprocess.run(
            [
                config.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(raw), "-ar", "24000", "-ac", "1",
                "-c:a", "pcm_s16le", str(target),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not target.is_file():
            return {"ok": False, "message": "Could not read that WAV. Try a normal PCM recording."}
        entry = save_upload(name, target.read_bytes(), gender, age, language)
    finally:
        raw.unlink(missing_ok=True)

    return {"ok": True, "voice": entry, "message": f"“{entry['label']}” added to your voice library."}


def _suggest_ideas(payload: dict) -> dict:
    from src import story_ideas

    language = str(payload.get("language") or "en")
    if language not in ("en", "hi", "hinglish"):
        language = "en"
    return story_ideas.suggest(
        language,
        use_llm=bool(payload.get("use_llm", True)),
        model=payload.get("model") or None,
    )


def _meta() -> dict:
    characters = []
    for name in config.available_characters():
        profile = config.character_profile(name)
        characters.append(
            {
                "name": name,
                "display_name": profile.get("display_name", name),
                "accent": profile.get("accent", "#F2C14E"),
                "voice_en": profile.get("voice_en", "am_onyx"),
                "voice_hi": profile.get("voice_hi", "hm_omega"),
                "xtts_speaker": profile.get("xtts_speaker", ""),
                "xtts_speaker_wav": profile.get("xtts_speaker_wav", ""),
                "voice_engine": profile.get("voice_engine", "auto"),
                "engine_override": profile.get("engine_override", ""),
                "speed": float(profile.get("speed", 1.0)),
                "pitch": float(profile.get("pitch", 1.0)),
                "description": profile.get("description", ""),
            }
        )
    storyboards = []
    if config.STORIES_DIR.is_dir():
        for file in sorted(config.STORIES_DIR.glob("*.json")):
            storyboards.append(file.relative_to(BASE_DIR).as_posix())
    try:
        from src.voice_catalog import catalog as voice_catalog

        catalog = voice_catalog()
    except Exception:  # noqa: BLE001
        catalog = []
    try:
        from src import story_ideas

        ideas = {
            "hi": story_ideas.curated("hi"),
            "en": story_ideas.curated("en"),
            "hinglish": story_ideas.curated("hinglish"),
        }
    except Exception:  # noqa: BLE001
        ideas = {"hi": [], "en": [], "hinglish": []}
    return {
        "characters": characters,
        "backgrounds": [Path(b).stem for b in config.available_backgrounds()],
        "voices": _voicelist(),
        "xtts_voices": _xtts_voicelist(),
        "xtts_custom": _custom_xtts_voices(),
        "voice_catalog": catalog,
        "ideas": ideas,
        "models": _ollama_models(),
        "llm": {
            "provider": config.STORY_PROVIDER,
            "gemini": bool(config.GEMINI_API_KEY),
            "model": (
                config.GEMINI_MODEL
                if config.GEMINI_API_KEY and config.STORY_PROVIDER != "ollama"
                else ""
            ),
        },
        "storyboards": storyboards,
        "video": {
            "width": config.VIDEO_WIDTH,
            "height": config.VIDEO_HEIGHT,
            "fps": config.FPS,
            "transition": config.TRANSITION_SECONDS,
        },
        "encoders": ["auto", "h264_nvenc", "h264_amf", "h264_qsv", "libx264"],
        "youtube": _youtube_status(),
    }


def _draft_script(payload: dict) -> dict:
    """Ask the local LLM for a storyboard and flatten it into editable script text."""
    from src.story_planner import plan_story

    idea = (payload.get("idea") or "").strip()
    if not idea:
        raise ValueError("Write a story idea first.")
    language = payload.get("language", "en")
    if language not in ("en", "hi", "hinglish"):
        language = "en"
    cast = [name for name in (payload.get("cast") or []) if name] or None
    storyboard = plan_story(
        idea,
        language,
        use_llm=True,
        model=payload.get("model") or None,
        scene_count=payload.get("scenes"),
        target_seconds=payload.get("target_seconds"),
        cast=cast,
        style=(payload.get("style") or "").strip() or None,
    )

    labels = {
        name: config.character_profile(name).get("display_name", name)
        for name in config.available_characters()
    }
    lines = [storyboard.title or "Untitled story", ""]
    for index, scene in enumerate(storyboard.scenes, start=1):
        lines.append(f"SCENE {index} - {scene.background}")
        for turn in scene.dialogue_turns:
            speaker = labels.get(turn.speaker, turn.speaker)
            lines.append(f"{speaker.upper()}: {turn.text}")
        lines.append("")
    return {
        "ok": True,
        "title": storyboard.title,
        "language": storyboard.language,
        "scenes": len(storyboard.scenes),
        "script": "\n".join(lines).strip() + "\n",
    }


def _cast_draft(payload: dict) -> dict:
    """Write the storyboard now, return its cast so voices can be chosen first."""
    if JOB.state in ("running", "stopping"):
        return {"ok": False, "message": "A video is rendering. Show the cast when it finishes."}

    from src.cast_manager import prepare_cast
    from src.story_planner import load_storyboard, plan_story
    from src.utils import save_json

    source = payload.get("source", "idea")
    language = payload.get("language", "en")
    if language not in ("en", "hi", "hinglish"):
        language = "en"
    idea = (payload.get("idea") or "").strip()
    script = (payload.get("script") or "").strip()
    storyboard = (payload.get("storyboard") or "").strip()

    board_path = None
    if source == "storyboard":
        if not storyboard:
            return {"ok": False, "message": "Choose a saved storyboard first."}
        board_path = (BASE_DIR / storyboard).resolve()
        if not board_path.is_file():
            return {"ok": False, "message": f"Storyboard not found: {storyboard}"}
        board = load_storyboard(board_path, language=None)
    else:
        text = script if source == "script" else idea
        if not text:
            return {
                "ok": False,
                "message": "Write a story idea first." if source == "idea" else "Paste a script first.",
            }
        cast = [] if payload.get("auto_cast", True) else (payload.get("cast") or [])
        board = plan_story(
            text,
            language,
            is_script=source == "script",
            use_llm=not (payload.get("no_llm") or not payload.get("auto_script", True)),
            model=payload.get("model") or None,
            scene_count=payload.get("scenes") or None,
            target_seconds=payload.get("target_seconds") or None,
            cast=cast or None,
            style=(payload.get("style") or "").strip() or None,
        )

    # Draw any invented character and assign a distinct voice now, so the
    # dashboard can show (and preview) the real cast before rendering.
    try:
        info = prepare_cast(board, create_rigs=True)
    except Exception as exc:  # noqa: BLE001
        info = {"created": [], "reused": [], "voices": {}}
        print(f"cast draft: {exc}", file=sys.stderr)

    if not board.cast:
        return {
            "ok": False,
            "message": "This storyboard has no cast yet. Add characters or start from an idea.",
        }

    slug = _slugify(board_path.stem if board_path is not None else (board.title or "cast"))
    folder = config.OUTPUT_DIR / "drafts"
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / f"{slug}_{int(time.time())}.json"
    save_json(out_path, board.model_dump())

    cast_rows = []
    for member in board.cast:
        profile = board.characters.get(member.name)
        if hasattr(profile, "model_dump"):
            profile = profile.model_dump()
        profile = profile or {}
        cast_rows.append(
            {
                "name": member.name,
                "display_name": member.display_name
                or profile.get("display_name")
                or member.name.replace("_", " ").title(),
                "description": member.description or profile.get("description", ""),
                "gender": member.gender or profile.get("gender", ""),
                "age": member.age or profile.get("age", ""),
                "voice_en": profile.get("voice_en", ""),
                "voice_hi": profile.get("voice_hi", ""),
                "xtts_speaker": profile.get("xtts_speaker", ""),
                "xtts_speaker_wav": profile.get("xtts_speaker_wav", ""),
                "voice_engine": profile.get("voice_engine", "auto"),
                "engine_override": profile.get("engine_override", ""),
                "speed": profile.get("speed", 1.0),
                "pitch": profile.get("pitch", 1.0),
                "accent": profile.get("accent", "#E8A33D"),
            }
        )

    # A saved storyboard often ships with a companion voice file (the pilot
    # does). Show those picks instead of the rig defaults so the dashboard
    # starts from the same voices the finished video used.
    if board_path is not None:
        companion = board_path.with_name(f"{board_path.stem}_voices.json")
        if companion.is_file():
            try:
                overrides = json.loads(companion.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                overrides = {}
            if isinstance(overrides, dict):
                for row in cast_rows:
                    values = overrides.get(row["name"])
                    if not isinstance(values, dict):
                        continue
                    for key in (
                        "xtts_speaker",
                        "xtts_speaker_wav",
                        "voice_engine",
                        "engine_override",
                    ):
                        if values.get(key):
                            row[key] = values[key]
                    for key in ("speed", "pitch"):
                        if values.get(key) not in (None, ""):
                            try:
                                row[key] = float(values[key])
                            except (TypeError, ValueError):
                                pass

    narrator = (board.narrator or "").strip()
    if not narrator:
        speakers: list[str] = []
        for scene in board.scenes:
            for turn in scene.dialogue_turns:
                if turn.speaker not in speakers:
                    speakers.append(turn.speaker)
        for name in speakers:
            if str(config.character_profile(name).get("gender", "")).lower() == "female":
                narrator = name
                break
        if not narrator and speakers:
            narrator = speakers[0]

    return {
        "ok": True,
        "storyboard": out_path.relative_to(BASE_DIR).as_posix(),
        "title": board.title,
        "language": board.language,
        "output_name": slug,
        "narrator": narrator,
        "cast": cast_rows,
        "scenes": [
            {
                "scene_id": scene.scene_id,
                "setting": scene.setting,
                "mood": scene.mood,
                "narration": list(scene.narration),
                "lines": len(scene.dialogue_turns),
            }
            for scene in board.scenes
        ],
        "created": info.get("created", []),
    }


def _create_cast(payload: dict) -> dict:
    """Draw new puppet rigs from a count + optional one-line descriptions."""
    from src.character_factory import auto_cast

    descriptions = payload.get("descriptions") or []
    if isinstance(descriptions, str):
        descriptions = descriptions.splitlines()
    descriptions = [str(item).strip() for item in descriptions if str(item).strip()]
    try:
        count = int(payload.get("count") or len(descriptions) or 1)
    except (TypeError, ValueError):
        count = len(descriptions) or 1
    created = auto_cast(
        count=count,
        descriptions=descriptions,
        force=bool(payload.get("force")),
    )
    return {
        "ok": True,
        "created": created,
        "characters": len(config.available_characters()),
    }


def _resolve_public_file(rel: str) -> Path | None:
    rel = unquote(rel).replace("\\", "/").lstrip("/")
    candidate = (BASE_DIR / rel).resolve()
    roots = [config.OUTPUT_DIR.resolve()]
    if config.STORIES_DIR.is_dir():
        roots.append(config.STORIES_DIR.resolve())
    if any(candidate == root or root in candidate.parents for root in roots):
        if candidate.is_file():
            return candidate
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "CartoonDashboard/1.0"

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if args and str(args[0]).startswith(("4", "5")):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers -----------------------------------------------------------
    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _body_bytes(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return b""
        return self.rfile.read(length)

    # -- routes ------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            if not TEMPLATE.exists():
                self.send_error(500, "dashboard.html missing")
                return
            body = TEMPLATE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            query = parse_qs(parsed.query)
            try:
                since = int((query.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            self._json(JOB.status(since))
            return
        if path == "/api/meta":
            self._json(_meta())
            return
        if path == "/api/videos":
            self._json({"ok": True, "videos": _video_summaries()})
            return
        if path == "/api/youtube/status":
            query = parse_qs(parsed.query)
            video = (query.get("video") or [""])[0]
            self._json({"ok": True, **_youtube_status(video)})
            return
        if path == "/publish":
            if not PUBLISH_TEMPLATE.exists():
                self.send_error(500, "publish.html missing")
                return
            body = PUBLISH_TEMPLATE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/voices":
            try:
                from src.voice_catalog import catalog

                self._json({"ok": True, "voices": catalog()})
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "message": str(exc), "voices": []}, 503)
            return
        if path.startswith("/files/"):
            file = _resolve_public_file(path[len("/files/") :])
            if file is None:
                self.send_error(404, "Not found")
                return
            self._send_file(file)
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/start":
            ok, message = JOB.start(self._body())
            self._json({"ok": ok, "message": message}, 200 if ok else 409)
            return
        if path == "/api/stop":
            ok, message = JOB.stop()
            self._json({"ok": ok, "message": message}, 200 if ok else 409)
            return
        if path == "/api/kill-all":
            result = _kill_pipeline_processes()
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/cleanup":
            result = _cleanup_generated()
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/videos":
            self._json({"ok": True, "videos": _video_summaries()})
            return
        if path == "/api/delete-video":
            try:
                result = _delete_video(str(self._body().get("id") or ""))
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Delete failed: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/publish/suggest":
            try:
                result = _publish_suggest(self._body())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Could not write suggestions: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/publish/auto-pick":
            try:
                result = _publish_auto_pick(self._body())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Auto pick failed: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/publish/finalize":
            try:
                result = _publish_finalize(self._body())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Could not finalize: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/youtube/auth":
            try:
                result = _youtube_module().authorize_async()
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": str(exc)}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/youtube/cancel":
            try:
                result = _youtube_module().cancel_authorize()
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": str(exc)}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/youtube/upload":
            try:
                result = _upload_video_to_youtube(self._body())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Upload failed: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/ideas":
            try:
                self._json(_suggest_ideas(self._body()))
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "message": str(exc)}, 503)
            return
        if path == "/api/voice-preview":
            try:
                result = _voice_preview(self._body())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Preview failed: {exc}"}
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/voice-upload":
            try:
                query = parse_qs(urlparse(self.path).query)
                result = _voice_upload(query, self._body_bytes())
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "message": f"Upload failed: {exc}"}
            self._json(result, 200 if result.get("ok") else 400)
            return
        if path == "/api/draft":
            try:
                self._json(_draft_script(self._body()))
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "message": str(exc)}, 503)
            return
        if path == "/api/cast-draft":
            try:
                self._json(_cast_draft(self._body()))
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "message": str(exc)}, 503)
            return
        if path == "/api/cast":
            try:
                self._json(_create_cast(self._body()))
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "message": str(exc)}, 400)
            return
        self.send_error(404, "Not found")

    def do_HEAD(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/files/"):
            file = _resolve_public_file(path[len("/files/") :])
            if file is None:
                self.send_error(404, "Not found")
                return
            self._send_file(file, head_only=True)
            return
        self.send_error(404, "Not found")

    def _send_file(self, file: Path, head_only: bool = False) -> None:
        size = file.stat().st_size
        ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if file.suffix.lower() in (".mp4", ".webm"):
            ctype = f"video/{file.suffix.lower().lstrip('.')}"
        range_header = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        if range_header and range_header.startswith("bytes="):
            raw = range_header[6:]
            first, _, last = raw.partition("-")
            try:
                if first:
                    start = int(first)
                if last:
                    end = min(int(last), size - 1)
                if start < 0 or start > end or start >= size:
                    raise ValueError
                status = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        try:
            with file.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local dashboard for the story pipeline")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the browser on start")
    args = parser.parse_args(argv)

    if not (BASE_DIR / "main.py").exists():
        print("main.py not found; run this from the project root.")
        return 2

    try:
        _seed_videos()
    except Exception as exc:  # noqa: BLE001
        print(f"Could not load the video list: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Cartoon story dashboard: {url}")
    print("Press Ctrl+C to stop the server.")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down")
    finally:
        if JOB.state in ("running", "stopping"):
            JOB.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
