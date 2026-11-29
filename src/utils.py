"""Small shared helpers: logging, subprocesses, media probes and downloads."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import requests

from . import config

LOGGER_NAME = "cartoon_story_pipeline"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(verbose: bool = False, log_dir: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        logger.setLevel(logging.DEBUG if verbose else logging.INFO)
        return logger

    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_dir / f"run_{stamp}.log", encoding="utf-8"
        )
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
            )
        )
        file_handler.setLevel(logging.DEBUG)
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


# ---------------------------------------------------------------------------
# Files / JSON
# ---------------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)
    return path


def atomic_write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def slugify(value: str, max_len: int = 60) -> str:
    value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE).strip().lower()
    value = re.sub(r"[\s_-]+", "-", value)
    value = value.strip("-")
    return (value or "story")[:max_len]


def hash_file(path: Path, algorithm: str = "sha1") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_size(num_bytes: int | float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------
def run_command(
    command: Sequence[str | os.PathLike],
    *,
    cwd: Path | None = None,
    timeout: int | None = 600,
    check: bool = False,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    cmd = [str(part) for part in command]
    logger = get_logger()
    logger.debug("RUN %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=env,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Executable not found: {cmd[0]}") from exc
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def ffprobe_json(path: Path) -> dict:
    proc = run_command(
        [
            config.FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=120,
        check=True,
    )
    return json.loads(proc.stdout or "{}")


def media_info(path: Path) -> dict:
    """Compact summary used for manifests and verification."""
    info = ffprobe_json(path)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    result = {
        "path": str(path),
        "duration": round(duration, 3),
        "size_bytes": int(fmt.get("size") or 0),
        "format": fmt.get("format_name"),
        "video": None,
        "audio": None,
    }
    if video:
        rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
        try:
            num, den = rate.split("/")
            fps = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        result["video"] = {
            "codec": video.get("codec_name"),
            "width": int(video.get("width") or 0),
            "height": int(video.get("height") or 0),
            "fps": round(fps, 3),
            "pix_fmt": video.get("pix_fmt"),
            "duration": float(video.get("duration") or duration),
        }
    if audio:
        result["audio"] = {
            "codec": audio.get("codec_name"),
            "sample_rate": int(audio.get("sample_rate") or 0),
            "channels": int(audio.get("channels") or 0),
            "duration": float(audio.get("duration") or duration),
        }
    return result


def audio_duration(path: Path) -> float:
    try:
        info = ffprobe_json(path)
        return float(info.get("format", {}).get("duration") or 0.0)
    except Exception:
        return 0.0


def encoder_available(name: str) -> bool:
    proc = run_command(
        [config.FFMPEG, "-hide_banner", "-encoders"], timeout=60
    )
    return name in (proc.stdout or "")


def detect_encoders() -> list[str]:
    proc = run_command([config.FFMPEG, "-hide_banner", "-encoders"], timeout=60)
    text = proc.stdout or ""
    return [name for name in config.PREFERRED_ENCODERS if name in text]


def test_encoder(name: str, work_dir: Path) -> bool:
    """Encode two frames to verify the encoder works on this machine."""
    work_dir.mkdir(parents=True, exist_ok=True)
    probe = work_dir / f"encoder_probe_{name}.mp4"
    proc = run_command(
        [
            config.FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x223344:s=320x180:d=0.2",
            "-c:v",
            name,
            "-preset",
            "p1" if name == "h264_nvenc" else "ultrafast",
            "-y",
            str(probe),
        ],
        timeout=120,
    )
    ok = proc.returncode == 0 and probe.exists() and probe.stat().st_size > 0
    probe.unlink(missing_ok=True)
    return ok


def choose_encoder(work_dir: Path | None = None) -> str:
    """Pick the fastest working hardware encoder, else libx264."""
    logger = get_logger()
    available = detect_encoders()
    work_dir = work_dir or (config.OUTPUT_DIR / "_probe")
    for name in available:
        if name == "libx264":
            continue
        if test_encoder(name, work_dir):
            logger.info("Using hardware encoder: %s", name)
            return name
    logger.info("Using software encoder: libx264")
    return "libx264"


def encoder_args(encoder: str, *, final: bool = False) -> list[str]:
    if encoder == "h264_nvenc":
        if final:
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                config.FINAL_CQ,
                "-b:v",
                "0",
                "-maxrate",
                config.FINAL_BITRATE,
                "-bufsize",
                "24M",
            ]
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-b:v", "0"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "20", "-qp_p", "22"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", "20"]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "slow" if final else "veryfast",
        "-crf",
        "18" if final else config.INTERMEDIATE_CRF,
    ]


# ---------------------------------------------------------------------------
# FFmpeg filter escaping
# ---------------------------------------------------------------------------
def ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a Windows path for use inside an FFmpeg filter argument."""
    value = str(path).replace("\\", "/")
    value = value.replace("'", r"\'")
    value = value.replace(":", r"\:")
    return value


def ffmpeg_filter_rel(path: Path | str, base: Path | None = None) -> str:
    """Path for a filter argument, relative to ``base`` when possible.

    FFmpeg's filter-graph parser consumes one level of backslash escaping before
    the sub-filter's own option parser sees it, which mangles a Windows drive
    colon (``F\\:/...`` arrives as ``F`` + ``/...``). Passing a relative path
    removes the colon entirely, so the caller must run FFmpeg with ``cwd=base``.
    """
    target = Path(path).resolve()
    root = Path(base or config.BASE_DIR).resolve()
    try:
        relative = target.relative_to(root)
    except ValueError:
        return ffmpeg_filter_path(target)
    return relative.as_posix().replace("'", r"\'")


def run_ffmpeg(
    args: Sequence[str],
    *,
    timeout: int | None = 3600,
    check: bool = True,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess:
    command = [config.FFMPEG, "-hide_banner", "-y", *[str(a) for a in args]]
    proc = run_command(command, timeout=timeout, cwd=cwd)
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").splitlines()[-30:])
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}):\n{tail}")
    return proc


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def download_file(
    url: str,
    destination: Path,
    *,
    min_bytes: int = 1024,
    timeout: int = 120,
) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger()
    logger.info("Downloading %s", url)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        written = 0
        last_report = time.time()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if time.time() - last_report > 5:
                    if total:
                        logger.info(
                            "  %.1f / %.1f MB (%.0f%%)",
                            written / 1e6,
                            total / 1e6,
                            100 * written / total,
                        )
                    else:
                        logger.info("  %.1f MB", written / 1e6)
                    last_report = time.time()
    if written < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download too small ({written} bytes) for {url}"
        )
    tmp.replace(destination)
    logger.info("Saved %s (%s)", destination, human_size(written))
    return destination


def extract_zip(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)
    return destination


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:d}:{rest:05.2f}"


def chunked(iterable: Iterable, size: int):
    bucket = []
    for item in iterable:
        bucket.append(item)
        if len(bucket) >= size:
            yield bucket
            bucket = []
    if bucket:
        yield bucket


def safe_unlink(path: Path) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def find_free_port(start: int = 8188, end: int = 8200) -> int:
    import socket

    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start
