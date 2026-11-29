"""Start the local Ollama server on demand.

The pipeline is fully local and should not require the user to remember to
launch Ollama before a render.  :func:`ensure_running` probes the API and, when
the host is local and the server is down, launches ``ollama serve`` detached
from the pipeline process and waits for the API to answer.

Nothing here talks to a cloud service.  Set ``CSP_OLLAMA_AUTOSTART=0`` to keep
the old behaviour (fall back to the deterministic storyboard when Ollama is
closed), or ``CSP_OLLAMA_BIN`` to point at a specific ``ollama.exe``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import config
from .utils import get_logger

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]"}


def _is_local(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def api_ready(timeout: float = 2.0) -> bool:
    """Return True when the Ollama HTTP API answers."""
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=timeout)
        return response.status_code == 200
    except Exception:  # noqa: BLE001 - connection refused, timeout, DNS, ...
        return False


def list_models(timeout: float = 2.0) -> list[str]:
    """Return the installed model names, or an empty list when unreachable."""
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=timeout)
        if response.status_code != 200:
            return []
        return [
            item.get("name", "")
            for item in response.json().get("models", [])
            if item.get("name")
        ]
    except Exception:  # noqa: BLE001
        return []


def wait_for_models(timeout: float = 8.0, poll: float = 0.5) -> list[str]:
    """Poll ``/api/tags`` until models appear or the grace period ends.

    Ollama can answer on the port for a moment before its model registry is
    ready, which otherwise produces a spurious empty dropdown.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        models = list_models()
        if models or time.monotonic() >= deadline:
            return models
        time.sleep(poll)


def find_ollama() -> str | None:
    """Locate ``ollama.exe`` from the environment or common install paths."""
    for key in ("CSP_OLLAMA_BIN", "OLLAMA_BIN"):
        configured = os.environ.get(key)
        if configured:
            path = Path(configured).expanduser()
            if path.is_file():
                return str(path)

    found = shutil.which("ollama")
    if found:
        return found

    candidates: list[Path] = []
    local = os.environ.get("LOCALAPPDATA")
    program_files = os.environ.get("PROGRAMFILES")
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)")
    if local:
        candidates += [
            Path(local) / "Programs" / "Ollama" / "ollama.exe",
            Path(local) / "Programs" / "Ollama" / "ollama app.exe",
        ]
    if program_files:
        candidates.append(Path(program_files) / "Ollama" / "ollama.exe")
    if program_files_x86:
        candidates.append(Path(program_files_x86) / "Ollama" / "ollama.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _launch(binary: str) -> subprocess.Popen | None:
    name = Path(binary).name.lower()
    args = [binary, "serve"] if name == "ollama.exe" else [binary]

    kwargs: dict = {}
    if os.name == "nt":
        flags = 0
        for flag in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW"):
            flags |= getattr(subprocess, flag, 0)
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True

    try:
        return subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            **kwargs,
        )
    except OSError:
        return None


def ensure_running(timeout: float | None = None) -> tuple[bool, str]:
    """Make sure Ollama is reachable, starting it locally when needed.

    Returns ``(ready, message)``.  ``message`` is suitable for a log line.
    """
    logger = get_logger()
    if api_ready():
        return True, "Ollama already running"

    if not config.OLLAMA_AUTOSTART:
        return False, "Ollama is not running (autostart disabled)"

    if not _is_local(config.OLLAMA_URL):
        return False, (
            f"Ollama at {config.OLLAMA_URL} is not reachable "
            "(remote host, not auto-started)"
        )

    binary = find_ollama()
    if not binary:
        return False, (
            "Ollama is not running and ollama.exe was not found; "
            "install it or set CSP_OLLAMA_BIN"
        )

    logger.info("Ollama is not running; starting %s", binary)
    process = _launch(binary)
    if process is None:
        return False, "Ollama could not be started"

    wait = float(config.OLLAMA_START_TIMEOUT if timeout is None else timeout)
    deadline = time.monotonic() + max(1.0, wait)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            # The launcher may have handed off to the desktop app; keep probing
            # the API for a moment instead of failing immediately.
            break
        time.sleep(0.5)
        if api_ready(1.0):
            logger.info("Ollama is ready")
            return True, "Ollama started"
    if api_ready(2.0):
        logger.info("Ollama is ready")
        return True, "Ollama started"
    return False, f"Ollama did not answer within {int(wait)}s"
