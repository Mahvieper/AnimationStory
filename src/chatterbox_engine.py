"""Thin client for the resident Chatterbox Multilingual worker."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from . import config
from .utils import get_logger


class ChatterboxUnavailable(RuntimeError):
    pass


class ChatterboxClient:
    def __init__(
        self,
        *,
        python: Path | None = None,
        device: str | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.logger = get_logger()
        self.python = Path(python or config.CHATTERBOX_PYTHON or "")
        self.device = device or config.CHATTERBOX_DEVICE
        self.worker = Path(config.CHATTERBOX_WORKER)
        self.log_path = Path(
            log_path or config.LOGS_DIR / "chatterbox_worker.log"
        )
        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._log_handle = None
        self._failed: str | None = None
        self._ready = False
        self.sample_rate = 24000

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(
            config.CHATTERBOX_ENABLED
            and self.python.exists()
            and self.worker.exists()
        )

    @property
    def error(self) -> str | None:
        return self._failed

    def _reader_loop(self, stream) -> None:
        try:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._queue.put(json.loads(line))
                except ValueError:
                    self.logger.debug("Chatterbox worker noise: %s", line[:300])
        except Exception as exc:  # noqa: BLE001
            self.logger.debug("Chatterbox reader stopped: %s", exc)
        finally:
            self._queue.put(None)

    def _wait_for(self, *, want_ready: bool = False, timeout: float = 900.0) -> dict:
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise ChatterboxUnavailable("Chatterbox worker timed out")
            try:
                message = self._queue.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    raise ChatterboxUnavailable(
                        f"Chatterbox worker exited with code {self._proc.returncode}"
                    )
                continue
            if message is None:
                raise ChatterboxUnavailable("Chatterbox worker closed its output stream")
            if message.get("event") == "ready":
                self._ready = True
                self.sample_rate = int(message.get("sample_rate") or 24000)
                if want_ready:
                    return message
                continue
            if message.get("event") == "bye":
                continue
            return message

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.available:
            raise ChatterboxUnavailable("Chatterbox is not installed / enabled")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("a", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.logger.info("Starting Chatterbox worker (%s)", self.device)
        self._proc = subprocess.Popen(
            [str(self.python), str(self.worker), self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            cwd=str(config.BASE_DIR),
            creationflags=creationflags,
        )
        self._reader = threading.Thread(
            target=self._reader_loop, args=(self._proc.stdout,), daemon=True
        )
        self._reader.start()
        try:
            # First launch downloads ~3 GB of model weights; allow for that.
            ready = self._wait_for(want_ready=True, timeout=1800)
        except Exception as exc:  # noqa: BLE001
            self._failed = str(exc)
            self.close()
            raise ChatterboxUnavailable(str(exc)) from exc
        if ready.get("event") != "ready":
            self._failed = str(ready.get("error") or "worker did not become ready")
            self.close()
            raise ChatterboxUnavailable(self._failed)
        self.logger.info(
            "Chatterbox ready (%s, %d Hz)", ready.get("device"), self.sample_rate
        )

    # ------------------------------------------------------------------
    def synthesize(
        self,
        text: str,
        out_path: Path,
        *,
        speaker_wav: str,
        language: str = "hi",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
    ) -> float:
        """Synthesize one line. Returns the audio duration in seconds."""
        if self._failed:
            raise ChatterboxUnavailable(self._failed)
        self.start()
        assert self._proc is not None and self._proc.stdin is not None
        request = {
            "text": text,
            "language": language,
            "speaker_wav": str(Path(speaker_wav).resolve()),
            "exaggeration": round(float(exaggeration), 3),
            "cfg_weight": round(float(cfg_weight), 3),
            "out": str(Path(out_path).resolve()),
        }
        try:
            self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self._failed = f"Chatterbox worker stdin closed: {exc}"
            raise ChatterboxUnavailable(self._failed) from exc
        response = self._wait_for(timeout=config.CHATTERBOX_TIMEOUT)
        if not response.get("ok"):
            raise ChatterboxUnavailable(
                f"Chatterbox synthesis failed: {response.get('error', 'unknown')}"
            )
        return float(response.get("duration") or 0.0)

    # ------------------------------------------------------------------
    def close(self) -> None:
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write('{"command": "shutdown"}\n')
                    proc.stdin.flush()
                proc.wait(timeout=8)
            except Exception:  # noqa: BLE001
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
        self._proc = None
        self._ready = False
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_handle = None

    def __enter__(self) -> "ChatterboxClient":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # best-effort cleanup
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
