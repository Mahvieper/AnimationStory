"""Thin client for the resident XTTS worker (runs in the XTTS-WebUI venv)."""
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


class XttsUnavailable(RuntimeError):
    pass


class XttsClient:
    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        python: Path | None = None,
        device: str | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.logger = get_logger()
        self.model_dir = Path(model_dir or config.XTTS_MODEL_DIR or "")
        self.python = Path(python or config.XTTS_PYTHON or "")
        self.device = device or config.XTTS_DEVICE
        self.worker = Path(config.XTTS_WORKER)
        self.log_path = Path(log_path or config.LOGS_DIR / "xtts_worker.log")
        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._log_handle = None
        self._failed: str | None = None
        self._ready = False

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(
            config.XTTS_ENABLED
            and self.model_dir
            and self.model_dir.exists()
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
                    self.logger.debug("XTTS worker noise: %s", line[:300])
        except Exception as exc:  # noqa: BLE001
            self.logger.debug("XTTS reader stopped: %s", exc)
        finally:
            self._queue.put(None)

    def _wait_for(self, *, want_ready: bool = False, timeout: float = 600.0) -> dict:
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise XttsUnavailable("XTTS worker timed out")
            try:
                message = self._queue.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    raise XttsUnavailable(
                        f"XTTS worker exited with code {self._proc.returncode}"
                    )
                continue
            if message is None:
                raise XttsUnavailable("XTTS worker closed its output stream")
            if message.get("event") == "ready":
                self._ready = True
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
            raise XttsUnavailable("XTTS is not installed / enabled")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("a", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.logger.info(
            "Starting XTTS worker (model %s, %s)", self.model_dir.name, self.device
        )
        self._proc = subprocess.Popen(
            [
                str(self.python),
                str(self.worker),
                str(self.model_dir),
                self.device,
            ],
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
            ready = self._wait_for(want_ready=True, timeout=300)
        except Exception as exc:  # noqa: BLE001
            self._failed = str(exc)
            self.close()
            raise XttsUnavailable(str(exc)) from exc
        speakers = ready.get("speakers") or []
        self.logger.info("XTTS ready (%d voices, %s)", len(speakers), ready.get("device"))

    # ------------------------------------------------------------------
    def synthesize(
        self,
        text: str,
        out_path: Path,
        *,
        speaker: str,
        speaker_wav: str | None = None,
        language: str = "hi",
        speed: float = 1.0,
        temperature: float = 0.65,
        top_p: float = 0.80,
        repetition_penalty: float = 2.0,
    ) -> float:
        """Synthesize one line. Returns the audio duration in seconds."""
        if self._failed:
            raise XttsUnavailable(self._failed)
        self.start()
        assert self._proc is not None and self._proc.stdin is not None
        request = {
            "text": text,
            "language": language,
            "speaker": speaker,
            "speed": round(float(speed), 4),
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
            "out": str(Path(out_path).resolve()),
        }
        if speaker_wav:
            request["speaker_wav"] = str(Path(speaker_wav).resolve())
        try:
            self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self._failed = f"XTTS worker stdin closed: {exc}"
            raise XttsUnavailable(self._failed) from exc
        response = self._wait_for(timeout=config.XTTS_TIMEOUT)
        if not response.get("ok"):
            raise XttsUnavailable(
                f"XTTS synthesis failed: {response.get('error', 'unknown')}"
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

    def __enter__(self) -> "XttsClient":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:  # best-effort cleanup
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
