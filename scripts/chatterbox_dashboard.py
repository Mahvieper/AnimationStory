"""Local Chatterbox TTS playground for the cartoon pipeline.

Run it with the Chatterbox environment (the main ``.venv`` has no torch):

    .venv-chatterbox\\Scripts\\python.exe scripts\\chatterbox_dashboard.py --open
    # or double-click Start-Chatterbox.bat

It opens http://127.0.0.1:7861/ with a small page: type a line, pick a
reference voice, choose the language, and shape the delivery with exaggeration
and cfg weight.

The page talks to the *same* resident worker the film renderer uses
(``src/chatterbox_worker.py``), with the same reference conditioning, so what
you hear here is what a scene will sound like.  Nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.chatterbox_engine import ChatterboxClient, ChatterboxUnavailable  # noqa: E402

OUT_DIR = config.OUTPUT_DIR / "chatterbox_preview"

LANGUAGE_LABELS = {
    "hi": "Hindi",
    "en": "English",
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

DEFAULT_TEXT = "रुको! उस कमरे में कोई है… मैंने खुद उसकी आवाज़ सुनी है।"

_CLIENT: ChatterboxClient | None = None
_SPEAK_LOCK = threading.Lock()
_STATE = {"state": "idle", "message": "", "device": "", "sample_rate": 0}
_STATE_LOCK = threading.Lock()


def _voice_rows() -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for path in sorted(config.VOICES_DIR.rglob("*.wav")):
        if not path.is_file():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            label = str(path.relative_to(config.VOICES_DIR)).replace("\\", "/")
        except ValueError:
            label = path.name
        rows.append({"label": label, "path": key, "name": path.stem})
    return rows


def _default_voice(rows: list[dict]) -> str:
    for row in rows:
        if "kamini" in row["label"].lower():
            return row["path"]
    return rows[0]["path"] if rows else ""


def _set_state(**kwargs) -> None:
    with _STATE_LOCK:
        _STATE.update(kwargs)


def _get_state() -> dict:
    with _STATE_LOCK:
        return dict(_STATE)


def _client(device: str = "auto") -> ChatterboxClient:
    global _CLIENT
    with _STATE_LOCK:
        if _CLIENT is not None:
            return _CLIENT
    chosen = None if device == "auto" else device
    client = ChatterboxClient(device=chosen)
    with _STATE_LOCK:
        if _CLIENT is None:
            _CLIENT = client
        return _CLIENT


def warm_up(device: str = "auto") -> None:
    """Load the worker (and the model) in the background."""
    _set_state(state="loading", message="Loading Chatterbox Multilingual…")
    started = time.time()
    try:
        client = _client(device)
        client.start()
        _set_state(
            state="ready",
            message=f"Ready in {time.time() - started:.1f}s",
            device=client.device,
            sample_rate=client.sample_rate,
        )
    except Exception as exc:  # noqa: BLE001
        _set_state(state="error", message=f"{type(exc).__name__}: {exc}")


def synthesize(payload: dict) -> dict:
    text = " ".join(str(payload.get("text") or "").split())
    if not text:
        return {"ok": False, "message": "Type a line first."}
    if len(text) > 600:
        text = text[:600].rsplit(" ", 1)[0] + "…"
    language = str(payload.get("language") or "hi")
    if language not in LANGUAGE_LABELS:
        return {"ok": False, "message": f"Unsupported language: {language}"}
    reference = str(payload.get("voice") or "").strip()
    if not reference or not Path(reference).is_file():
        return {"ok": False, "message": "Pick a reference voice first."}
    try:
        exaggeration = min(1.5, max(0.0, float(payload.get("exaggeration", 0.5))))
        cfg_weight = min(1.0, max(0.0, float(payload.get("cfg_weight", 0.5))))
    except (TypeError, ValueError):
        return {"ok": False, "message": "Sliders must be numbers."}

    with _SPEAK_LOCK:
        if _get_state()["state"] == "error":
            _set_state(state="loading", message="Restarting the worker…")
        started = time.time()
        try:
            client = _client()
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            stem = Path(reference).stem
            out = OUT_DIR / f"{stamp}_{stem}_{language}.wav"
            seconds = client.synthesize(
                text,
                out,
                speaker_wav=reference,
                language=language,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        except ChatterboxUnavailable as exc:
            _set_state(state="error", message=str(exc))
            return {"ok": False, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            _set_state(state="error", message=f"{type(exc).__name__}: {exc}")
            return {"ok": False, "message": f"{type(exc).__name__}: {exc}"}
    _set_state(state="ready", message="Ready")
    return {
        "ok": True,
        "url": f"/audio/{out.name}",
        "seconds": round(seconds, 2),
        "render_seconds": round(time.time() - started, 1),
        "voice": Path(reference).name,
        "language": language,
        "path": str(out),
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chatterbox TTS · Kahani Studio</title>
<style>
  :root{
    --bg:#0b1220; --card:#111c2e; --line:#1e2c44; --text:#e7eefb;
    --muted:#93a6c4; --accent:#6ea8fe; --ok:#34d399; --bad:#f87171;
  }
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;background:radial-gradient(1200px 600px at 20% -10%,#16233a 0%,var(--bg) 55%);color:var(--text);font:15px/1.5 system-ui,"Segoe UI",sans-serif}
  .wrap{max-width:920px;margin:0 auto;padding:48px 20px 64px}
  header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:8px}
  h1{font-size:1.4rem;margin:0;letter-spacing:.2px}
  .pill{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;border:1px solid var(--line);background:#0e1726;color:var(--muted);font-size:.8rem}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--muted);box-shadow:0 0 0 3px rgba(147,166,196,.15)}
  .pill.ready .dot{background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.18)}
  .pill.loading .dot{background:#fbbf24;animation:pulse 1s infinite}
  .pill.error .dot{background:var(--bad);box-shadow:0 0 0 3px rgba(248,113,113,.18)}
  @keyframes pulse{50%{opacity:.35}}
  .sub{color:var(--muted);margin:6px 0 26px}
  .card{background:linear-gradient(180deg,#121f33,#0f1929);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:0 18px 48px rgba(0,0,0,.35)}
  label{display:block;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:0 0 7px}
  textarea,select,input[type=number]{width:100%;background:#0b1524;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:11px 12px;font:inherit}
  textarea{min-height:104px;resize:vertical;line-height:1.6}
  textarea:focus,select:focus{outline:2px solid rgba(110,168,254,.45);outline-offset:1px}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
  .sliders{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}
  .slider{display:flex;align-items:center;gap:10px}
  .slider input{flex:1;accent-color:var(--accent)}
  .val{font-variant-numeric:tabular-nums;color:var(--muted);min-width:3.1em;text-align:right;font-size:.85rem}
  .actions{display:flex;align-items:center;gap:12px;margin-top:22px;flex-wrap:wrap}
  button{font:inherit;border-radius:10px;border:1px solid #3d6fc4;background:linear-gradient(180deg,#3f7fdc,#2f63b5);color:#fff;padding:11px 22px;font-weight:600;cursor:pointer}
  button:hover{filter:brightness(1.08)}
  button:disabled{opacity:.55;cursor:progress}
  .hint{color:var(--muted);font-size:.85rem}
  audio{width:100%;margin-top:20px;filter:invert(.92) hue-rotate(180deg);border-radius:10px;background:#0b1524}
  .out{margin-top:14px;font-size:.85rem;color:var(--muted);word-break:break-all}
  .out b{color:var(--text);font-weight:600}
  .err{color:var(--bad)}
  footer{margin-top:26px;color:#6f82a0;font-size:.8rem}
  code{background:#0b1524;border:1px solid var(--line);border-radius:6px;padding:1px 6px}
  @media(max-width:640px){.row,.sliders{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Chatterbox TTS</h1>
    <span class="pill" id="pill"><span class="dot"></span><span id="pillText">checking…</span></span>
  </header>
  <p class="sub">The voice engine the film renderer uses. Type a line, pick a reference voice, and listen — all local.</p>

  <div class="card">
    <label for="text">Line to speak</label>
    <textarea id="text" spellcheck="false">__DEFAULT_TEXT__</textarea>

    <div class="row">
      <div>
        <label for="language">Language</label>
        <select id="language">__LANGUAGES__</select>
      </div>
      <div>
        <label for="voice">Reference voice</label>
        <select id="voice">__VOICES__</select>
      </div>
    </div>

    <div class="sliders">
      <div>
        <label>Exaggeration <span class="hint">— more drama</span></label>
        <div class="slider">
          <input id="exaggeration" type="range" min="0" max="1.5" step="0.05" value="0.5">
          <span class="val" id="exVal">0.50</span>
        </div>
      </div>
      <div>
        <label>CFG weight <span class="hint">— closer to reference</span></label>
        <div class="slider">
          <input id="cfg" type="range" min="0" max="1" step="0.05" value="0.5">
          <span class="val" id="cfgVal">0.50</span>
        </div>
      </div>
    </div>

    <div class="actions">
      <button id="speak">▶ Speak</button>
      <span class="hint" id="hint">First run loads the model (~1 min).</span>
    </div>

    <audio id="player" controls style="display:none"></audio>
    <div class="out" id="out"></div>
  </div>

  <footer>
    Same worker and reference conditioning as the renderer. Renders land in
    <code>output/chatterbox_preview/</code>. Voices come from
    <code>assets/voices/**/*.wav</code>.
  </footer>
</div>

<script>
  const $ = (s) => document.querySelector(s);
  const pill = $("#pill"), pillText = $("#pillText");
  const speak = $("#speak"), hint = $("#hint"), out = $("#out"), player = $("#player");

  const ex = $("#exaggeration"), cfg = $("#cfg");
  ex.addEventListener("input", () => $("#exVal").textContent = Number(ex.value).toFixed(2));
  cfg.addEventListener("input", () => $("#cfgVal").textContent = Number(cfg.value).toFixed(2));

  function setPill(state, text) {
    pill.className = "pill " + (state || "");
    pillText.textContent = text;
  }

  async function poll() {
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      const s = await r.json();
      if (s.state === "ready") {
        setPill("ready", `ready · ${s.device || "auto"} · ${s.sample_rate || 24000} Hz`);
        hint.textContent = "Ready. Press Speak.";
        return;
      }
      if (s.state === "error") {
        setPill("error", "worker failed");
        hint.textContent = s.message || "Worker failed.";
        return;
      }
      if (s.state === "idle") {
        setPill("", "idle · loads on first line");
        hint.textContent = "Press Speak to load the model.";
        return;
      }
      setPill("loading", s.state === "loading" ? "loading model…" : "starting…");
      hint.textContent = s.message || "Loading Chatterbox Multilingual…";
      setTimeout(poll, 2500);
    } catch (err) {
      setPill("error", "server unavailable");
      setTimeout(poll, 4000);
    }
  }

  async function run() {
    const text = $("#text").value.trim();
    if (!text) { hint.textContent = "Type a line first."; return; }
    speak.disabled = true;
    setPill("loading", "speaking…");
    hint.textContent = "Synthesising… the first line after a fresh start can take a while.";
    out.textContent = "";
    try {
      const r = await fetch("/api/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language: $("#language").value,
          voice: $("#voice").value,
          exaggeration: Number(ex.value),
          cfg_weight: Number(cfg.value),
        }),
      });
      const data = await r.json();
      if (!data.ok) {
        hint.textContent = data.message || "Generation failed.";
        setPill("error", "failed");
        return;
      }
      player.src = data.url + "?t=" + Date.now();
      player.style.display = "";
      player.play().catch(() => {});
      setPill("ready", "ready · " + (data.seconds + "s clip"));
      hint.textContent = "Done.";
      out.innerHTML = `<b>${data.seconds}s</b> audio · ${data.render_seconds}s to render · ${data.voice} · ${data.language}<br>${data.path}`;
    } catch (err) {
      hint.textContent = "Request failed: " + err.message;
      setPill("error", "request failed");
    } finally {
      speak.disabled = false;
    }
  }

  speak.addEventListener("click", run);
  poll();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "KahaniChatterbox/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quiet console
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            voices = _voice_rows()
            default = _default_voice(voices)
            voice_html = "".join(
                f'<option value="{_attr(row["path"])}"'
                f'{" selected" if row["path"] == default else ""}>{_attr(row["label"])}</option>'
                for row in voices
            ) or '<option value="">No WAV files in assets/voices</option>'
            lang_html = "".join(
                f'<option value="{code}"{" selected" if code == "hi" else ""}>{name} ({code})</option>'
                for code, name in LANGUAGE_LABELS.items()
            )
            page = (
                PAGE.replace("__DEFAULT_TEXT__", _attr(DEFAULT_TEXT))
                .replace("__LANGUAGES__", lang_html)
                .replace("__VOICES__", voice_html)
            )
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            state = _get_state()
            self._json(
                {
                    **state,
                    "voices": len(_voice_rows()),
                    "language": "hi",
                    "out_dir": str(OUT_DIR),
                }
            )
            return
        if path.startswith("/audio/"):
            name = Path(unquote(path[len("/audio/"):])).name
            candidate = (OUT_DIR / name).resolve()
            try:
                candidate.relative_to(OUT_DIR.resolve())
            except ValueError:
                self._json({"ok": False, "message": "Bad path."}, 400)
                return
            if not candidate.is_file():
                self._json({"ok": False, "message": "Not found."}, 404)
                return
            ctype = mimetypes.guess_type(candidate.name)[0] or "audio/wav"
            data = candidate.read_bytes()
            self._send(200, data, ctype)
            return
        self._json({"detail": "Not Found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/speak":
            self._json({"ok": False, "message": "Not found."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("expected an object")
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "message": f"Bad request: {exc}"}, 400)
            return
        result = synthesize(payload)
        self._json(result, 200 if result.get("ok") else 400)


def _attr(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chatterbox TTS preview dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--open", action="store_true", help="Open the page in a browser")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load the model at startup instead of on the first line "
        "(needs a free GPU if a film is rendering)",
    )
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)

    config.CHATTERBOX_TIMEOUT = max(60, int(args.timeout))
    if not config.CHATTERBOX_PYTHON or not Path(config.CHATTERBOX_PYTHON).is_file():
        print(
            "Chatterbox is not installed. Create the environment first:\n"
            "  python -m venv .venv-chatterbox\n"
            "  .venv-chatterbox\\Scripts\\pip install chatterbox-tts",
            flush=True,
        )
        return 1

    voices = _voice_rows()
    print(f"Chatterbox TTS dashboard: {len(voices)} reference voices", flush=True)
    for row in voices:
        print(f"  - {row['label']}", flush=True)

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"Port {args.port} is busy ({exc}). Try --port {args.port + 1}.", flush=True)
        return 1
    server.daemon_threads = True

    if args.preload:
        threading.Thread(target=warm_up, args=(args.device,), daemon=True).start()

    url = f"http://{args.host}:{args.port}/"
    print(f"Open {url}  (Ctrl+C stops it)", flush=True)
    if args.open:
        try:
            webbrowser.open(url, new=1, autoraise=True)
        except Exception:  # noqa: BLE001
            pass

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with _STATE_LOCK:
            client = _CLIENT
        if client is not None:
            client.close()
        print("Chatterbox dashboard stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
