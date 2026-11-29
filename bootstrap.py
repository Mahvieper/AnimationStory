"""One-shot local installer for the cartoon story pipeline.

Run with the system Python:

    python bootstrap.py

It creates an isolated ``.venv``, installs the media stack, downloads Rhubarb,
the Kokoro voice bank and OFL fonts, then generates the starter art pack.

Everything is cached: re-running is cheap and only missing pieces are fetched.
No cloud API keys are required.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts" / "python.exe" if os.name == "nt" else VENV / "bin" / "python"
CACHE = Path(tempfile.gettempdir()) / "cartoon_pipeline_cache"

RHUBARB_VERSION = "1.14.0"
RHUBARB_URL = (
    "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/"
    f"v{RHUBARB_VERSION}/Rhubarb-Lip-Sync-{RHUBARB_VERSION}-Windows.zip"
)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FONT_FILES = [
    (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Bold.ttf",
        "Poppins-Bold.ttf",
    ),
    (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-SemiBold.ttf",
        "Poppins-SemiBold.ttf",
    ),
    (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Regular.ttf",
        "Poppins-Regular.ttf",
    ),
    (
        "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/"
        "NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf",
        "NotoSansDevanagari-Bold.ttf",
    ),
    (
        "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/"
        "NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Regular.ttf",
        "NotoSansDevanagari-Regular.ttf",
    ),
]


def log(message: str) -> None:
    print(f"[bootstrap] {message}", flush=True)


def run(command: list[str], **kwargs) -> int:
    log("$ " + " ".join(str(c) for c in command))
    return subprocess.call([str(c) for c in command], **kwargs)


def download(url: str, destination: Path, min_bytes: int = 20_000) -> Path:
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size >= min_bytes:
        log(f"cached: {destination.name}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    log(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "cartoon-pipeline"})
    with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        written = 0
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            if total and written % (4 * 1024 * 1024) < 256 * 1024:
                log(f"  {written / 1e6:.1f} / {total / 1e6:.1f} MB")
    if written < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download too small: {url}")
    tmp.replace(destination)
    log(f"saved {destination.name} ({written / 1e6:.1f} MB)")
    return destination


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def ensure_venv() -> Path:
    if not PYTHON.exists():
        log(f"creating virtual environment at {VENV}")
        venv.EnvBuilder(with_pip=True, clear=False).create(VENV)
    else:
        log(f"reusing virtual environment at {VENV}")
    if not PYTHON.exists():
        raise RuntimeError("virtual environment python was not created")
    run([str(PYTHON), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    return PYTHON


def ensure_rhubarb() -> None:
    exe = ROOT / "bin" / "rhubarb" / "rhubarb.exe"
    if exe.exists():
        log("Rhubarb already installed")
        return
    archive = download(RHUBARB_URL, CACHE / f"rhubarb-{RHUBARB_VERSION}.zip", 10_000_000)
    extract_dir = CACHE / f"rhubarb-{RHUBARB_VERSION}"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(extract_dir)
    candidates = list(extract_dir.rglob("rhubarb.exe"))
    if not candidates:
        raise RuntimeError("rhubarb.exe not found in the downloaded archive")
    source = candidates[0].parent
    destination = ROOT / "bin" / "rhubarb"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    log(f"Rhubarb installed to {destination}")


def ensure_kokoro() -> None:
    target = ROOT / "models" / "kokoro"
    target.mkdir(parents=True, exist_ok=True)
    local_model = Path("F:/AI/kokoro/kokoro-v1.0.onnx")
    model = target / "kokoro-v1.0.onnx"
    if not model.exists():
        if local_model.exists():
            # config.py already resolves this path; copying would duplicate 310 MB.
            log(f"reusing existing Kokoro model in place: {local_model}")
        else:
            download(f"{KOKORO_RELEASE}/kokoro-v1.0.onnx", model, 200_000_000)
    else:
        log("Kokoro model already present")

    voices = target / "voices-v1.0.bin"
    if not voices.exists():
        local_voices = Path("F:/AI/kokoro/voices-v1.0.bin")
        if local_voices.exists() and local_voices.stat().st_size > 20_000_000:
            log(f"reusing existing voice bank: {local_voices}")
            shutil.copy2(local_voices, voices)
        else:
            download(f"{KOKORO_RELEASE}/voices-v1.0.bin", voices, 20_000_000)
    else:
        log("Kokoro voice bank already present")


def ensure_fonts() -> None:
    target = ROOT / "assets" / "fonts"
    target.mkdir(parents=True, exist_ok=True)
    for url, name in FONT_FILES:
        try:
            download(url, target / name, 20_000)
        except Exception as exc:  # noqa: BLE001
            log(f"WARNING: could not fetch {name}: {exc}")


def generate_assets(force: bool = False) -> None:
    command = [str(PYTHON), "-m", "src.asset_generator"]
    if force:
        command.append("--force")
    run(command, cwd=ROOT)


def check_tools() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        log(f"{tool}: {found or 'NOT FOUND (required)'}")
    try:
        import urllib.request as request

        with request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            response.read(1)
        log("Ollama: reachable at 127.0.0.1:11434")
    except Exception:
        log("Ollama: not running (the pipeline will use its built-in story)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install everything needed to run locally")
    parser.add_argument("--skip-assets", action="store_true", help="Do not generate the art pack")
    parser.add_argument("--force-assets", action="store_true", help="Regenerate existing art")
    parser.add_argument("--check", action="store_true", help="Only report tool availability")
    args = parser.parse_args(argv)

    if args.check:
        check_tools()
        return 0

    log("Cartoon Story Pipeline bootstrap")
    check_tools()
    ensure_venv()
    ensure_rhubarb()
    ensure_kokoro()
    ensure_fonts()
    if not args.skip_assets:
        generate_assets(force=args.force_assets)

    log("")
    log("Ready. Run:")
    log(f'  {PYTHON} main.py --idea "A clever farmer outsmarts a greedy merchant" --lang en')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
