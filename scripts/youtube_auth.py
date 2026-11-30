"""Connect this pipeline to a YouTube channel, once.

    python scripts/youtube_auth.py

It opens Google's consent page in your browser, then stores a refresh token in
secrets/youtube_token.json. Nothing else in the pipeline needs Google login.

Before running, create an OAuth client once:

 1. https://console.cloud.google.com/  → create (or pick) a project
 2. APIs & Services → Library → enable "YouTube Data API v3"
 3. APIs & Services → OAuth consent screen → External → add yourself as a
    test user (Publishing status may stay in "Testing"; tokens then expire
    after 7 days, so publish the app when you are happy with it)
 4. APIs & Services → Credentials → Create credentials → OAuth client ID →
    Application type "Desktop app"
 5. Download the JSON and save it as
    F:\\AI\\cartoon-story-pipeline\\secrets\\youtube_client_secret.json

Then run this script again. Use --check to only report the current status.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, youtube_upload  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect the pipeline to YouTube.")
    parser.add_argument("--check", action="store_true", help="Only print the current status")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL instead")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for consent")
    args = parser.parse_args(argv)

    secret = youtube_upload.client_secret_path()
    print(f"OAuth client : {secret} ({'found' if secret.is_file() else 'MISSING'})")
    print(f"Token        : {youtube_upload.token_path()}")

    if args.check:
        info = youtube_upload.status()
        print(f"Connected    : {info['authorized']}")
        print(f"Channel      : {info['channel'] or '-'}")
        print(f"Privacy      : {info['privacy']}")
        if info.get("auth_message"):
            print(f"Note         : {info['auth_message']}")
        return 0 if info["authorized"] else 1

    if not secret.is_file():
        print()
        print("Create a Desktop-app OAuth client first (see the docstring at the")
        print("top of scripts/youtube_auth.py) and save it to the path above.")
        return 2

    try:
        result = youtube_upload.authorize(
            open_browser=not args.no_browser,
            timeout=args.timeout,
            on_url=lambda url: print(f"\nOpen this URL to connect:\n{url}\n"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\nFailed: {exc}")
        return 1

    print(f"\nConnected to: {result.get('channel') or '(channel name unavailable)'}")
    print(f"Token saved : {youtube_upload.token_path()}")
    print(f"Default privacy: {config.YOUTUBE_PRIVACY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
