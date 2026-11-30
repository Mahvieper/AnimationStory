"""YouTube upload for finished films.

The pipeline renders and packages everything locally; this module is the only
place that talks to Google. It uses the official resumable upload API so a
6-minute 1080p master survives a flaky connection, sets the thumbnail from the
film's own frame 0, and writes the returned video id back into the publish
package.

Credentials are two files, both ignored by git:

    secrets/youtube_client_secret.json   OAuth "Desktop app" client
    secrets/youtube_token.json           created by scripts/youtube_auth.py

The dashboard can start the consent flow itself (``authorize_async``), so a
user never has to touch a terminal: click Connect, approve in the browser that
opens, and the token lands in the same place.
"""
from __future__ import annotations

import json
import threading
import time
import webbrowser
import wsgiref.simple_server
import wsgiref.util
from dataclasses import dataclass
from pathlib import Path

from . import config
from .utils import get_logger

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

# 24 = Entertainment, the closest fit for family storytime cartoons.
CATEGORY_ID = "24"
MAX_TITLE = 100
MAX_DESCRIPTION = 5000
MAX_TAGS_CHARS = 480

_TOKEN_LOCK = threading.Lock()
_AUTH_LOCK = threading.RLock()
# "cancel" is a per-attempt Event: cancel and relaunch never affect each other.
_AUTH_STATE: dict = {
    "state": "idle",
    "message": "",
    "channel": "",
    "url": "",
    "started_at": 0.0,
    "generation": 0,
    "cancel": None,
}


class YouTubeError(RuntimeError):
    """A user-readable upload/auth failure."""


@dataclass
class UploadResult:
    video_id: str
    url: str
    privacy: str
    channel: str = ""

    def as_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "url": self.url,
            "privacy": self.privacy,
            "channel": self.channel,
        }


def client_secret_path() -> Path:
    return Path(config.YOUTUBE_CLIENT_SECRET)


def token_path() -> Path:
    return Path(config.YOUTUBE_TOKEN)


def configured() -> bool:
    """True when a client secret exists, i.e. the app can ask for consent."""
    return client_secret_path().is_file()


def authorized() -> bool:
    return configured() and token_path().is_file()


def _load_credentials():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
    except ImportError as exc:  # noqa: BLE001
        raise YouTubeError(
            "YouTube support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    path = token_path()
    if not path.is_file():
        raise YouTubeError("YouTube is not connected yet.")
    try:
        creds = Credentials.from_authorized_user_file(str(path), SCOPES)
    except (OSError, ValueError) as exc:
        raise YouTubeError(f"Stored YouTube token is unreadable: {exc}") from exc
    if creds.expired and creds.refresh_token:
        with _TOKEN_LOCK:
            try:
                creds.refresh(Request())
            except Exception as exc:  # noqa: BLE001 - network, revoked, invalid_client
                raise YouTubeError(
                    "YouTube authorisation is no longer valid; press Connect to sign in again."
                ) from exc
            _write_token(creds)
    if not creds.valid:
        raise YouTubeError("YouTube authorisation expired; reconnect the channel.")
    return creds


def _write_token(creds) -> None:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(creds.to_json(), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _service(creds=None):
    try:
        from googleapiclient.discovery import build
    except ImportError as exc:  # noqa: BLE001
        raise YouTubeError(
            "YouTube support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return build("youtube", "v3", credentials=creds or _load_credentials(), cache_discovery=False)


def channel_name(creds=None) -> str:
    """The authorised channel's display name, or '' when unavailable."""
    try:
        service = _service(creds)
        rows = service.channels().list(part="snippet", mine=True).execute()
        items = rows.get("items") or []
        return items[0]["snippet"]["title"] if items else ""
    except Exception:  # noqa: BLE001 - a name is cosmetic
        return ""


def status() -> dict:
    """Everything the UI needs to render the YouTube card."""
    with _AUTH_LOCK:
        state = {k: v for k, v in _AUTH_STATE.items() if k != "cancel"}
    info = {
        "configured": configured(),
        "authorized": False,
        "channel": state.get("channel") or "",
        "client_secret": str(client_secret_path()),
        "token": str(token_path()),
        "privacy": config.YOUTUBE_PRIVACY,
        "auth_state": state.get("state"),
        "auth_message": state.get("message"),
        "auth_url": state.get("url") if state.get("state") == "waiting" else "",
    }
    if not authorized():
        return info
    try:
        creds = _load_credentials()
    except YouTubeError as exc:
        info["auth_message"] = str(exc)
        return info
    info["authorized"] = True
    if not info["channel"]:
        info["channel"] = channel_name(creds)
        _AUTH_STATE["channel"] = info["channel"]
    return info


def _flow():
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # noqa: BLE001
        raise YouTubeError(
            "YouTube support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    path = client_secret_path()
    if not path.is_file():
        raise YouTubeError(
            "Missing OAuth client file. Create a Desktop app client in Google "
            f"Cloud Console and save it as {path}."
        )
    return InstalledAppFlow.from_client_secrets_file(str(path), SCOPES)


class _ConsentPage:
    """Tiny redirect catcher; remembers the query string Google sends."""

    def __init__(self, message: str) -> None:
        self.message = message
        self.last_request_uri: str | None = None

    def __call__(self, environ, start_response):
        self.last_request_uri = wsgiref.util.request_uri(environ, include_query=True)
        body = (
            "<!doctype html><meta charset=\"utf-8\">"
            "<title>Kahani Studio</title>"
            "<body style=\"margin:0;min-height:100vh;display:grid;place-items:center;"
            "background:#0d1522;color:#e8eef9;font-family:system-ui,sans-serif\">"
            "<div style=\"text-align:center;max-width:34rem;padding:24px\">"
            f"<h1 style=\"font-size:1.35rem\">{self.message}</h1>"
            "<p style=\"color:#9db0cc\">You can close this tab.</p>"
            "</div></body>"
        ).encode("utf-8")
        start_response(
            "200 OK",
            [
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]


def authorize(
    *,
    open_browser: bool = True,
    timeout: int = 300,
    cancel: threading.Event | None = None,
    on_url=None,
) -> dict:
    """Run the consent flow and store the refresh token.

    ``cancel`` lets the dashboard abort a pending attempt; ``on_url`` receives
    the consent URL as soon as it exists (used by the CLI).
    """
    cancel = cancel or threading.Event()
    flow = _flow()
    page = _ConsentPage("YouTube connected. Return to Kahani Studio.")
    server = wsgiref.simple_server.make_server("localhost", 0, page)
    server.timeout = 0.5  # wake up regularly so cancel is quick
    try:
        flow.redirect_uri = f"http://localhost:{server.server_port}/"
        url, _ = flow.authorization_url(
            access_type="offline",
            prompt="consent",
            include_granted_scopes="true",
        )
        with _AUTH_LOCK:
            if cancel.is_set():
                raise YouTubeError("Consent cancelled.")
            _AUTH_STATE.update(
                state="waiting",
                message="Waiting for Google consent…",
                url=url,
                started_at=time.time(),
            )
        if on_url:
            on_url(url)
        if open_browser:
            try:
                webbrowser.open(url, new=1, autoraise=True)
            except Exception:  # noqa: BLE001 - the URL is still shown
                pass
        deadline = time.time() + max(30, int(timeout))
        while not cancel.is_set() and time.time() < deadline and not page.last_request_uri:
            try:
                server.handle_request()
            except OSError:  # server closed under us
                break
        if cancel.is_set():
            raise YouTubeError(
                "Consent cancelled. Press Connect to open the consent page again."
            )
        if not page.last_request_uri:
            raise YouTubeError(
                "Timed out waiting for Google consent. Press Connect to try again."
            )
        flow.fetch_token(
            authorization_response=page.last_request_uri.replace("http://", "https://", 1)
        )
        creds = flow.credentials
        with _AUTH_LOCK:
            if cancel.is_set():
                raise YouTubeError("Consent cancelled.")
    except YouTubeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise YouTubeError(f"Google consent failed: {exc}") from exc
    finally:
        try:
            server.server_close()
        except OSError:
            pass
    _write_token(creds)
    name = channel_name(creds)
    with _AUTH_LOCK:
        if cancel.is_set():
            raise YouTubeError("Consent cancelled.")
        _AUTH_STATE.update(state="done", message="Connected", channel=name, url="")
    get_logger().info("YouTube connected: %s", name or "(channel name unavailable)")
    return {"ok": True, "channel": name}


def authorize_async() -> dict:
    """Start (or restart) consent in a worker thread so HTTP returns at once."""
    if not configured():
        return {
            "ok": False,
            "message": (
                "No OAuth client file yet. Save a Google Cloud 'Desktop app' "
                f"client as {client_secret_path()}, then press Connect again."
            ),
        }
    event = threading.Event()
    with _AUTH_LOCK:
        previous = _AUTH_STATE.get("cancel")
        if previous is not None:
            previous.set()  # retire the previous attempt while the lock is held
        _AUTH_STATE["generation"] = int(_AUTH_STATE.get("generation") or 0) + 1
        gen = _AUTH_STATE["generation"]
        _AUTH_STATE["cancel"] = event
        restarted = _AUTH_STATE.get("state") == "waiting"
        _AUTH_STATE.update(state="waiting", message="Starting the consent page…", url="")

    def worker() -> None:
        try:
            authorize(cancel=event)
        except Exception as exc:  # noqa: BLE001
            with _AUTH_LOCK:
                current = _AUTH_STATE.get("generation") == gen
                if current:
                    _AUTH_STATE.update(state="error", message=str(exc), url="")
            if current:
                get_logger().warning("YouTube connect failed: %s", exc)

    threading.Thread(target=worker, daemon=True).start()
    return {
        "ok": True,
        "message": (
            "Opened a fresh Google consent page."
            if restarted
            else "A Google consent page is opening in your browser."
        ),
    }


def cancel_authorize() -> dict:
    """Abort a pending consent attempt and go back to idle."""
    with _AUTH_LOCK:
        event = _AUTH_STATE.get("cancel")
        if event is not None:
            event.set()  # inside the lock so the worker cannot re-arm "waiting"
        _AUTH_STATE["generation"] = int(_AUTH_STATE.get("generation") or 0) + 1
        was_waiting = _AUTH_STATE.get("state") == "waiting"
        _AUTH_STATE.update(
            state="idle",
            message=(
                "Consent cancelled. Press Connect to open the consent page again."
                if was_waiting
                else "Not connected."
            ),
            url="",
        )
    return {"ok": True, "message": "Consent cancelled."}


def _clip(text: str, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value[: limit - 1].rstrip() + "…" if len(value) > limit else value


def _clean_tags(tags: list[str] | None, title: str, description: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in tags or []:
        tag = " ".join(str(raw or "").replace("#", " ").split()).strip()
        if not tag or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        out.append(tag)
    # YouTube counts the whole tag field against 500 characters.
    budget = MAX_TAGS_CHARS - len(title) - len(description) - 40
    kept: list[str] = []
    used = 0
    for tag in out:
        cost = len(tag) + 3
        if used + cost > max(80, budget):
            break
        kept.append(tag)
        used += cost
    return kept[:15]


def upload(
    video: Path,
    *,
    title: str,
    description: str,
    tags: list[str] | None = None,
    thumbnail: Path | None = None,
    privacy: str | None = None,
    category_id: str | None = None,
    language: str = "hi",
    progress=None,
    notify=None,
) -> UploadResult:
    """Upload one master and return its watch URL.

    ``progress`` receives a float 0..1 and ``notify`` receives short strings for
    the dashboard log. Both are optional.
    """
    try:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:  # noqa: BLE001
        raise YouTubeError(
            "YouTube support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    video = Path(video)
    if not video.is_file():
        raise YouTubeError(f"Video file is missing: {video}")
    privacy = (privacy or config.YOUTUBE_PRIVACY or "public").lower()
    if privacy not in {"public", "unlisted", "private"}:
        raise YouTubeError(f"Unknown privacy setting: {privacy}")
    title = _clip(title, MAX_TITLE) or "Hindi Kahani"
    description = _clip(description, MAX_DESCRIPTION)
    tags = _clean_tags(tags, title, description)

    creds = _load_credentials()
    service = _service(creds)
    channel = channel_name(creds)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": category_id or config.YOUTUBE_CATEGORY,
            "defaultLanguage": language,
            "defaultAudioLanguage": language,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
            "license": "youtube",
            "embeddable": True,
        },
    }
    media = MediaFileUpload(
        str(video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True
    )
    request = service.videos().insert(
        part="snippet,status", body=body, media_body=media, notifySubscribers=True
    )

    if notify:
        notify(f"Uploading to YouTube as {privacy}…")
    response = None
    attempt = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            attempt = 0
        except HttpError as exc:
            if exc.resp.status in {500, 502, 503, 504} and attempt < 5:
                attempt += 1
                wait = 2 ** attempt
                if notify:
                    notify(f"YouTube hiccup ({exc.resp.status}); retrying in {wait}s…")
                time.sleep(wait)
                continue
            raise YouTubeError(_http_message(exc)) from exc
        if status and progress:
            progress(min(1.0, float(status.progress())))

    video_id = str(response.get("id") or "")
    if not video_id:
        raise YouTubeError("YouTube accepted the upload but returned no video id.")

    if thumbnail is not None and Path(thumbnail).is_file():
        try:
            service.thumbnails().set(
                videoId=video_id, media_body=MediaFileUpload(str(thumbnail))
            ).execute()
            if notify:
                notify("Thumbnail set from frame 0.")
        except HttpError as exc:
            if notify:
                notify(f"Thumbnail upload skipped: {_http_message(exc)}")

    if progress:
        progress(1.0)
    url = f"https://youtu.be/{video_id}"
    if notify:
        notify(f"Live on YouTube: {url}")
    return UploadResult(video_id=video_id, url=url, privacy=privacy, channel=channel)


def _http_message(exc) -> str:
    """Turn a Google API error into something a person can act on."""
    status = getattr(getattr(exc, "resp", None), "status", 0)
    reason = ""
    detail = ""
    try:
        payload = json.loads(exc.content.decode("utf-8", "replace"))
        error = payload.get("error") or {}
        errors = error.get("errors") or []
        if errors:
            reason = str(errors[0].get("reason") or "")
            detail = str(errors[0].get("message") or "")
        detail = detail or str(error.get("message") or "")
    except (ValueError, AttributeError):
        pass
    if reason == "quotaExceeded":
        return (
            "YouTube daily upload quota reached (about 6 uploads per day). "
            "Try again after midnight Pacific time."
        )
    if reason in {"uploadLimitExceeded", "youtubeSignupRequired"}:
        return "This Google account cannot upload yet; check YouTube channel verification."
    if status == 401:
        return "YouTube authorisation expired; press Connect to sign in again."
    if status == 403:
        return f"YouTube refused the upload: {detail or reason or 'forbidden'}"
    if detail:
        return f"YouTube error {status}: {detail}"
    return f"YouTube error {status or '?'}: {exc}"
