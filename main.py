"""Command line entry point for the local cartoon story pipeline.

Examples
--------
    python main.py --idea "A clever farmer outsmarts a greedy merchant" --lang en
    python main.py --script-file stories/my_story.txt --lang hi
    python main.py --storyboard stories/storyboard.json --no-llm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from src import config
from src.animator import render_scene_video, render_still
from src.audio_mixer import build_scene_audio
from src.cast_manager import prepare_cast
from src.comfy_backgrounds import generate_scene_backgrounds
from src.hook import build_hook
from src.lipsync_engine import LipSyncEngine
from src.production import build_timeline
from src.story_planner import load_storyboard, plan_story
from src.subtitles import build_ass, build_cue_images
from src.utils import (
    ensure_dir,
    format_seconds,
    get_logger,
    media_info,
    save_json,
    setup_logging,
    slugify,
)
from src.video_assembler import assemble
from src.voice_engine import VoiceEngine


# Bump when the renderer's staging/camera art changes so cached scene clips
# are rebuilt even though the storyboard text did not change.
RENDER_REVISION = "cinematic-5"
_DIGEST_CACHE: dict[str, tuple[int, int, str]] = {}


def _file_digest(path: Path) -> str:
    """SHA-1 of a rig asset, cached by size/mtime for repeat scene checks."""
    stat = path.stat()
    key = str(path)
    cached = _DIGEST_CACHE.get(key)
    if cached and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
        return cached[2]
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _DIGEST_CACHE[key] = (stat.st_size, stat.st_mtime_ns, value)
    return value


def _rig_signature(names) -> str:
    """Hash rig art content so touching rig.json does not invalidate clips."""
    digest = hashlib.sha1()
    for name in sorted(set(names)):
        folder = config.CHARACTERS_DIR / name
        for filename in (
            "rig.json",
            "body.png",
            "head.png",
            "hair.png",
            "eyes_open.png",
            "eyes_closed.png",
        ):
            path = folder / filename
            if path.exists():
                digest.update(f"{name}/{filename}:{_file_digest(path)}|".encode())
        for path in sorted(folder.glob("arm_*.png")):
            digest.update(f"{name}/{path.name}:{_file_digest(path)}|".encode())
        # Mouth art lives in its own layers; a lip-sync redraw must invalidate
        # cached scenes even when the body and head are untouched.
        for path in sorted(folder.glob("mouth_*.png")):
            digest.update(f"{name}/{path.name}:{_file_digest(path)}|".encode())
    return digest.hexdigest()[:8]


def _save_first_frame(video: Path, out_path: Path) -> bool:
    """Write frame 0 of the master as the poster (exact hover hand-off)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            [
                config.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and out_path.is_file()


def _upload_to_youtube(
    video: Path,
    thumbnail: Path | None,
    storyboard,
    manifest: dict,
    *,
    privacy: str | None = None,
) -> None:
    """CLI path: pick the best packaging text, then upload once."""
    from src import publish_ideas, youtube_upload

    logger = get_logger()
    if not youtube_upload.authorized():
        logger.warning(
            "YouTube is not connected. Run: python scripts/youtube_auth.py"
        )
        return
    language = str(getattr(storyboard, "language", "hi") or "hi")
    context = publish_ideas.context_from(manifest, storyboard.model_dump())
    result = publish_ideas.suggest(context, count=5)
    sets = publish_ideas.score_sets(result["sets"], language)
    if not sets:
        logger.warning("YouTube upload skipped: no packaging text was produced.")
        return
    pick = publish_ideas.auto_pick(sets, language)
    title_set = sets[int(pick.get("title_index") or 0)]
    desc_set = sets[int(pick.get("description_index") or 0)]
    logger.info("YouTube title: %s", title_set.get("title"))
    outcome = youtube_upload.upload(
        video,
        title=str(title_set.get("title") or getattr(storyboard, "title", "")),
        description=str(desc_set.get("description") or ""),
        tags=list(desc_set.get("tags") or []),
        thumbnail=thumbnail,
        privacy=privacy,
        language=language,
        notify=lambda message: logger.info("YouTube: %s", message),
    )
    logger.info("YouTube: %s (%s)", outcome.url, outcome.privacy)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a fully local 2D cartoon story video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--idea", help="One-line story idea for the local LLM")
    source.add_argument("--script", help="Raw script text to adapt")
    source.add_argument("--script-file", type=Path, help="Path to a script .txt file")
    source.add_argument("--storyboard", type=Path, help="Existing storyboard JSON")

    parser.add_argument("--lang", choices=["en", "hi", "hinglish"], default="en")
    parser.add_argument("--output", type=Path, help="Final MP4 path")
    parser.add_argument("--workdir", type=Path, help="Intermediate files directory")
    parser.add_argument("--model", help="Model override (Gemini or Ollama name)")
    parser.add_argument("--scenes", type=int, help="Force the number of scenes (1-8)")
    parser.add_argument(
        "--target-seconds",
        type=float,
        help="Approximate finished video length in seconds",
    )
    parser.add_argument(
        "--cast",
        help="Comma-separated character names the story may use",
    )
    parser.add_argument("--style", help="Tone / art-direction hint for the LLM")
    parser.add_argument(
        "--voices-file",
        type=Path,
        help="JSON of per-character voice overrides",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "ollama"],
        help="Story writer: auto (Gemini first, Ollama fallback), gemini only, or ollama only",
    )
    parser.add_argument(
        "--no-llm", action="store_true", help="Skip the story LLM, use built-in story"
    )
    parser.add_argument("--no-subtitles", action="store_true")
    parser.add_argument(
        "--no-hook",
        action="store_true",
        help="Skip the cold-open hook shot (thumbnail then comes from scene 1)",
    )
    parser.add_argument(
        "--youtube",
        action="store_true",
        help="Upload the finished film to the connected YouTube channel",
    )
    parser.add_argument(
        "--youtube-privacy",
        choices=["public", "unlisted", "private"],
        help="Override the default YouTube privacy for this upload",
    )
    parser.add_argument("--no-assets", action="store_true", help="Do not auto-generate art")
    parser.add_argument(
        "--ai-characters",
        action="store_true",
        help="Paint new cast members in ComfyUI as 3/4-view sheets and slice them",
    )
    parser.add_argument(
        "--repaint-characters",
        action="store_true",
        help=(
            "Regenerate cast rigs that were hand-drawn as ComfyUI 3/4-view sheets "
            "(implies --ai-characters; old rigs are backed up under output/character_backups)"
        ),
    )
    parser.add_argument(
        "--no-ai-backgrounds",
        action="store_true",
        help="Skip ComfyUI background generation and use drawn plates",
    )
    parser.add_argument(
        "--no-xtts",
        action="store_true",
        help="Force the Kokoro fallback instead of XTTS voices",
    )
    parser.add_argument("--force", action="store_true", help="Re-render everything")
    parser.add_argument(
        "--storytime",
        action="store_true",
        help="One narrator for every role, waist-up staging, 3-shape mouths",
    )
    parser.add_argument(
        "--no-narration",
        action="store_true",
        help="Ignore storyteller lines and render dialogue only",
    )
    parser.add_argument(
        "--narrator",
        default="",
        help="Character whose voice reads the narration",
    )
    parser.add_argument("--encoder", help="Force a specific FFmpeg encoder")
    parser.add_argument("--stills", action="store_true", help="Save one still per scene")
    parser.add_argument("--preview-only", action="store_true", help="Stop after stills")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _cast_names(args: argparse.Namespace) -> list[str] | None:
    if not args.cast:
        return None
    names = [part.strip() for part in str(args.cast).split(",") if part.strip()]
    return names or None


def _load_source(args: argparse.Namespace):
    if args.storyboard:
        return load_storyboard(args.storyboard, language=None)
    common = dict(
        model=args.model,
        use_llm=not args.no_llm,
        scene_count=args.scenes,
        target_seconds=args.target_seconds,
        cast=_cast_names(args),
        style=args.style,
    )
    if args.script_file:
        text = args.script_file.read_text(encoding="utf-8-sig")
        return plan_story(text, args.lang, is_script=True, **common)
    if args.script:
        return plan_story(args.script, args.lang, is_script=True, **common)
    return plan_story(args.idea, args.lang, is_script=False, **common)


def run(args: argparse.Namespace) -> int:
    started = time.time()
    logger = setup_logging(args.verbose, config.LOGS_DIR)
    config.ensure_directories()

    if getattr(args, "provider", None):
        config.STORY_PROVIDER = args.provider
        logger.info("Story writer: %s", config.STORY_PROVIDER)

    if args.voices_file:
        try:
            overrides = json.loads(args.voices_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            logger.error("Could not read voice overrides: %s", exc)
            return 2
        config.set_voice_overrides(overrides)
        logger.info("Voice overrides: %s", ", ".join(sorted(config.VOICE_OVERRIDES)))

    if args.no_xtts:
        config.TTS_MODE = "kokoro"

    repaint_cast = bool(getattr(args, "repaint_characters", False))
    if getattr(args, "ai_characters", False) or repaint_cast:
        config.AI_CHARACTERS = True
        logger.info(
            "AI character sheets: on%s",
            " (repainting hand-drawn rigs)" if repaint_cast else " (new rigs only)",
        )

    if not args.no_assets:
        from src.asset_generator import generate_all

        generate_all(force=False)

    storyboard = _load_source(args)
    if args.style:
        storyboard.style = args.style
    if getattr(args, "storytime", False):
        storyboard.storytime = True
    if getattr(args, "narrator", ""):
        storyboard.narrator = str(args.narrator).strip()
    if getattr(args, "no_narration", False):
        for scene in storyboard.scenes:
            scene.narration = []
    slug = slugify(storyboard.title or "story")
    output_path = Path(args.output) if args.output else config.OUTPUT_DIR / f"{slug}.mp4"
    workdir = Path(args.workdir) if args.workdir else config.OUTPUT_DIR / f"{slug}_work"
    ensure_dir(workdir)
    if config.VOICE_OVERRIDES:
        save_json(workdir / "voice_overrides.json", config.VOICE_OVERRIDES)

    logger.info("Story: %s [%s]", storyboard.title, storyboard.language)

    # Dynamic cast: draw any new villager and give every character a unique voice.
    cast_info = prepare_cast(
        storyboard,
        create_rigs=not args.no_assets,
        prefer_ai=True if (config.AI_CHARACTERS or repaint_cast) else None,
        rebuild_non_ai=repaint_cast,
    )
    cast_names = [m.name for m in storyboard.cast]
    logger.info(
        "Cast (%d): %s",
        len(storyboard.cast),
        ", ".join(
            f"{storyboard.characters[m.name].display_name} [{storyboard.characters[m.name].xtts_speaker or storyboard.characters[m.name].voice_hi}]"
            for m in storyboard.cast
            if m.name in storyboard.characters
        )
        or ", ".join(cast_names),
    )
    if cast_info.get("created"):
        logger.info("New rigs: %s", ", ".join(cast_info["created"]))

    # Snapshot the final voice assignment so the manifest always explains who
    # sounds like what, even when no overrides were supplied.
    voice_snapshot: dict[str, dict] = {}
    for name, info in (cast_info.get("voices") or {}).items():
        row = dict(info)
        profile = storyboard.characters.get(name)
        if profile is not None:
            row["display_name"] = profile.display_name
            row["display_hi"] = profile.display_hi
            row["speaker"] = profile.xtts_speaker or row.get("speaker")
            row["speaker_wav"] = profile.xtts_speaker_wav or row.get("speaker_wav", "")
            row["engine"] = profile.voice_engine or row.get("engine")
            row["voice_hi"] = profile.voice_hi
            row["voice_en"] = profile.voice_en
        voice_snapshot[name] = row
    if voice_snapshot:
        save_json(workdir / "voices.json", voice_snapshot)
    save_json(workdir / "storyboard.json", storyboard.model_dump())

    # AI background plates: one story-driven painting per scene.
    ai_backgrounds: dict[str, str] = {}
    if config.AI_BACKGROUNDS and not args.no_ai_backgrounds:
        try:
            produced = generate_scene_backgrounds(
                storyboard,
                workdir / "backgrounds",
                force=args.force,
            )
            ai_backgrounds = {k: str(v) for k, v in produced.items()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("AI background generation failed; using drawn plates: %s", exc)
        save_json(workdir / "storyboard.json", storyboard.model_dump())

    voice_engine = VoiceEngine()
    lipsync_engine = LipSyncEngine()
    if not lipsync_engine.available:
        logger.warning("Rhubarb not found; energy-based visemes will be used")

    try:
        timeline = build_timeline(
            storyboard,
            workdir,
            voice_engine,
            lipsync_engine,
            force=args.force,
        )
    finally:
        voice_engine.close()

    # build_timeline knows which backend actually voiced each line; fold that
    # into the cast snapshot so the report never claims XTTS when Chatterbox ran.
    manifest_path = workdir / "voice_manifest.json"
    if voice_snapshot and manifest_path.exists():
        try:
            produced = json.loads(manifest_path.read_text(encoding="utf-8"))
            for name, info in produced.items():
                if name in voice_snapshot:
                    voice_snapshot[name]["engine"] = info.get(
                        "engine", voice_snapshot[name].get("engine")
                    )
            save_json(workdir / "voices.json", voice_snapshot)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not merge voice manifest: %s", exc)

    scene_videos: list[Path] = []
    scene_audios: list[Path] = []

    if args.preview_only:
        for scene in timeline.scenes:
            still = workdir / "stills" / f"{scene.scene_id}.png"
            render_still(scene, min(scene.duration * 0.45, 2.5), still)
            logger.info("Still: %s", still)
        logger.info("Preview only: stopping before rendering")
        return 0

    # Cache scene renders per story content, not per scene slot: a new story
    # that reuses dashboard_story_work must not inherit the previous clips.
    voice_sig = hashlib.sha1(
        json.dumps(
            {
                name: [
                    profile.xtts_speaker,
                    profile.xtts_speaker_wav,
                    profile.voice_engine,
                    profile.speed,
                    profile.pitch,
                ]
                for name, profile in storyboard.characters.items()
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:8]

    for scene in timeline.scenes:
        rig_sig = _rig_signature(p.name for p in scene.scene.characters_on_stage)
        scene_sig = hashlib.sha1(
            (
                scene.scene.model_dump_json()
                + f"|{scene.duration:.3f}|{scene.bgm}|{scene.ambience}|{voice_sig}|{rig_sig}|{RENDER_REVISION}|{config.VOICE_REVISION}"
            ).encode("utf-8")
        ).hexdigest()[:10]
        video_path = workdir / "scenes" / f"{scene.scene_id}_{scene_sig}.mp4"
        audio_path = workdir / "scenes" / f"{scene.scene_id}_{scene_sig}.wav"
        scene_videos.append(
            render_scene_video(scene, video_path, force=args.force)
        )
        scene_audios.append(build_scene_audio(scene, audio_path, force=args.force))

    if args.stills:
        for scene in timeline.scenes:
            still = workdir / "stills" / f"{scene.scene_id}.png"
            render_still(scene, min(scene.duration * 0.45, 2.5), still)
            logger.info("Still: %s", still)

    ass_path = None
    cue_images: list[tuple[float, float, Path]] = []
    if not args.no_subtitles:
        ass_path = build_ass(timeline, workdir / "subtitles.ass")
        cue_images = build_cue_images(
            timeline,
            workdir / "cues",
            enabled=not args.no_subtitles,
        )

    hook_shot = None
    if not args.no_hook:
        # The hook shot holds the hero's mouth open, so it must be redrawn when
        # the rig art or renderer changes — otherwise the poster keeps the old
        # (buggy) face even though the scenes were re-rendered.
        hook_dir = workdir / "hook"
        hook_rev = "|".join(
            (
                RENDER_REVISION,
                str(getattr(config, "VOICE_REVISION", "")),
                _rig_signature(
                    name
                    for scene in timeline.scenes
                    for name in (p.name for p in scene.scene.characters_on_stage)
                ),
            )
        )
        rev_file = hook_dir / "revision.txt"
        try:
            hook_force = args.force or rev_file.read_text(encoding="utf-8").strip() != hook_rev
        except OSError:
            hook_force = True
        try:
            hook_shot = build_hook(timeline, hook_dir, force=hook_force)
            rev_file.write_text(hook_rev, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hook shot skipped: %s", exc)

    assemble(
        timeline,
        scene_videos,
        scene_audios,
        output_path,
        hook=(hook_shot.video, hook_shot.audio) if hook_shot else None,
        hook_seconds=hook_shot.seconds if hook_shot else 0.0,
        ass_path=ass_path,
        cue_images=cue_images,
        encoder=args.encoder,
    )

    # The poster is literally frame 0 of the master: no crop, no caption, no
    # re-grade, so hovering a thumbnail hands off to the video with no jump.
    thumbnail = workdir / "thumbnail.jpg"
    if not _save_first_frame(output_path, thumbnail):
        try:
            render_still(
                timeline.scenes[0], min(2.0, timeline.scenes[0].duration * 0.5), thumbnail
            )
        except Exception:  # noqa: BLE001
            thumbnail = None  # type: ignore[assignment]

    info = media_info(output_path)
    elapsed = time.time() - started
    manifest = {
        "title": storyboard.title,
        "language": storyboard.language,
        "style": storyboard.style,
        "output": str(output_path),
        "duration": info["duration"],
        "scenes": len(timeline.scenes),
        "transition": timeline.transition,
        "video": info.get("video"),
        "audio": info.get("audio"),
        "size_bytes": info.get("size_bytes"),
        "subtitles": str(ass_path) if ass_path else None,
        "subtitle_cues": str(workdir / "cues") if cue_images else None,
        "hook": (
            {
                "enabled": True,
                "seconds": hook_shot.seconds,
                "text": hook_shot.text,
                "video": str(hook_shot.video),
            }
            if hook_shot
            else {"enabled": False}
        ),
        "thumbnail_is_frame0": bool(hook_shot),
        "voices": str(workdir / "voices.json") if voice_snapshot else None,
        "voice_engine": (
            "chatterbox"
            if config.CHATTERBOX_ENABLED and config.TTS_MODE in {"auto", "chatterbox"}
            else "xtts"
            if config.XTTS_ENABLED and config.TTS_MODE != "kokoro"
            else "kokoro"
        ),
        "cast": [
            {
                "name": m.name,
                "display_name": storyboard.characters[m.name].display_name,
                "gender": storyboard.characters[m.name].gender,
                "age": storyboard.characters[m.name].age,
                "voice": storyboard.characters[m.name].xtts_speaker
                or storyboard.characters[m.name].voice_hi,
                "rig": str(config.CHARACTERS_DIR / m.name),
            }
            for m in storyboard.cast
            if m.name in storyboard.characters
        ],
        "ai_backgrounds": ai_backgrounds,
        "thumbnail": str(thumbnail) if thumbnail else None,
        "render_seconds": round(elapsed, 2),
        "timeline": str(workdir / "timeline.json"),
    }
    save_json(output_path.with_suffix(".manifest.json"), manifest)

    if args.youtube:
        try:
            _upload_to_youtube(
                output_path,
                thumbnail,
                storyboard,
                manifest,
                privacy=args.youtube_privacy,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("YouTube upload skipped: %s", exc)

    logger.info("-" * 62)
    logger.info("DONE in %s", format_seconds(elapsed))
    logger.info("Video : %s", output_path)
    logger.info(
        "Info  : %.2fs | %sx%s @ %s fps | %.1f MB",
        info["duration"],
        (info.get("video") or {}).get("width"),
        (info.get("video") or {}).get("height"),
        (info.get("video") or {}).get("fps"),
        (info.get("size_bytes") or 0) / 1e6,
    )
    logger.info("Audio : %s | %s Hz | %sch", (info.get("audio") or {}).get("codec"), (info.get("audio") or {}).get("sample_rate"), (info.get("audio") or {}).get("channels"))
    logger.info("-" * 62)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception as exc:  # noqa: BLE001
        logger = get_logger()
        logger.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
