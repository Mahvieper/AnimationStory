"""Pre-production: voice every line, extract visemes, and compute scene timing."""
from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

from . import config
from .audio_qc import check_and_clean, summarise
from .lipsync_engine import LipSyncEngine
from .schemas import CharacterPlacement, Storyboard
from .props import attach_props, layout_props, make_room_for_props
from .staging import spread_stage
from .timeline import DialogueClip, SceneTimeline, StoryTimeline
from .utils import ensure_dir, get_logger, save_json
from .voice_engine import VoiceEngine


NARRATOR_VOICE_KEYS = (
    "voice_en",
    "voice_hi",
    "xtts_speaker",
    "xtts_speaker_wav",
    "voice_engine",
    "engine_override",
    "speed",
    "pitch",
)


def _profile_for(storyboard: Storyboard, name: str) -> dict:
    profile = config.character_profile(name)
    override = storyboard.characters.get(name)
    if override is not None:
        profile.update(override.model_dump())
    # The dashboard/CLI voice picker must beat both the rig and the storyboard,
    # otherwise a one-run XTTS speaker choice is silently recast.
    run_override = config.VOICE_OVERRIDES.get(name) or {}
    for key in config.VOICE_FIELDS:
        value = run_override.get(key)
        if value not in (None, ""):
            profile[key] = value
    # Storytime stories use a single narrator for every role.  Keep each
    # character's own name/accent, but borrow the narrator's voice settings.
    narrator = _narrator_name(storyboard)
    if narrator and narrator != name:
        source = config.character_profile(narrator)
        source_override = storyboard.characters.get(narrator)
        if source_override is not None:
            source.update(source_override.model_dump())
        source.update(config.VOICE_OVERRIDES.get(narrator) or {})
        for key in NARRATOR_VOICE_KEYS:
            if source.get(key) not in (None, ""):
                profile[key] = source[key]
    return profile


def _story_narrator(storyboard: Storyboard) -> str:
    """Character whose voice reads the narration, or ``""``."""
    if storyboard.narrator:
        return storyboard.narrator
    speakers: list[str] = []
    for scene in storyboard.scenes:
        for turn in scene.dialogue_turns:
            if turn.speaker not in speakers:
                speakers.append(turn.speaker)
    # A warm female storyteller is the house style, so prefer the first
    # woman who speaks over whoever happens to talk first.
    for name in speakers:
        if str(config.character_profile(name).get("gender", "")).lower() == "female":
            return name
    return speakers[0] if speakers else ""


def _narrator_name(storyboard: Storyboard) -> str:
    """Character whose voice carries a storytime story, or ``""``."""
    if not storyboard.storytime:
        return ""
    return _story_narrator(storyboard)


def _narration_profile(storyboard: Storyboard) -> dict:
    """Voice settings for the off-screen storyteller."""
    name = _story_narrator(storyboard)
    if name:
        profile = dict(_profile_for(storyboard, name))
    else:
        available = config.available_characters()
        profile = (
            dict(_profile_for(storyboard, available[0]))
            if available
            else {
                "display_name": "Narrator",
                "voice_en": "am_onyx",
                "voice_hi": "hm_omega",
                "voice_engine": "auto",
                "speed": 1.0,
                "pitch": 1.0,
                "accent": "#F2C14E",
            }
        )
    profile["display_name"] = (
        "कथावाचक" if storyboard.language == "hi" else "Narrator"
    )
    return profile



def _ensure_on_stage(storyboard: Storyboard, scene, name: str) -> None:
    if any(p.name == name for p in scene.characters_on_stage):
        return
    used = [p.x_pos for p in scene.characters_on_stage]
    x = 0.5
    for candidate in (0.5, 0.28, 0.72, 0.18, 0.82):
        if all(abs(candidate - u) > 0.12 for u in used):
            x = candidate
            break
    scene.characters_on_stage.append(
        CharacterPlacement(
            name=name,
            x_pos=x,
            y_pos=0.92,
            scale=0.95,
            facing="right",
        )
    )


def build_timeline(
    storyboard: Storyboard,
    output_dir: Path,
    voice_engine: VoiceEngine,
    lipsync_engine: LipSyncEngine,
    *,
    force: bool = False,
) -> StoryTimeline:
    logger = get_logger()
    output_dir = Path(output_dir)
    audio_dir = ensure_dir(output_dir / "audio")
    lipsync_dir = ensure_dir(output_dir / "lipsync")
    ensure_dir(output_dir / "scenes")

    scenes: list[SceneTimeline] = []
    voice_manifest: dict[str, dict] = {}
    voice_checks: list[dict] = []

    # Re-synthesise when the voice chain changes; the cached lines and viseme
    # files would otherwise keep the old (duller / mistimed) audio.
    revision_file = output_dir / "voice_revision.txt"
    revision = str(getattr(config, "VOICE_REVISION", "") or "")
    if storyboard.storytime:
        # Storytime re-casts the whole board to one narrator, so cached lines
        # from a multi-voice run must not be reused.
        revision = f"{revision}|storytime"
    stored = (
        revision_file.read_text(encoding="utf-8").strip()
        if revision_file.exists()
        else ""
    )
    if revision and stored != revision:
        # A missing marker on a workdir that already has lines means the audio
        # predates the current chain, so it must be rebuilt too.
        has_audio = any(audio_dir.glob("*.wav"))
        if stored or has_audio:
            logger.info("Voice chain changed; re-synthesising dialogue")
            force = True
    if revision:
        revision_file.write_text(revision, encoding="utf-8")

    # Story objects (elephant, pots, cart...) are drawn into the scene itself.
    attach_props(storyboard)

    for scene_index, scene in enumerate(storyboard.scenes, start=1):
        logger.info(
            "Pre-production scene %d/%d: %s (%d line%s)",
            scene_index,
            len(storyboard.scenes),
            scene.scene_id,
            len(scene.dialogue_turns),
            "" if len(scene.dialogue_turns) == 1 else "s",
        )
        profiles = {
            placement.name: _profile_for(storyboard, placement.name)
            for placement in scene.characters_on_stage
        }

        current = config.SCENE_INTRO_PAD
        clips: list[DialogueClip] = []

        # Off-screen storyteller: one voice opens each scene before the cast
        # speaks.  Narration never gets a body on stage or a mouth animation.
        narrator_profile = _narration_profile(storyboard)
        for n_index, text in enumerate(
            (str(line).strip() for line in scene.narration if str(line).strip()),
            start=1,
        ):
            stem = f"{scene.scene_id}_n{n_index:02d}_narrator"
            wav_path = audio_dir / f"{stem}.wav"
            if force or not wav_path.exists():
                line = voice_engine.synthesize(
                    text,
                    narrator_profile,
                    wav_path,
                    language=storyboard.language,
                    emotion="calm",
                )
                duration = line.duration
                voice_used = line.voice
                engine_used = getattr(voice_engine, "last_backend", "auto")
            else:
                info = sf.info(str(wav_path))
                duration = float(info.frames) / float(info.samplerate or 1)
                voice_used = narrator_profile.get(
                    "voice_hi" if storyboard.language == "hi" else "voice_en", ""
                )
                engine_used = narrator_profile.get("voice_engine", "auto")

            voice_checks.append(check_and_clean(wav_path, logger=logger))

            start = current + 0.15
            end = start + duration
            current = end + 0.45
            clips.append(
                DialogueClip(
                    turn_index=0,
                    speaker="narrator",
                    display_name=narrator_profile["display_name"],
                    text=text,
                    emotion="calm",
                    gesture="idle",
                    audio_path=wav_path,
                    duration=duration,
                    start=start,
                    end=end,
                    profile=narrator_profile,
                    is_narration=True,
                )
            )
            entry = voice_manifest.setdefault(
                "narrator",
                {
                    "display_name": narrator_profile["display_name"],
                    "voice": voice_used,
                    "engine": engine_used,
                    "xtts_speaker": narrator_profile.get("xtts_speaker", ""),
                    "xtts_speaker_wav": narrator_profile.get("xtts_speaker_wav", ""),
                    "gender": narrator_profile.get("gender", ""),
                    "age": narrator_profile.get("age", ""),
                    "speed": narrator_profile.get("speed"),
                    "pitch": narrator_profile.get("pitch"),
                    "accent": narrator_profile.get("accent"),
                    "lines": 0,
                },
            )
            entry["lines"] = entry.get("lines", 0) + 1

        for turn_index, turn in enumerate(scene.dialogue_turns, start=1):
            speaker = turn.speaker
            _ensure_on_stage(storyboard, scene, speaker)
            if speaker not in profiles:
                profiles[speaker] = _profile_for(storyboard, speaker)
            profile = profiles[speaker]

            stem = f"{scene.scene_id}_{turn_index:02d}_{speaker}"
            wav_path = audio_dir / f"{stem}.wav"
            json_path = lipsync_dir / f"{stem}.json"

            if force or not wav_path.exists():
                line = voice_engine.synthesize(
                    turn.text,
                    profile,
                    wav_path,
                    language=storyboard.language,
                    emotion=turn.emotion,
                )
                duration = line.duration
                voice_used = line.voice
                engine_used = getattr(voice_engine, "last_backend", "auto")
            else:
                info = sf.info(str(wav_path))
                duration = float(info.frames) / float(info.samplerate or 1)
                voice_used = profile.get("voice_hi" if storyboard.language == "hi" else "voice_en", "")
                engine_used = profile.get("voice_engine", "auto")

            qc = check_and_clean(wav_path, logger=logger)
            voice_checks.append(qc)
            if qc.get("status") == "cleaned" and not force:
                # The cues were mined from the noisy take; let analyze rebuild.
                json_path.unlink(missing_ok=True)

            cues_data = lipsync_engine.analyze(
                wav_path,
                json_path,
                force=force,
                text=turn.text,
                language=storyboard.language,
                storytime=storyboard.storytime,
            )
            cues = cues_data.get("mouthCues", [])

            start = current + float(turn.pause_before)
            end = start + duration
            current = end + float(turn.pause_after)

            clips.append(
                DialogueClip(
                    turn_index=turn_index,
                    speaker=speaker,
                    display_name=profile.get("display_name", speaker),
                    text=turn.text,
                    emotion=turn.emotion,
                    gesture=turn.gesture,
                    audio_path=wav_path,
                    duration=duration,
                    start=start,
                    end=end,
                    cues=cues,
                    profile=profile,
                )
            )
            voice_manifest[speaker] = {
                "display_name": profile.get("display_name", speaker),
                "voice": voice_used,
                "engine": engine_used,
                "xtts_speaker": profile.get("xtts_speaker", ""),
                "xtts_speaker_wav": profile.get("xtts_speaker_wav", ""),
                "gender": profile.get("gender", ""),
                "age": profile.get("age", ""),
                "speed": profile.get("speed"),
                "pitch": profile.get("pitch"),
                "accent": profile.get("accent"),
                "lines": voice_manifest.get(speaker, {}).get("lines", 0) + 1,
            }

        duration = config.SCENE_INTRO_PAD + current + config.SCENE_OUTRO_PAD
        # Speakers added here (not present in the storyboard) may overlap; lay
        # the final stage out again before rendering.
        spread_stage(scene)
        make_room_for_props(scene)
        layout_props(scene)
        if duration > config.MAX_SCENE_SECONDS:
            logger.warning(
                "Scene %s is %.1fs (above %.1fs); consider shortening dialogue",
                scene.scene_id,
                duration,
                config.MAX_SCENE_SECONDS,
            )
        bgm, ambience, _sfx = config.MOOD_PALETTE.get(
            scene.mood, ("village_day", "birds", "whoosh")
        )
        if scene.ambience:
            ambience = scene.ambience
        background_image = None
        if scene.background_image:
            candidate = Path(scene.background_image)
            if not candidate.is_absolute():
                # Paths written by the background stage are relative to the
                # project root (they may start with "output/...").
                candidate = (config.BASE_DIR / candidate).resolve()
            if candidate.is_file():
                background_image = candidate
            else:
                logger.warning(
                    "AI background plate missing for %s: %s (using drawn plate)",
                    scene.scene_id,
                    candidate,
                )
        scenes.append(
            SceneTimeline(
                index=scene_index,
                scene=scene,
                scene_id=scene.scene_id,
                duration=duration,
                clips=clips,
                bgm=bgm,
                ambience=ambience,
                bgm_mood=scene.mood,
                background_image=background_image,
                storytime=storyboard.storytime,
            )
        )
        logger.info(
            "  scene duration %.2fs | %s",
            duration,
            " · ".join(f"{c.display_name}:{c.duration:.1f}s" for c in clips),
        )

    timeline = StoryTimeline(
        storyboard=storyboard,
        scenes=scenes,
        transition=config.TRANSITION_SECONDS,
        output_dir=output_dir,
    )

    manifest = {
        "title": storyboard.title,
        "language": storyboard.language,
        "transition": timeline.transition,
        "total_duration": round(timeline.total_duration, 3),
        "scenes": [
            {
                "index": scene.index,
                "scene_id": scene.scene_id,
                "duration": round(scene.duration, 3),
                "bgm": scene.bgm,
                "ambience": scene.ambience,
                "mood": scene.bgm_mood,
                "background": scene.scene.background,
                "background_image": str(scene.background_image) if scene.background_image else None,
                "camera_motion": scene.scene.camera_motion,
                "characters": [
                    p.model_dump() for p in scene.scene.characters_on_stage
                ],
                "props": [p.model_dump() for p in scene.scene.props],
                "clips": [
                    {
                        "speaker": clip.speaker,
                        "display_name": clip.display_name,
                        "text": clip.text,
                        "emotion": clip.emotion,
                        "gesture": clip.gesture,
                        "start": round(clip.start, 3),
                        "end": round(clip.end, 3),
                        "duration": round(clip.duration, 3),
                        "audio": str(clip.audio_path.relative_to(output_dir)),
                        "mouth_cues": len(clip.cues),
                        "narration": clip.is_narration,
                    }
                    for clip in scene.clips
                ],
            }
            for scene in scenes
        ],
        "voices": voice_manifest,
    }
    save_json(output_dir / "timeline.json", manifest)
    save_json(output_dir / "voice_manifest.json", voice_manifest)
    if config.VOICE_NOISE_CHECK and voice_checks:
        summary = summarise(voice_checks)
        save_json(audio_dir / "voice_check.json", summary)
        if summary["cleaned"]:
            detail = " · ".join(
                f"{name} ×{count}" for name, count in sorted(summary["issues"].items())
            )
            logger.info(
                "Voice check: %d of %d lines cleaned (%s)",
                summary["cleaned"],
                summary["checked"],
                detail,
            )
        else:
            logger.info("Voice check: %d lines, no noise found", summary["checked"])
    elif not config.VOICE_NOISE_CHECK:
        logger.info("Voice check: off (CSP_VOICE_NOISE_CHECK=0)")
    logger.info(
        "Timeline ready: %.2fs across %d scenes",
        timeline.total_duration,
        len(scenes),
    )
    return timeline
