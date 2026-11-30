"""Final assembly: hook shot, crossfades, subtitle burn-in and hardware encoding."""
from __future__ import annotations

import re
from pathlib import Path

from . import config
from .timeline import StoryTimeline
from .utils import (
    choose_encoder,
    encoder_args,
    ffmpeg_filter_rel,
    get_logger,
    media_info,
    run_ffmpeg,
)

_ENCODER_CACHE: dict[str, str] = {}


def resolve_encoder(work_dir: Path, override: str | None = None) -> str:
    if override:
        return override
    key = str(work_dir)
    if key not in _ENCODER_CACHE:
        _ENCODER_CACHE[key] = choose_encoder(work_dir)
    return _ENCODER_CACHE[key]


def _xfade_offset(durations: list[float], index: int, transition: float) -> float:
    """Offset for the i-th xfade (joining scene i-1 and i)."""
    return sum(durations[:index]) - transition * index


_ASS_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")


def _shift_ass(path: Path | None, delta: float) -> Path | None:
    """Slide every subtitle cue later by the hook's length."""
    if path is None or delta <= 0 or not Path(path).exists():
        return path
    out_path = Path(path).with_name(f"{Path(path).stem}_hooked.ass")
    lines: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("Dialogue:"):
            lines.append(line)
            continue
        head, _, rest = line.partition(":")
        parts = rest.split(",", 9)
        for index in (1, 2):
            if index < len(parts):
                match = _ASS_TIME.match(parts[index].strip())
                if match:
                    hours, minutes, seconds, centis = (int(v) for v in match.groups())
                    total = hours * 3600 + minutes * 60 + seconds + centis / 100 + delta
                    parts[index] = (
                        f"{int(total // 3600)}:{int(total % 3600 // 60):02d}:"
                        f"{total % 60:05.2f}"
                    )
        lines.append(f"{head}:" + ",".join(parts))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def assemble(
    timeline: StoryTimeline,
    scene_videos: list[Path],
    scene_audios: list[Path],
    out_path: Path,
    *,
    hook: tuple[Path, Path] | None = None,
    hook_seconds: float = 0.0,
    ass_path: Path | None = None,
    cue_images: list[tuple[float, float, Path]] | None = None,
    encoder: str | None = None,
) -> Path:
    logger = get_logger()
    if len(scene_videos) != len(scene_audios):
        raise ValueError("Scene video/audio counts do not match")
    if not scene_videos:
        raise ValueError("No scenes to assemble")

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene_videos = [Path(p).resolve() for p in scene_videos]
    scene_audios = [Path(p).resolve() for p in scene_audios]
    transition = timeline.transition
    durations = [scene.duration for scene in timeline.scenes]

    shift = 0.0
    if hook is not None:
        hook_video, hook_audio = (Path(hook[0]).resolve(), Path(hook[1]).resolve())
        scene_videos.insert(0, hook_video)
        scene_audios.insert(0, hook_audio)
        shift = max(0.0, float(hook_seconds))
        durations.insert(0, shift or 1.0)
        cue_images = [
            (start + shift, end + shift, image)
            for start, end, image in (cue_images or [])
        ]
        ass_path = _shift_ass(ass_path, shift)

    chosen = resolve_encoder(out_path.parent, encoder)
    logger.info("Assembling %d clips with %s", len(scene_videos), chosen)

    command: list[str] = ["-hide_banner", "-loglevel", "error", "-y"]
    for video, audio in zip(scene_videos, scene_audios):
        command.extend(["-i", str(video), "-i", str(audio)])

    # Subtitle overlays are pre-shaped RGBA PNGs looped for their cue length.
    cue_inputs = len(scene_videos) * 2
    for index, (start, end, image) in enumerate(cue_images or []):
        duration = max(0.25, float(end) - float(start))
        command.extend(
            [
                "-loop", "1",
                "-framerate", str(config.FPS),
                "-t", f"{duration:.3f}",
                "-i", str(image),
            ]
        )

    filters: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index in range(len(scene_videos)):
        video_in = index * 2
        audio_in = index * 2 + 1
        filters.append(
            f"[{video_in}:v]settb=AVTB,setpts=PTS-STARTPTS,fps={config.FPS},"
            f"format=yuv420p[v{index}]"
        )
        filters.append(
            f"[{audio_in}:a]aresample={48000},aformat=sample_fmts=fltp:"
            f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{index}]"
        )
        video_labels.append(f"[v{index}]")
        audio_labels.append(f"[a{index}]")

    if len(scene_videos) == 1:
        video_out = video_labels[0]
        audio_out = audio_labels[0]
    else:
        previous_video = video_labels[0]
        for index in range(1, len(scene_videos)):
            offset = _xfade_offset(durations, index, transition)
            label = f"[x{index}]"
            filters.append(
                f"{previous_video}{video_labels[index]}"
                f"xfade=transition=fade:duration={transition:.3f}:"
                f"offset={max(0.0, offset):.3f}{label}"
            )
            previous_video = label
        video_out = previous_video

        previous_audio = audio_labels[0]
        for index in range(1, len(scene_audios)):
            label = f"[b{index}]"
            filters.append(
                f"{previous_audio}{audio_labels[index]}"
                f"acrossfade=d={transition:.3f}:c1=tri:c2=tri{label}"
            )
            previous_audio = label
        audio_out = previous_audio

    if cue_images:
        previous = video_out
        for index, (start, end, _image) in enumerate(cue_images):
            duration = max(0.25, float(end) - float(start))
            fade = min(0.14, duration / 3.0)
            label = f"[o{index}]"
            filters.append(
                f"[{cue_inputs + index}:v]format=rgba,"
                f"fade=t=in:st=0:d={fade:.3f}:alpha=1,"
                f"fade=t=out:st={duration - fade:.3f}:d={fade:.3f}:alpha=1,"
                f"setpts=PTS-STARTPTS+{float(start):.3f}/TB{label}"
            )
            overlay_out = f"[v{index}]"
            filters.append(
                f"{previous}{label}overlay=0:0:format=auto:"
                f"enable='between(t,{float(start):.3f},{float(end):.3f})'"
                f"{overlay_out}"
            )
            previous = overlay_out
        filters.append(f"{previous}format=yuv420p[vout]")
        video_final = "[vout]"
    elif ass_path is not None and Path(ass_path).exists():
        subtitle_arg = ffmpeg_filter_rel(ass_path)
        fonts_dir = ffmpeg_filter_rel(config.FONTS_DIR)
        filters.append(
            f"{video_out}ass=filename={subtitle_arg}:fontsdir={fonts_dir},"
            f"format=yuv420p[vout]"
        )
        video_final = "[vout]"
    else:
        filters.append(f"{video_out}null[vout]")
        video_final = "[vout]"

    filters.append(f"{audio_out}loudnorm=I=-14.5:TP=-1.5:LRA=11[aout]")

    command.extend(["-filter_complex", ";".join(filters)])
    command.extend(["-map", video_final, "-map", "[aout]"])
    command.extend(encoder_args(chosen, final=True))
    command.extend(
        [
            "-r",
            str(config.FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-max_muxing_queue_size",
            "4096",
            str(out_path),
        ]
    )

    run_ffmpeg(command, timeout=7200, cwd=config.BASE_DIR)
    info = media_info(out_path)
    logger.info(
        "Master ready: %s | %.2fs | %dx%d @ %.2ffps | %s",
        out_path.name,
        info["duration"],
        (info.get("video") or {}).get("width", 0),
        (info.get("video") or {}).get("height", 0),
        (info.get("video") or {}).get("fps", 0.0),
        (info.get("video") or {}).get("codec", "?"),
    )
    return out_path
