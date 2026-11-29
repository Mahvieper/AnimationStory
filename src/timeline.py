"""Dataclasses for the timed production timeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .schemas import Scene, Storyboard


@dataclass
class DialogueClip:
    turn_index: int
    speaker: str
    display_name: str
    text: str
    emotion: str
    gesture: str
    audio_path: Path
    duration: float
    start: float          # scene-local start (seconds)
    end: float            # scene-local end (seconds)
    cues: list[dict] = field(default_factory=list)
    profile: dict = field(default_factory=dict)
    is_narration: bool = False


@dataclass
class SceneTimeline:
    index: int
    scene: Scene
    scene_id: str
    duration: float
    clips: list[DialogueClip]
    bgm: str
    ambience: str = "birds"
    bgm_mood: str = "day"
    background_image: Path | None = None
    storytime: bool = False
    audio_path: Path | None = None
    video_path: Path | None = None
    ass_path: Path | None = None


@dataclass
class StoryTimeline:
    storyboard: Storyboard
    scenes: list[SceneTimeline]
    transition: float
    output_dir: Path

    @property
    def total_duration(self) -> float:
        if not self.scenes:
            return 0.0
        return sum(s.duration for s in self.scenes) - self.transition * (len(self.scenes) - 1)

    def all_clips(self) -> list[tuple[int, DialogueClip]]:
        return [
            (scene.index, clip)
            for scene in self.scenes
            for clip in scene.clips
        ]

    def scene_start(self, index: int) -> float:
        start = 0.0
        for scene in self.scenes:
            if scene.index == index:
                return start
            start += scene.duration - self.transition
        return start
