"""Stage layout: keep every character visible on the painted background."""
from __future__ import annotations

from .schemas import Scene

# Character art is 900x1350 with a 720 px visible body at scale 1.0.  In a
# 1920 px frame that works out to roughly 0.315 of the width per unit scale.
CHAR_WIDTH = 0.315
# Hard floor so a crowded scene still fits: six figures at 0.55 overlap their
# feet, which reads as one blob.  Shrinking further keeps every face visible.
MIN_SCALE = 0.40
GROUND_TOP = 0.945
GROUND_BOTTOM = 0.965


def ground_y(y_pos: float) -> float:
    """Keep feet on the lower band where painted ground usually sits."""
    return round(max(GROUND_TOP, min(GROUND_BOTTOM, float(y_pos))), 4)


def spread_stage(
    scene: Scene,
    *,
    left: float = 0.055,
    right: float = 0.945,
    gap: float = 0.028,
) -> None:
    """Ground the cast and spread overlapping characters across the frame.

    LLM staging is a suggestion: it often parks three characters inside a
    quarter of the frame, which hides faces.  Characters keep their relative
    left-to-right order, but are re-spaced with their drawn width in mind.
    """
    placements = list(scene.characters_on_stage)
    if not placements:
        return
    for placement in placements:
        placement.y_pos = round(ground_y(placement.y_pos), 4)

    # The painted plate has one ground plane.  A planner that parks one
    # character at 0.88 and another at 0.96 makes the first look airborne, so
    # give the whole group a single shared floor line.
    if len(placements) > 1:
        floors = sorted(p.y_pos for p in placements)
        floor = floors[len(floors) // 2]
        for placement in placements:
            placement.y_pos = floor

    if len(placements) == 1:
        placements[0].x_pos = max(0.25, min(0.75, placements[0].x_pos))
        return

    available = right - left
    widths = [
        min(0.44, CHAR_WIDTH * max(0.2, placement.scale))
        for placement in placements
    ]
    needed = sum(widths) + gap * (len(placements) - 1)
    if needed > available:
        factor = available / needed
        for placement in placements:
            placement.scale = max(
                MIN_SCALE, round(placement.scale * factor, 4)
            )
        widths = [
            min(0.44, CHAR_WIDTH * max(0.2, placement.scale))
            for placement in placements
        ]
        needed = sum(widths) + gap * (len(placements) - 1)
    if needed > available and len(placements) > 1:
        gap = max(0.0, (available - sum(widths)) / (len(placements) - 1))
        needed = sum(widths) + gap * (len(placements) - 1)

    order = sorted(
        range(len(placements)),
        key=lambda index: placements[index].x_pos,
    )
    cursor = left + max(0.0, (available - needed) / 2.0)
    for index in order:
        placement = placements[index]
        center = cursor + widths[index] / 2.0
        placement.x_pos = round(max(left, min(right, center)), 4)
        cursor += widths[index] + gap

    orient_cast(scene)


def orient_cast(scene: Scene) -> None:
    """Turn the cast inward so neighbours look at each other, not off-screen.

    The rigs are drawn in three-quarter view looking to the right, so the
    character on the right half of the stage has to be mirrored to look left.
    Everyone turns toward the first person to speak, who in turn looks at the
    rest of the group; a single character keeps the planner's direction.
    """
    placements = list(scene.characters_on_stage)
    if len(placements) < 2:
        return
    xs = {placement.name: placement.x_pos for placement in placements}
    speaker = ""
    for turn in scene.dialogue_turns:
        if turn.speaker in xs:
            speaker = turn.speaker
            break
    if speaker:
        others = [x for name, x in xs.items() if name != speaker]
        focus = sum(others) / len(others)
        anchor = xs[speaker]
    else:
        anchor = sum(xs.values()) / len(xs)
        focus = anchor
    for placement in placements:
        target = focus if placement.name == speaker else anchor
        if abs(target - placement.x_pos) < 0.02:
            continue
        placement.facing = "right" if target > placement.x_pos else "left"
