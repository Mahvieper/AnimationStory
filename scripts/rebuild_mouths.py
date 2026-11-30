"""Re-bake every rig's mouth layers from the current ``draw_mouth`` art.

Mouths are stored per rig as ``mouth_<shape>.png`` layers that the animator
composites over ``head.png`` at render time.  Nothing re-draws them
automatically, so a change to ``draw_mouth`` or to the viseme table only
reaches a character once its layers are rebuilt here.

AI rigs are skipped: their mouths are positioned from the generated face by
``comfy_characters`` and would be centred wrongly by the design-space art.

The lip colour is taken from ``rig.json`` once known, and otherwise recovered
from the rig's existing art rather than guessed from ``make_spec``, because
several rigs were created before their palettes settled.  The old art's
dominant opaque colour is ``shade(lip, 1.18)`` (the soft lower lip), so it is
inverted back to the lip tone and remembered in ``rig.json``.

Usage::

    python scripts/rebuild_mouths.py            # every procedural rig
    python scripts/rebuild_mouths.py --only woman_sita dadaji_kaka
    python scripts/rebuild_mouths.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.asset_generator import (  # noqa: E402
    HEAD_SIZE,
    MOUTH_SHAPES,
    draw_mouth,
    shade,
)
from src.character_factory import make_spec  # noqa: E402

CHARACTERS = ROOT / "assets" / "characters"
BACKUPS = ROOT / "output" / "mouth_backups"
LIP_LIGHT = 1.18


def _channel(value: int, factor: float) -> int:
    return int(value * factor)


def _invert_light(mode: int, factor: float = LIP_LIGHT) -> int | None:
    """Recover the lip channel whose ``shade(..., factor)`` equals ``mode``."""
    guess = int(mode / factor)
    for candidate in {guess - 1, guess, guess + 1, guess + 2}:
        if 0 <= candidate <= 255 and _channel(candidate, factor) == mode:
            return candidate
    return None


def _dominant_opaque(path: Path) -> tuple[int, int, int] | None:
    from PIL import Image

    image = Image.open(path).convert("RGBA")
    counts: Counter[tuple[int, int, int]] = Counter()
    for pixel in image.getdata():
        red, green, blue, alpha = pixel
        if alpha > 250:
            counts[(red, green, blue)] += 1
    if not counts:
        return None
    colour, count = counts.most_common(1)[0]
    if count < 60:
        # Too little solid area to trust (the rebuilt art is mostly
        # semi-transparent), so do not guess a lip tone from it.
        return None
    return colour


def recover_lip(folder: Path, rig: dict) -> str | None:
    stored = rig.get("lip")
    if isinstance(stored, str) and stored.startswith("#") and len(stored) == 7:
        return stored
    for name in ("mouth_A.png", "mouth_X.png", "mouth_B.png"):
        path = folder / name
        if not path.exists():
            continue
        mode = _dominant_opaque(path)
        if mode is None:
            continue
        channels = [_invert_light(value) for value in mode]
        if any(value is None for value in channels):
            # The dominant tone is already the lip itself, not its highlight.
            return "#{:02X}{:02X}{:02X}".format(*mode)
        return "#{:02X}{:02X}{:02X}".format(*channels)  # type: ignore[arg-type]
    return None


def rebuild(folder: Path, *, dry_run: bool, backup: bool, stamp: str) -> str:
    from PIL import Image

    rig_path = folder / "rig.json"
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    if rig.get("ai_generated"):
        return "skip (ai rig)"

    lip = recover_lip(folder, rig)
    if lip is None:
        return "skip (no mouth art to sample)"
    spec = make_spec(
        rig.get("display_name") or folder.name,
        rig.get("description", ""),
        name=folder.name,
        gender_hint=rig.get("gender"),
        age_hint=rig.get("age"),
    )
    spec = replace(spec, lip=lip)

    head_size = tuple(rig.get("head_size") or (HEAD_SIZE, HEAD_SIZE))
    if dry_run:
        return f"would bake lip={lip} head={head_size[0]}"

    if folder.name not in _BACKED_UP and backup:
        target = BACKUPS / stamp / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for name in MOUTH_SHAPES:
            source = folder / f"mouth_{name}.png"
            if source.exists():
                shutil.copy2(source, target / source.name)

    for shape in MOUTH_SHAPES:
        layer = draw_mouth(spec, shape)
        if layer.size != head_size:
            layer = layer.resize(head_size, Image.Resampling.LANCZOS)
        layer.save(folder / f"mouth_{shape}.png")
    if rig.get("lip") != lip:
        rig["lip"] = lip
        rig_path.write_text(
            json.dumps(rig, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return f"baked lip={lip} head={head_size[0]}"


_BACKED_UP: set[str] = set()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="rig folder names")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-backup", action="store_true", help="do not copy the old layers"
    )
    args = parser.parse_args()

    wanted = {name.lower() for name in (args.only or [])}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folders = sorted(p for p in CHARACTERS.iterdir() if (p / "rig.json").exists())
    if wanted:
        folders = [p for p in folders if p.name.lower() in wanted]

    changed = 0
    for folder in folders:
        if args.no_backup:
            _BACKED_UP.add(folder.name)
        try:
            result = rebuild(
                folder,
                dry_run=args.dry_run,
                backup=not args.no_backup,
                stamp=stamp,
            )
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print(f"{folder.name:24} FAILED: {exc}")
            continue
        if result.startswith(("baked", "would bake")):
            changed += 1
        print(f"{folder.name:24} {result}")

    print(f"\n{changed} rig(s) {'checked' if args.dry_run else 'rebuilt'}")
    if not args.dry_run and changed and not args.no_backup:
        print(f"old layers copied to {BACKUPS / stamp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
