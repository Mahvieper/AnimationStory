"""Build a contact sheet so the generated art can be inspected quickly."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CHARS = ROOT / "assets" / "characters"
BG = ROOT / "assets" / "backgrounds"
OUT = ROOT / "output" / "asset_preview.png"


def font(size: int):
    for path in (
        ROOT / "assets" / "fonts" / "Poppins-Bold.ttf",
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def compose_character(name: str, mouth: str = "X", eyes: str = "open", pose: str = "idle") -> Image.Image:
    folder = CHARS / name
    rig = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
    canvas = Image.new("RGBA", tuple(rig["canvas"]), (0, 0, 0, 0))
    canvas.alpha_composite(Image.open(folder / rig["body"]).convert("RGBA"))
    canvas.alpha_composite(Image.open(folder / rig["arms"]["left"]["idle"]).convert("RGBA"))
    canvas.alpha_composite(Image.open(folder / rig["arms"]["right"][pose]).convert("RGBA"))
    head = Image.new("RGBA", tuple(rig["head_size"]), (0, 0, 0, 0))
    head.alpha_composite(Image.open(folder / rig["head"]).convert("RGBA"))
    head.alpha_composite(Image.open(folder / rig["eyes"][eyes]).convert("RGBA"))
    head.alpha_composite(Image.open(folder / rig["mouths"][mouth]).convert("RGBA"))
    canvas.alpha_composite(head, tuple(rig["head_anchor"]))
    return canvas


def main() -> None:
    W, H = 1800, 1900
    sheet = Image.new("RGBA", (W, H), (246, 240, 228, 255))
    draw = ImageDraw.Draw(sheet)
    title_font = font(34)
    label_font = font(22)
    small_font = font(16)

    draw.text((40, 24), "Cartoon Story Pipeline — Starter Asset Pack", font=title_font, fill=(40, 32, 24, 255))

    # Backgrounds
    y = 84
    for i, name in enumerate(("village_banyan_tree", "village_huts_day")):
        img = Image.open(BG / f"{name}.png").convert("RGB").resize((860, 484), Image.Resampling.LANCZOS)
        x = 40 + i * 890
        sheet.paste(img, (x, y))
        draw.text((x + 8, y + 8), name, font=small_font, fill=(255, 255, 255, 255))

    # Characters
    y = 620
    names = ("elder_man", "villager_ramu", "villager_shyam")
    for i, name in enumerate(names):
        char = compose_character(name, mouth="X", eyes="open", pose="idle")
        char = char.resize((int(900 * 0.56), int(1350 * 0.56)), Image.Resampling.LANCZOS)
        x = 100 + i * 560
        sheet.alpha_composite(char, (x, y))
        rig = json.loads((CHARS / name / "rig.json").read_text(encoding="utf-8"))
        draw.text((x + 240, y + 790), rig["display_name"], font=label_font, fill=(40, 32, 24, 255), anchor="mm")

    # Head/mouth grid for the elder
    y = 1440
    draw.text((40, y - 34), "Rhubarb mouth shapes (elder_man) — A B C D E F G H X", font=label_font, fill=(40, 32, 24, 255))
    for i, shape in enumerate("ABCDEFGHX"):
        folder = CHARS / "elder_man"
        head = Image.new("RGBA", (480, 480), (0, 0, 0, 0))
        head.alpha_composite(Image.open(folder / "head.png").convert("RGBA"))
        head.alpha_composite(Image.open(folder / f"eyes_open.png").convert("RGBA"))
        head.alpha_composite(Image.open(folder / f"mouth_{shape}.png").convert("RGBA"))
        head = head.resize((180, 180), Image.Resampling.LANCZOS)
        x = 40 + i * 192
        sheet.alpha_composite(head, (x, y))
        draw.text((x + 90, y + 188), shape, font=label_font, fill=(40, 32, 24, 255), anchor="mm")

    # Arm pose row
    y = 1690
    draw.text((40, y - 34), "Gesture arms (ramu) — idle / wave / point / explain", font=label_font, fill=(40, 32, 24, 255))
    for i, pose in enumerate(("idle", "wave", "point", "explain")):
        char = compose_character("villager_ramu", mouth="C", eyes="open", pose=pose)
        char = char.resize((int(900 * 0.24), int(1350 * 0.24)), Image.Resampling.LANCZOS)
        x = 90 + i * 250
        sheet.alpha_composite(char, (x, y - 10))
        draw.text((x + 108, y + 330), pose, font=small_font, fill=(40, 32, 24, 255), anchor="mm")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(OUT, "PNG")
    print(OUT)


if __name__ == "__main__":
    main()
