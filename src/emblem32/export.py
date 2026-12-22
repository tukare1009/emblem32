"""Write a finished build as something a person can copy into the game's editor."""

import json
import math
import re
from pathlib import Path
from typing import TypedDict

from PIL import Image, ImageDraw

from .arrays import to_array, to_image
from .layers import MAX_LAYERS, Layer, composite, layer_alpha, render_layers
from .shapes import SHAPES

PANEL = 256
PAD = 8
CAPTION = 44


class Row(TypedDict):
    """One template line. Positions and sizes are percentages of the canvas."""

    layer: int
    shape: str
    shape_id: str
    center_x_pct: float
    center_y_pct: float
    width_pct: float
    height_pct: float
    rotation_deg: float
    flipped: bool
    outline_only: bool
    opacity_pct: int
    color_hex: str


def _rgb(layer: Layer) -> tuple[int, int, int]:
    r, g, b = (round(c) for c in layer.color)
    return r, g, b


def to_rows(layers: list[Layer]) -> list[Row]:
    return [
        {
            "layer": index,
            "shape": SHAPES[layer.shape].name,
            "shape_id": layer.shape,
            "center_x_pct": round(layer.cx * 100, 1),
            "center_y_pct": round(layer.cy * 100, 1),
            "width_pct": round(layer.sx * 200, 1),
            "height_pct": round(layer.sy * 200, 1),
            "rotation_deg": round(math.degrees(layer.theta), 1) % 360,
            "flipped": layer.flip,
            "outline_only": layer.outline,
            "opacity_pct": round(layer.opacity * 100),
            "color_hex": "#{:02x}{:02x}{:02x}".format(*_rgb(layer)),
        }
        for index, layer in enumerate(layers, 1)
    ]


def from_rows(rows: list[Row]) -> list[Layer]:
    """Rebuild layers from a template, for rendering or checking one."""
    layers = []
    for row in rows:
        value = row["color_hex"].lstrip("#")
        r, g, b = (float(int(value[i : i + 2], 16)) for i in (0, 2, 4))
        layers.append(
            Layer(
                shape=row["shape_id"],
                cx=row["center_x_pct"] / 100,
                cy=row["center_y_pct"] / 100,
                sx=row["width_pct"] / 200,
                sy=row["height_pct"] / 200,
                theta=math.radians(row["rotation_deg"]),
                flip=row["flipped"],
                outline=row["outline_only"],
                opacity=row["opacity_pct"] / 100,
                color=(r, g, b),
            )
        )
    return layers


def _flags(row: Row) -> str:
    flags = []
    if row["flipped"]:
        flags.append("FLIP")
    if row["outline_only"]:
        flags.append("OUTLINE")
    if row["opacity_pct"] < 100:
        flags.append(f"opacity {row['opacity_pct']}%")
    return f"  [{', '.join(flags)}]" if flags else ""


def template_text(rows: list[Row]) -> str:
    lines = [
        "EMBLEM TEMPLATE",
        f"{len(rows)} layers (the game allows {MAX_LAYERS}). Place them in order;",
        "layer 1 is the bottom of the stack.",
        "",
        "Positions are the shape's center, as % of the canvas from the top left.",
        "Sizes are the shape's full width and height before rotation, as % of the",
        "canvas. Rotation is clockwise, in degrees. Flip is left to right, before",
        "rotation.",
        "",
    ]
    lines += [
        f"Layer {row['layer']:>2}: {row['shape']:<18}"
        f" pos ({row['center_x_pct']:5.1f}%, {row['center_y_pct']:5.1f}%)"
        f"  size {row['width_pct']:5.1f}% x {row['height_pct']:5.1f}%"
        f"  rot {row['rotation_deg']:5.1f}  color {row['color_hex']}{_flags(row)}"
        for row in rows
    ]
    return "\n".join(lines) + "\n"


def _checkerboard(size: int, cell: int = 16) -> Image.Image:
    image = Image.new("RGB", (size, size), (46, 46, 46))
    draw = ImageDraw.Draw(image)
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if (x // cell + y // cell) % 2:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(60, 60, 60))
    return image


def step_cards(layers: list[Layer], rows: list[Row]) -> list[Image.Image]:
    """One card per layer: the shape alone, then the canvas once it is placed."""
    width = PANEL * 2 + PAD * 3
    board = to_array(_checkerboard(PANEL))
    canvas = render_layers([], PANEL)
    cards = []
    for layer, row in zip(layers, rows, strict=True):
        alpha = layer_alpha(layer, PANEL)
        canvas = composite(canvas, alpha, layer.color)
        card = Image.new("RGB", (width, PANEL + CAPTION + PAD * 2), (30, 30, 34))
        draw = ImageDraw.Draw(card)
        for left, panel in ((PAD, composite(board, alpha, layer.color)), (PANEL + PAD * 2, canvas)):
            card.paste(to_image(panel), (left, PAD))
            draw.rectangle([left, PAD, left + PANEL - 1, PAD + PANEL - 1], outline=(90, 90, 96))
        caption = (
            f"Layer {row['layer']}/{len(rows)}: {row['shape']}{_flags(row)}\n"
            f"center ({row['center_x_pct']}%, {row['center_y_pct']}%)   "
            f"size {row['width_pct']}% x {row['height_pct']}%   "
            f"rot {row['rotation_deg']} deg   color {row['color_hex']}"
        )
        draw.multiline_text((PAD, PANEL + PAD + 6), caption, fill=(225, 225, 228))
        draw.rectangle(
            [width - 60, PANEL + PAD + 6, width - PAD, PANEL + PAD + 34],
            fill=_rgb(layer),
            outline=(200, 200, 200),
        )
        cards.append(card)
    return cards


def side_by_side(panels: list[Image.Image], gap: int = 8) -> Image.Image:
    size = panels[0].width
    sheet = Image.new("RGB", ((size + gap) * len(panels) - gap, size), (24, 24, 24))
    for i, panel in enumerate(panels):
        sheet.paste(panel, (i * (size + gap), 0))
    return sheet


def write_build(layers: list[Layer], panels: list[Image.Image], outdir: Path) -> None:
    """Write the emblem, the template and the step-by-step guide.

    `panels` are shown before the emblem in comparison.png.
    """
    if not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"an emblem has 1 to {MAX_LAYERS} layers, got {len(layers)}")
    outdir.mkdir(parents=True, exist_ok=True)
    emblem = to_image(render_layers(layers, 512))
    emblem.save(outdir / "emblem.png")
    side_by_side([*panels, emblem]).save(outdir / "comparison.png")

    rows = to_rows(layers)
    (outdir / "template.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (outdir / "template.txt").write_text(template_text(rows), encoding="utf-8")

    cards = step_cards(layers, rows)
    steps = outdir / "steps"
    steps.mkdir(exist_ok=True)
    for old in list(steps.iterdir()):  # a shorter build must not leave stale steps
        if re.fullmatch(r"step_\d\d\.png", old.name):
            old.unlink()
    guide = Image.new("RGB", (cards[0].width, cards[0].height * len(cards)))
    for i, card in enumerate(cards):
        card.save(steps / f"step_{i + 1:02d}.png")
        guide.paste(card, (0, i * card.height))
    guide.save(outdir / "guide.png")
