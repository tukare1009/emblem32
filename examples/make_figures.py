"""Draw the README's figures from finished builds of the example images.

python examples/make_figures.py RUNS [outdir]

RUNS must hold one output folder per engine and example: RUNS/cpu/fox, RUNS/torch/fox
and so on. RUNS/torch may be missing.
"""

import json
import sys
from pathlib import Path

from PIL import Image

from emblem32.arrays import to_image
from emblem32.export import from_rows
from emblem32.layers import render_layers

NAMES = ("fox", "lighthouse", "balloon", "pear")
SOURCES = Path(__file__).parent / "images"
GAP = 12


def grid(rows: list[list[Image.Image]], size: int) -> Image.Image:
    """Square tiles with transparent gaps, so the figure suits light and dark pages."""
    width = len(rows[0]) * (size + GAP) - GAP
    sheet = Image.new("RGBA", (width, len(rows) * (size + GAP) - GAP))
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            small = tile.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            sheet.paste(small, (x * (size + GAP), y * (size + GAP)))
    return sheet


def main(runs: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    before: list[Image.Image] = [Image.open(SOURCES / f"{name}.png") for name in NAMES]
    figure = [before]
    for engine in ("cpu", "torch"):
        if (runs / engine).is_dir():
            figure.append([Image.open(runs / engine / name / "emblem.png") for name in NAMES])
    grid(figure, 300).save(outdir / "before-after.png", optimize=True)

    fox = runs / "cpu" / "fox"
    rows = json.loads((fox / "template.json").read_text(encoding="utf-8"))
    layers = from_rows(rows)
    counts = [2, 5, 9, 14, 20, len(layers)]
    stages = [to_image(render_layers(layers[:count], 400)) for count in counts]
    grid([stages], 196).save(outdir / "build-order.png", optimize=True)
    card = Image.open(fox / "steps" / f"step_{len(layers):02d}.png")
    card.save(outdir / "step-card.png", optimize=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path(__file__).parent.parent / "docs" / "images",
    )
