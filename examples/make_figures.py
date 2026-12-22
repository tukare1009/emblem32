"""Draw the older engines' figure in docs/method.md from finished builds of the example images.

python examples/make_figures.py RUNS [outdir]

RUNS must hold one output folder per engine and example: RUNS/cpu/fox, RUNS/torch/fox
and so on. RUNS/torch may be missing.
"""

import sys
from pathlib import Path

from PIL import Image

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


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path(__file__).parent.parent / "docs" / "images",
    )
