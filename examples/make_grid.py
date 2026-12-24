"""Draw the README's figures: each photograph, the flat drawing made of it, and the emblem.

python examples/make_grid.py RUNS OUT NAME [NAME ...]

RUNS holds one output folder of the command line per name, and the pictures they were
made from in RUNS/src.
"""

import sys
from pathlib import Path

from PIL import Image

SIZE, GAP, COLUMNS = 280, 10, 6


def main(runs: Path, out: Path, names: list[str]) -> None:
    rows = -(-len(names) // COLUMNS)
    step = SIZE + GAP
    sheet = Image.new("RGBA", (COLUMNS * step - GAP, rows * (3 * step + GAP) - 2 * GAP))
    for i, name in enumerate(names):
        x, y = i % COLUMNS * step, i // COLUMNS * (3 * step + GAP)
        run = runs / name
        for k, path in enumerate(
            (runs / "src" / f"{name}.png", run / "sheet.png", run / "emblem.png")
        ):
            tile = Image.open(path).convert("RGB")
            sheet.paste(tile.resize((SIZE, SIZE), Image.Resampling.LANCZOS), (x, y + k * step))
    sheet.save(out, quality=88, method=6)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
