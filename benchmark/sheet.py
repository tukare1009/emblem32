"""Lay runs under their pictures on one sheet, to look at.

python benchmark/sheet.py OUT.png RUN [RUN ...] [--only cat fox] [--across 7] [--size 240]
"""

import argparse
from pathlib import Path

from PIL import Image

IMAGES = Path(__file__).parent / "images"
GAP = 10


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--only", nargs="+", metavar="PICTURE")
    p.add_argument("--across", type=int, default=7)
    p.add_argument("--size", type=int, default=240)
    args = p.parse_args()
    names = args.only or [
        f.stem for f in sorted(IMAGES.glob("*.webp")) if (args.runs[0] / f.stem).is_dir()
    ]
    size, step = args.size, args.size + GAP
    tall = (len(args.runs) + 1) * step + 2 * GAP  # one block: the picture, then each run
    down = -(-len(names) // args.across)
    sheet = Image.new("RGBA", (args.across * step - GAP, down * tall - 3 * GAP))
    for i, name in enumerate(names):
        files = [IMAGES / f"{name}.webp", *(run / name / "emblem.png" for run in args.runs)]
        for j, file in enumerate(files):
            tile = Image.open(file).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            sheet.paste(tile, (i % args.across * step, i // args.across * tall + j * step))
    sheet.save(args.out, optimize=True)


if __name__ == "__main__":
    main()
