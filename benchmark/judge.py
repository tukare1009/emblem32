"""Blind comparison of two runs.

python benchmark/judge.py pairs OUT KEY.json OLD NEW [--only cat fox]
python benchmark/judge.py score KEY.json VERDICTS.json

`pairs` writes numbered sheets with the picture and two emblems, A and B. Every pair comes
twice, in both orders, among controls: identical pairs, and good emblems with slivers added.
Keep KEY.json away from whoever judges. VERDICTS.json holds, for every sheet and for both
questions, "A", "B" or "tie":

    {"pair_01": {"drawn": "A", "use": "tie"}, ...}

drawn: which looks more like a person drew it on purpose? use: which would you put in the game?
A picture counts for a run only if both orders agree. Anything else is a tie.
"""

import argparse
import json
import random
from math import comb
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGES = Path(__file__).parent / "images"
LARGE, SMALL = 512, 64  # the size to look at, and about the size the game shows
IDENTICAL, SPOILED = 3, 4  # how many controls of each kind


def shrunk(image: Image.Image, size: int) -> Image.Image:
    return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def with_slivers(emblem: Image.Image, rng: random.Random) -> Image.Image:
    """The kind of flaw that a blind judge has to notice."""
    out = emblem.copy()
    draw = ImageDraw.Draw(out)
    for _ in range(5):
        x, y = rng.randrange(60, 450), rng.randrange(60, 450)
        dx, dy = rng.randrange(-70, 70), rng.randrange(-70, 70)
        seen = out.getpixel((rng.randrange(LARGE), rng.randrange(LARGE)))
        assert isinstance(seen, tuple)
        color = tuple(255 - v if abs(v - 128) > 40 else 255 for v in seen)
        draw.polygon([(x, y), (x + dx, y + dy), (x + dx + 7, y + dy + 5)], fill=color)
    return out


def sheet(source: Image.Image, a: Image.Image, b: Image.Image) -> Image.Image:
    out = Image.new("RGB", (1400, 640), "#808080")
    draw, font = ImageDraw.Draw(out), ImageFont.load_default(20)
    out.paste(shrunk(source, 256), (24, 44))
    draw.text((24, 14), "source", "black", font)
    for i, emblem in enumerate((a, b)):
        name, left = "AB"[i], 312 + 544 * i
        out.paste(emblem, (left, 44))
        out.paste(shrunk(emblem, SMALL), (left + 224, 566))
        out.paste(shrunk(emblem, SMALL), (24 + 100 * i, 340))
        draw.text((left, 14), name, "black", font)
        draw.text((24 + 100 * i, 310), name, "black", font)
    return out


def pairs(out: Path, key: Path, old: Path, new: Path, only: list[str] | None) -> None:
    rng = random.Random(7)
    names = only or sorted(f.stem for f in IMAGES.glob("*.webp") if (new / f.stem).is_dir())

    def read(run: Path, name: str) -> Image.Image:
        return shrunk(Image.open(run / name / "emblem.png"), LARGE)

    jobs = []  # what lies at A and B: the kind, then the emblem
    for name in names:
        two = [("old", read(old, name)), ("new", read(new, name))]
        jobs += [(name, two), (name, two[::-1])]
    for name in rng.sample(names, min(IDENTICAL, len(names))):
        jobs.append((name, [("same", read(new, name))] * 2))
    for name in rng.sample(names, min(SPOILED, len(names))):
        clean = read(new, name)
        two = [("clean", clean), ("slivers", with_slivers(clean, rng))]
        rng.shuffle(two)
        jobs.append((name, two))
    rng.shuffle(jobs)

    out.mkdir(parents=True)
    answers = {}
    for i, (name, ((left, a), (right, b))) in enumerate(jobs, 1):
        sheet(Image.open(IMAGES / f"{name}.webp"), a, b).save(out / f"pair_{i:02d}.png")
        answers[f"pair_{i:02d}"] = {"picture": name, "A": left, "B": right}
    key.write_text(json.dumps(answers, indent=1))
    print(f"{len(jobs)} sheets in {out}")


def sign_test(wins: int, losses: int) -> float:
    """Two-sided: how often a fair coin would be at least this uneven."""
    n = wins + losses
    tail = sum(comb(n, i) for i in range(max(wins, losses), n + 1))
    return min(1.0, 2 * tail / 2**n) if n else 1.0


def score(key: Path, verdicts: Path) -> None:
    answers, given = json.loads(key.read_text()), json.loads(verdicts.read_text())
    if missing := sorted(set(answers) - set(given)):
        raise SystemExit(f"no verdict for {', '.join(missing)}")
    for question in ("drawn", "use"):
        votes: dict[str, list[str]] = {}
        controls = {"same": [0, 0], "slivers": [0, 0]}  # right, all
        for name, sides in answers.items():
            said = given[name][question]
            if "new" in (sides["A"], sides["B"]):
                votes.setdefault(sides["picture"], []).append(sides.get(said, "tie"))
            else:
                same = sides["A"] == "same"
                right = said == "tie" if same else sides.get(said) == "clean"
                tally = controls["same" if same else "slivers"]
                tally[0] += right
                tally[1] += 1
        final = {n: v[0] if len(set(v)) == 1 else "tie" for n, v in votes.items()}
        new, old = (sum(x == run for x in final.values()) for run in ("new", "old"))
        print(f"{question}: new {new}, old {old}, tie {len(final) - new - old}", end="; ")
        print(f"sign test p = {sign_test(new, old):.2g}")
        print("  not for the new one:", [n for n, x in final.items() if x != "new"] or "none")
        print("  controls right:", {k: f"{a} of {b}" for k, (a, b) in controls.items()})


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    todo = p.add_subparsers(dest="todo", required=True)
    one = todo.add_parser("pairs")
    for name in ("out", "key", "old", "new"):
        one.add_argument(name, type=Path)
    one.add_argument("--only", nargs="+", metavar="PICTURE")
    two = todo.add_parser("score")
    two.add_argument("key", type=Path)
    two.add_argument("verdicts", type=Path)
    args = p.parse_args()
    if args.todo == "pairs":
        if args.out.exists():
            p.error(f"{args.out} is already there")
        if not args.key.parent.is_dir():
            p.error(f"there is no folder {args.key.parent}")
        pairs(args.out, args.key, args.old, args.new, args.only)
    else:
        score(args.key, args.verdicts)


if __name__ == "__main__":
    main()
