"""Say how to place each layer by hand, in what the game's editor shows.

The editor draws a 10 x 10 grid with stronger center lines and gives no number for position,
size or angle. So everything here is counted in grid cells from the center lines.
"""

import json
import math
from dataclasses import asdict, dataclass
from html import escape

import numpy as np

from ..layers import Layer
from ..shapes import SHAPES, TOOL_IDS
from .draw import path_attributes, placed
from .outline import half_sizes

CELLS = 10  # grid cells across the canvas
PER_ROW = 5  # shapes in a row of the editor's Tools tab

# A new shape keeps its own proportions until free scale is used.
_OWN = {shape: float(half[0] / half[1]) for shape, half in half_sizes().items()}
# The data file keeps the order of the Tools tab.
_ORDER = {shape: i for i, shape in enumerate(TOOL_IDS)}


def _place(shape: str) -> str:
    """Where the editor keeps a shape. Letters are easy to find by themselves."""
    if shape not in _ORDER:
        return "Type, among the letters and digits"
    row, column = divmod(_ORDER[shape], PER_ROW)
    return f"Tools, row {row + 1}, place {column + 1}"


@dataclass(frozen=True)
class Step:
    """One layer. Lengths are grid cells; `x` counts right and `y` up from the center."""

    layer: int  # as the game numbers them: 1 is the bottom
    shape: str
    shape_id: str
    place: str  # where the editor keeps the shape
    red: int
    green: int
    blue: int
    color: str  # a letter for each color, in order of first use
    x: float
    y: float
    left: float  # the lines its edges reach once it is turned
    right: float
    top: float
    bottom: float
    width: float  # before turning
    height: float
    turn: int  # degrees, clockwise if positive
    flip: bool
    whole: bool  # an upright square that covers the canvas; its exact numbers do not matter
    free: bool  # needs free scale: it is stretched out of its own proportions
    copy: int  # an earlier layer worth copying, or 0
    copy_color: bool  # and whether its color is right already


def _tidy(value: float) -> float:
    return round(value, 4) + 0.0  # never "-0"


def steps(layers: list[Layer]) -> list[Step]:
    out: list[Step] = []
    letters: dict[tuple[int, int, int], str] = {}
    for number, v in enumerate(layers, 1):
        r, g, b = (round(c) for c in v.color)
        letter = letters.setdefault((r, g, b), chr(ord("A") + len(letters)))
        points = (np.concatenate(placed(v)) - 0.5) * CELLS
        turn = round(math.degrees(v.theta)) % 360
        same = [s for s in out if s.shape_id == v.shape]
        # The best layer to copy has the same color; then the latest one.
        source = max(same, key=lambda s: (s.color == letter, s.layer), default=None)
        out.append(
            Step(
                layer=number,
                shape=SHAPES[v.shape].name,
                shape_id=v.shape,
                place=_place(v.shape),
                red=r,
                green=g,
                blue=b,
                color=letter,
                x=_tidy((v.cx - 0.5) * CELLS),
                y=_tidy((0.5 - v.cy) * CELLS),
                left=_tidy(points[:, 0].min()),
                right=_tidy(points[:, 0].max()),
                top=_tidy(-points[:, 1].min()),
                bottom=_tidy(-points[:, 1].max()),
                width=_tidy(v.sx * 2 * CELLS),
                height=_tidy(v.sy * 2 * CELLS),
                turn=turn - 360 if turn > 180 else turn,
                flip=v.flip,
                whole=v.shape == "square-full"
                and turn % 90 == 0
                and bool((points.min(0) < -CELLS / 2).all() and (points.max(0) > CELLS / 2).all()),
                free=abs(math.log(v.sx / v.sy / _OWN[v.shape])) > 0.04,
                copy=source.layer if source else 0,
                copy_color=bool(source and source.color == letter),
            )
        )
    return out


def cells(value: float) -> str:
    """A length to a tenth of a cell. Halves always round up, so two matching sides agree."""
    return f"{math.floor(abs(value) * 10 + 0.5 + 2e-3) / 10:.1f}"


def _side(value: float, more: str, less: str) -> str:
    shown = cells(value)
    return "0.0" if shown == "0.0" else f"{shown} {more if value > 0 else less}"


def _across(value: float) -> str:
    return _side(value, "right", "left")


def _along(value: float) -> str:
    return _side(value, "up", "down")


@dataclass(frozen=True)
class _Words:
    """A step in words, for the plain text and for the page."""

    where: str
    size: str
    turn: str
    center: str
    edges: str


def _words(s: Step) -> _Words:
    where = s.place
    if s.copy:
        where += f", or copy layer {s.copy}" + ("" if s.copy_color else " and recolor it")
    if s.whole:
        return _Words(where, "fill the whole square, a little past its edges", "none", "center", "")
    size = f"{cells(s.width)} wide, {cells(s.height)} high"
    if s.turn:
        size += ", before turning"
    turn = f"{abs(s.turn)}\N{DEGREE SIGN} {'clockwise' if s.turn > 0 else 'counterclockwise'}"
    return _Words(
        where,
        size + (" (free scale)" if s.free else " (fixed scale)"),
        (turn if s.turn else "none") + (", flipped" if s.flip else ""),
        f"{_across(s.x)}, {_along(s.y)}",
        f"{_across(s.left)} to {_across(s.right)}, {_along(s.top)} to {_along(s.bottom)}",
    )


def _palette(all_steps: list[Step]) -> dict[str, tuple[int, int, int]]:
    return {s.color: (s.red, s.green, s.blue) for s in all_steps}


HOW = (
    "Layer 1 is the bottom one. Lengths are grid cells counted from the strong center lines; "
    "the grid is 10 cells wide. Edges are where the shape ends after turning."
)


def text(layers: list[Layer]) -> str:
    """The guide as plain text."""
    all_steps = steps(layers)
    lines = [f"{len(all_steps)} layers.", HOW, "", "COLORS"]
    for letter, (r, g, b) in _palette(all_steps).items():
        lines.append(f"  {letter}  red {r:>3}  green {g:>3}  blue {b:>3}")
    for s in all_steps:
        words = _words(s)
        lines += [
            "",
            f"LAYER {s.layer}  {s.shape}  ({words.where})",
            f"  color   {s.color}: {s.red} {s.green} {s.blue}",
            f"  size    {words.size}",
            f"  turn    {words.turn}",
            f"  center  {words.center}",
        ]
        if words.edges:
            lines.append(f"  edges   {words.edges}")
    return "\n".join(lines) + "\n"


def to_json(layers: list[Layer]) -> str:
    return json.dumps([asdict(s) for s in steps(layers)], indent=2) + "\n"


_STYLE = """
body{margin:0 auto;max-width:560px;padding:16px;background:#000;color:#edebe4;
font:16px/22px Verdana,sans-serif}
h1{font-size:20px}h2{font-size:22px;line-height:28px;margin:0}
section{border-top:1px solid #6d6c65;padding:16px 0 28px}
svg{display:block;width:100%;margin:12px 0}p{margin:4px 0}.soft{color:#a8a69d}
dl{display:grid;grid-template-columns:72px 1fr;margin:0}dt{color:#a8a69d}
dd{margin:0;font-weight:bold;font-size:20px;line-height:30px}
i{display:inline-block;width:22px;height:22px;border:1px solid #6d6c65;vertical-align:-4px;
margin-right:8px}
label{float:right}input{width:24px;height:24px;vertical-align:-6px}
@media print{body{background:#fff;color:#000}.soft,dt{color:#333}section{break-inside:avoid}
svg{width:60%}}
"""


def _grid() -> str:
    every = "".join(f"M{i}00 0V1000M0 {i}00H1000" for i in range(1, CELLS) if i != CELLS // 2)
    middle = "M500 0V1000M0 500H1000"
    # Dark beside light, so the lines show on any color.
    return "".join(
        f'<path transform="translate({by} {by})" fill="none" stroke="{color}" '
        f'stroke-width="2" stroke-opacity="{share}" d="{d}"/>'
        for d, share in ((every, 0.3), (middle, 0.6))
        for color, by in (("#000", -1), ("#fff", 1))
    )


def _swatch(s: Step) -> str:
    return f'<i style="background:rgb({s.red},{s.green},{s.blue})"></i>'


def _card(s: Step, grid: str) -> str:
    words = _words(s)
    so_far = "".join(f'<use href="#L{n}"/>' for n in range(1, s.layer + 1))
    held = "".join(
        f'<use href="#L{s.layer}" stroke="{color}" stroke-width="{width}"/>'
        for color, width in (("#000", 6), ("#ffd21f", 2))
    )
    facts = {
        "color": f"{_swatch(s)}{s.red} {s.green} {s.blue}",
        "size": words.size,
        "turn": words.turn,
        "center": words.center,
    }
    rows = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in facts.items())
    edges = f'<p class="soft">edges: {words.edges}</p>' if words.edges else ""
    return (
        '<section><label>done <input type="checkbox"></label>'
        f"<h2>{s.layer}. {escape(s.shape)}</h2><p>{words.where}</p>"
        f'<svg viewBox="0 0 1000 1000" role="img" aria-label="the emblem after layer {s.layer}">'
        f"{so_far}{grid}{held}</svg><dl>{rows}</dl>{edges}</section>\n"
    )


def page(layers: list[Layer], name: str) -> str:
    """The guide as one web page that needs nothing else: for a phone, or for paper."""
    all_steps, grid = steps(layers), _grid()
    defs = "".join(
        f'<path id="L{n}" vector-effect="non-scaling-stroke" {path_attributes(v)}/>'
        for n, v in enumerate(layers, 1)
    )
    first = {s.color: s for s in reversed(all_steps)}
    colors = "".join(
        f"<p>{_swatch(first[letter])}{letter}: {r} {g} {b}</p>"
        for letter, (r, g, b) in _palette(all_steps).items()
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(name)}</title><style>{_STYLE}</style>"
        '<svg style="position:absolute;width:0;height:0" aria-hidden="true">'
        f"<defs>{defs}</defs></svg>"
        f"<h1>{escape(name)}</h1><p>{len(layers)} layers. {HOW}</p>{colors}\n"
        + "".join(_card(s, grid) for s in all_steps)
        + "</html>\n"
    )
