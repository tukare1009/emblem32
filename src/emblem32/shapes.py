"""The editor's shapes, and the reference rasterizer for them.

Each shape is a set of polygons (SVG paths using only M, L and Z). Coordinates
are normalized so that a shape spans [-1, 1] on each axis. A subpath wound the
same way as the shape's first subpath is filled; one wound the other way is a
hole. Subpaths are drawn in order.
"""

import json
import math
import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .arrays import Array

SUPERSAMPLE = 2
OUTLINE_WIDTH = 0.012  # stroke width in outline mode, as a fraction of the canvas

Point = tuple[float, float]
_TOKEN = re.compile(r"([MLZ])|(-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class Shape:
    name: str
    subpaths: tuple[tuple[tuple[Point, ...], bool], ...]  # (points, filled)


def parse_path(path: str) -> list[list[Point]]:
    """Split an M/L/Z path into subpaths, dropping any with under three points."""
    subpaths: list[list[Point]] = []
    current: list[Point] = []
    pending: float | None = None
    for command, number in _TOKEN.findall(path):
        if number:
            if pending is None:
                pending = float(number)
            else:
                current.append((pending, float(number)))
                pending = None
        elif command in "MZ":
            if len(current) >= 3:
                subpaths.append(current)
            current = []
    if len(current) >= 3:
        subpaths.append(current)
    return subpaths


def _signed_area(points: list[Point]) -> float:
    pairs = zip(points, points[1:] + points[:1], strict=True)
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairs) / 2.0


def raw_shapes(file: str) -> dict[str, Any]:
    text = (files("emblem32") / "data" / file).read_text(encoding="utf-8")
    out: dict[str, Any] = json.loads(text)
    return out


def _load(file: str) -> dict[str, Shape]:
    raw = raw_shapes(file)
    shapes = {}
    for shape_id, entry in raw.items():
        x0, y0, x1, y1 = entry["bounds"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        subpaths = parse_path(entry["path"])
        winding = _signed_area(subpaths[0]) >= 0
        shapes[shape_id] = Shape(
            entry["name"],
            tuple(
                (
                    tuple(((x - cx) / half_w, (y - cy) / half_h) for x, y in points),
                    (_signed_area(points) >= 0) == winding,
                )
                for points in subpaths
            ),
        )
    return shapes


_TOOLS, _LETTERS = _load("shapes.json"), _load("letters.json")
SHAPES = _TOOLS | _LETTERS
TOOL_IDS = sorted(_TOOLS)  # what an engine may build with
LETTER_IDS = sorted(_LETTERS)  # only for writing that was read in the picture
SHAPE_IDS = [*TOOL_IDS, *LETTER_IDS]


def render_mask(
    shape: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    theta: float,
    res: int,
    flip: bool = False,
    outline: bool = False,
) -> Array:
    """Alpha mask in [0, 1], shape (res, res).

    The shape is flipped left to right if asked, scaled by the half-extents
    (sx, sy), rotated clockwise by theta radians and centered on (cx, cy). Positions
    and sizes are fractions of the canvas.
    """
    hi = res * SUPERSAMPLE
    cos, sin = math.cos(theta), math.sin(theta)
    mirror = -1.0 if flip else 1.0
    image = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(image)
    width = max(1, round(OUTLINE_WIDTH * hi))
    for points, filled in SHAPES[shape].subpaths:
        placed = []
        for local_x, local_y in points:
            x, y = local_x * sx * mirror, local_y * sy
            placed.append(((cx + x * cos - y * sin) * hi, (cy + x * sin + y * cos) * hi))
        if outline:
            draw.line([*placed, placed[0]], fill=255, width=width, joint="curve")
        else:
            draw.polygon(placed, fill=255 if filled else 0)
    image = image.resize((res, res), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0
