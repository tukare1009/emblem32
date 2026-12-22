"""Draw finished layers with smooth outlines, as pixels or as SVG."""

import math
from functools import cache

import cv2
import numpy as np

from ..layers import Layer
from ..shapes import SHAPES
from .outline import half_sizes, simplify
from .sheet import Arr

_HALF = half_sizes()


@cache
def outlines(shape: str) -> tuple[Arr, ...]:
    """A shape's outlines in [-1, 1], finer than the ones the search walks."""
    paths = SHAPES[shape].subpaths
    return tuple(simplify(np.array(points, float), _HALF[shape], 0.06) for points, _ in paths)


@cache
def svg_path(shape: str) -> str:
    """The shape as an SVG path in [-1000, 1000], to be filled by the even-odd rule."""
    parts = []
    for points in outlines(shape):
        xy = " ".join(f"{round(x * 1000)},{round(y * 1000)}" for x, y in points)
        parts.append(f"M{xy}Z")
    return "".join(parts)


def placed(layer: Layer) -> list[Arr]:
    """The layer's outlines on the canvas, in canvas widths."""
    c, s = math.cos(layer.theta), math.sin(layer.theta)
    turn = np.array([[c, s], [-s, c]])
    size = np.array([-layer.sx if layer.flip else layer.sx, layer.sy])
    return [points * size @ turn + (layer.cx, layer.cy) for points in outlines(layer.shape)]


def render(layers: list[Layer], size: int = 512, fine: int = 4) -> Arr:
    """The emblem as (size, size, 3) uint8."""
    big = size * fine
    canvas = np.zeros((big, big, 3), np.uint8)
    for layer in layers:
        shift = 4
        polygons = [np.round((p * big - 0.5) * 2**shift).astype(np.int32) for p in placed(layer)]
        color = tuple(float(round(v)) for v in layer.color)
        cv2.fillPoly(canvas, polygons, color, lineType=cv2.LINE_8, shift=shift)
    out: Arr = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return out


def path_attributes(layer: Layer) -> str:
    """The layer as the attributes of an SVG path on a canvas 1000 wide."""
    v = layer
    w = -v.sx if v.flip else v.sx
    r, g, b = (round(c) for c in v.color)
    move = f"translate({v.cx * 1000:g} {v.cy * 1000:g}) rotate({math.degrees(v.theta):g})"
    return (
        f'transform="{move} scale({w:g} {v.sy:g})" fill="rgb({r},{g},{b})" '
        f'fill-rule="evenodd" d="{svg_path(v.shape)}"'
    )


def svg(layers: list[Layer]) -> str:
    """The emblem as a standalone SVG picture."""
    body = "".join(f"<path {path_attributes(v)}/>" for v in layers)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">{body}</svg>\n'
