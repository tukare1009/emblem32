"""Small round details a flat plan is too coarse for: stars, craters, the glint in an eye.

A plan drops parts below a certain size, because most of them are noise. In drawn art a small
solid disc on a calm ground is there on purpose, and one circle draws it exactly.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from .color import distance, oklab, unoklab
from .outline import coverage
from .sheet import Arr, Sheet

_MOST = 8  # details to add
_CLEAR = 0.07  # least difference in color from what is around, and from what is drawn already
_SAME = 0.05  # a color this close to one in use becomes that one
_SMALL, _LARGE = 0.00005, 0.004  # sizes, as shares of the canvas
_CIRCLE = SHAPE_IDS.index("full-circle")


@dataclass(frozen=True)
class _Dot:
    x: float  # in pixels, like the rest
    y: float
    area: int
    radius: float
    color: Arr  # OKLab
    worth: float


def _spots(mask: Arr, lab: Arr, have: Arr, missing: bool) -> list[_Dot]:
    """The small solid discs in a mask that stand out and are not drawn yet."""
    out = []
    count, part, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not _SMALL < area / mask.size < _LARGE or max(w, h) > 1.4 * min(w, h):
            continue
        if not 0.68 < area / (w * h) < 0.9:
            continue
        it = (part == i).astype(np.uint8)
        near = cv2.dilate(it, np.ones((7, 7), np.uint8)) > cv2.dilate(it, np.ones((5, 5), np.uint8))
        core = cv2.erode(it, np.ones((3, 3), np.uint8)) > 0
        color = np.median(lab[core if core.any() else it > 0], 0)
        around = np.median(lab[near], 0)
        gap = float(distance(color[None], around[None])[0])
        # An edge drawn a little off leaves spots too, but those lie between two colors.
        if gap < _CLEAR or (distance(lab[near], around) < 0.08).mean() < (0.7 if missing else 0.5):
            continue
        # A spot differs from all that is around it; the tip of something larger does not.
        if (distance(lab[near], color) < _CLEAR).mean() > 0.1:
            continue
        reach = cv2.dilate(it, np.ones((2 * max(w, h) + 1,) * 2, np.uint8)) > 0
        if not missing and distance(have[reach], color).min() < _CLEAR:
            continue
        radius = (area / np.pi) ** 0.5 + (0 if missing else 0.8)
        out.append(_Dot(x + w / 2, y + h / 2, area, radius, color, gap * area**0.5))
    return out


def _find(sheet: Sheet) -> list[_Dot]:
    lab, have = oklab(sheet.source), oklab(sheet.palette)[sheet.labels]
    step = np.round(lab / 0.04).astype(np.int64) + 50
    key = np.unique(step @ np.array([10000, 100, 1]), return_inverse=True)[1].reshape(lab.shape[:2])
    # What the plan has wrong, and then every flat color of the drawing: next to an edge
    # the plan has moved, a detail does not stand alone in the first.
    dots = _spots(distance(lab, have) > _CLEAR, lab, have, True)
    for c in np.nonzero(np.bincount(key.ravel()) > _SMALL * key.size)[0]:
        for dot in _spots(key == c, lab, have, False):
            if all(abs(d.x - dot.x) + abs(d.y - dot.y) > 0.016 * len(lab) for d in dots):
                dots.append(dot)
    return sorted(dots, key=lambda d: -d.worth)


def _alike(a: _Dot, b: _Dot, size: int) -> bool:
    level = abs(a.y - b.y) < 0.008 * size
    same = float(distance(a.color[None], b.color[None])[0]) < _SAME
    return level and same and 0.6 < a.area / b.area < 1.6


def with_dots(sheet: Sheet, layers: int, new_colors: bool = True) -> Sheet:
    """The sheet with the details that matter most as layers of their own, on top.

    Two that belong together, as in a pair of eyes, come together or not at all.
    """
    size, most = len(sheet.labels), min(_MOST, layers // 4)
    left, chosen = _find(sheet), list[_Dot]()
    while left:
        group = [left[0], *(d for d in left[1:] if _alike(left[0], d, size))]
        left = [d for d in left if all(d is not g for g in group)]
        if len(chosen) + len(group) <= most:
            chosen += group
    palette, labels, marks = sheet.palette, sheet.labels.copy(), list(sheet.marks)
    for dot in chosen:
        gaps = distance(oklab(palette), dot.color)
        color = int(gaps.argmin())
        if gaps[color] > (_SAME if new_colors else 2 * _CLEAR):
            if not new_colors:
                continue
            palette, color = np.vstack([palette, unoklab(dot.color[None])]), len(palette)
        radius = max(round(dot.radius / size / 0.005) * 0.005, 0.01)
        x, y = round(dot.x / size, 2), round(dot.y / size, 2)
        pose = np.array([x, y, radius, radius, 0.0, 0.0])
        labels[coverage(_CIRCLE, pose, size) > 0] = color
        marks.append((_CIRCLE, pose, color))
    if len(marks) == len(sheet.marks):
        return sheet
    under = sheet.labels if sheet.under is None else sheet.under
    return replace(sheet, labels=labels, palette=palette, marks=tuple(marks), under=under)
