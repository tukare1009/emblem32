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
_LOOK = 200  # details to choose from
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
        # Only the neighborhood is needed, and there can be thousands of them.
        pad = max(w, h, 4) + 2
        at = slice(max(y - pad, 0), y + h + pad), slice(max(x - pad, 0), x + w + pad)
        it, local = (part[at] == i).astype(np.uint8), lab[at]
        near = cv2.dilate(it, np.ones((7, 7), np.uint8)) > cv2.dilate(it, np.ones((5, 5), np.uint8))
        core = cv2.erode(it, np.ones((3, 3), np.uint8)) > 0
        color = np.median(local[core if core.any() else it > 0], 0)
        around = np.median(local[near], 0)
        gap = float(distance(color[None], around[None])[0])
        # An edge drawn a little off leaves spots too, but those lie between two colors.
        if gap < _CLEAR or (distance(local[near], around) < 0.08).mean() < (
            0.7 if missing else 0.5
        ):
            continue
        # A spot differs from all that is around it; the tip of something larger does not.
        if (distance(local[near], color) < _CLEAR).mean() > 0.1:
            continue
        reach = cv2.dilate(it, np.ones((2 * max(w, h) + 1,) * 2, np.uint8)) > 0
        if not missing and distance(have[at][reach], color).min() < _CLEAR:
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
    return sorted(dots, key=lambda d: -d.worth)[:_LOOK]


def _alike(a: _Dot, b: _Dot, size: int) -> bool:
    if abs(a.y - b.y) >= 0.008 * size or not 0.6 < a.area / b.area < 1.6:
        return False
    return float(distance(a.color[None], b.color[None])[0]) < _SAME


def _pose(dot: _Dot, size: int) -> Arr:
    """A circle on the grid a player can see."""
    radius = max(round(dot.radius / size / 0.005) * 0.005, 0.01)
    x, y = round(dot.x / size, 2), round(dot.y / size, 2)
    return np.array([x, y, radius, radius, 0.0, 0.0])


def _placed(group: list[_Dot], size: int, axis: float | None, match: bool) -> list[Arr]:
    """Where the dots of a group go. Two that mirror each other do so exactly.

    With `match` all of them do: one half is kept, and drawn again on the other side.
    """
    poses = [_pose(d, size) for d in group]
    if axis is None:
        return poses

    def other(pose: Arr) -> Arr:
        return np.array([2 * axis - pose[0], *pose[1:]])

    if match:
        middle = [p for p in poses if abs(p[0] - axis) < 0.011]
        left = [p for p in poses if p[0] <= axis - 0.011]
        right = [p for p in poses if p[0] >= axis + 0.011]
        half = left if len(left) >= len(right) else right
        centered = [np.array([axis, *p[1:]]) for p in middle]
        return [*centered, *(q for p in half for q in (p, other(p)))]
    if len(poses) == 2 and abs(poses[0][0] + poses[1][0] - 2 * axis) < 0.021:
        return [poses[0], other(poses[0])]
    return poses


def with_dots(sheet: Sheet, layers: int, *, colors: int = 0, match: bool = False) -> Sheet:
    """The sheet with the details that matter most as layers of their own, on top.

    Like ones at one height, as in a pair of eyes, come together or not at all. `colors` is
    the most there may be, or 0. With `match` the halves of a mirrored subject stay the same.
    """
    size, most = len(sheet.labels), min(_MOST, layers // 4, layers // 2 - len(sheet.marks))
    palette, marks = sheet.palette, list[tuple[int, Arr, int]]()
    left = _find(sheet)
    while left:
        group = [left[0], *(d for d in left[1:] if _alike(left[0], d, size))]
        left = [d for d in left if all(d is not g for g in group)]
        gaps = distance(oklab(palette), group[0].color)
        color, grown = int(gaps.argmin()), palette
        if gaps[color] > _SAME and (not colors or len(palette) < colors):
            grown, color = np.vstack([palette, unoklab(group[0].color[None])]), len(palette)
        elif gaps[color] > 2 * _CLEAR:
            continue
        poses = _placed(group, size, sheet.axis, match)
        covers = [coverage(_CIRCLE, p, size) > 0 for p in poses]
        # In the color of what is there already it would not be seen.
        if any((sheet.labels[c] == color).mean() > 0.5 for c in covers if c.any()):
            continue
        if len(marks) + len(poses) <= most:
            palette = grown
            marks += [(_CIRCLE, p, color) for p in poses]
    if not marks:
        return sheet
    marks.sort(key=lambda m: -m[1][2])  # a glint goes on top of its pupil
    labels = sheet.labels.copy()
    for shape, pose, color in marks:
        labels[coverage(shape, pose, size) > 0] = color
    under = sheet.labels if sheet.under is None else sheet.under
    return replace(sheet, labels=labels, palette=palette, marks=(*sheet.marks, *marks), under=under)
