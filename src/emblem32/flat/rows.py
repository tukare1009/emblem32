"""Things that come several times over, such as teeth, feather marks or windows.

The search weighs every one by itself, so nine equal triangles become nine different scraps.
Here like parts are found first, in the plan and in the picture itself, where a plan may have
melted them together, and all of a group get one shape, one size and one turn.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from .color import distance, oklab
from .compose import mirrored
from .marks import fit
from .outline import coverage
from .sheet import Arr, Sheet, regions_of

_MANY = 300  # more small parts than this are a texture
_FEWEST = 3  # two are a pair, and mirroring sees to those
_SMALL, _LARGE = 0.0004, 0.007  # sizes, as shares of the canvas
_LIKE = 0.7  # least overlap, laid on each other, for two parts to be the same thing
_GOOD = 0.8  # least overlap of the one shape with the average of them
_THIN = 0.02  # the narrowest a shape can be set; thinner things cannot overlap as well
_PLAIN = 0.08  # overlap given up to have a square or a circle, where nothing else would show
_TINY = 0.03  # half the width of what that goes for
_SQUARE, _CIRCLE = SHAPE_IDS.index("square-full"), SHAPE_IDS.index("full-circle")
_LONG = 1.6  # a small thing longer than this is a bar, a shorter one a dot
_CLOSE = 0.1  # a color of the picture is one of the plan's when nearer than this
_LEVEL = 0.012  # parts closer than this in height or across are meant to be in line


@dataclass(frozen=True)
class _Part:
    x: float  # middle, in pixels
    y: float
    area: int
    color: int
    around: int  # the color it lies on
    stamp: Arr  # the part in a small square about its middle
    mask: Arr  # and on the canvas
    flipped: bool = False  # the stamp shows it as in a mirror


def _parts(labels: Arr) -> list[_Part]:
    """Small parts that lie on one color."""
    size, half = len(labels), int(0.09 * len(labels))
    region = regions_of(labels)
    count = np.bincount(region.ravel())
    some = np.nonzero((count > _SMALL * size**2) & (count < _LARGE * size**2))[0]
    out: list[_Part] = []
    if len(some) > _MANY:
        return out
    wide = np.pad(region.astype(np.int32), half + 1, constant_values=-1)
    for i in some:
        ys, xs = np.nonzero(region == i)
        if max(np.ptp(xs), np.ptp(ys)) > 1.6 * half or min(xs.min(), ys.min()) == 0:
            continue
        if max(xs.max(), ys.max()) == size - 1:
            continue
        box = (
            slice(max(ys.min() - 5, 0), ys.max() + 6),
            slice(max(xs.min() - 5, 0), xs.max() + 6),
        )
        it = (region[box] == i).astype(np.uint8)
        # Not right at the edge, where a picture blends the colors.
        ring = cv2.dilate(it, np.ones((9, 9), np.uint8)) > 0
        ring &= cv2.dilate(it, np.ones((5, 5), np.uint8)) == 0
        near = np.bincount(labels[box][ring])
        if near.max() < 0.7 * near.sum() or near.argmax() == labels[ys[0], xs[0]]:
            continue
        x, y = xs.mean() + 0.5, ys.mean() + 0.5
        a, b = int(y) + 1, int(x) + 1
        stamp = wide[a : a + 2 * half + 1, b : b + 2 * half + 1] == i
        color = int(labels[ys[0], xs[0]])
        out.append(_Part(x, y, len(xs), color, int(near.argmax()), stamp, region == i))
    return out


def _groups(parts: list[_Part]) -> list[list[_Part]]:
    """Parts that are the same thing, the largest groups first."""
    left, groups = list(range(len(parts))), list[list[_Part]]()
    alike = [[j for j, q in enumerate(parts) if q is p or _same(p, q)] for p in parts]
    while left:
        # The part most others are like stands for its group.
        group = max(([j for j in alike[i] if j in left] for i in left), key=len)
        if len(group) < _FEWEST:
            break
        groups.append([parts[i] for i in group])
        left = [i for i in left if i not in group]
    return groups


def _one_shape(group: list[_Part], size: int) -> tuple[int, Arr] | None:
    """The shape and pose, about the middle of the canvas, that suits the average of them."""
    average = np.mean([m.stamp for m in group], 0) > 0.5
    if not average.any():
        return None
    half, middle = len(average) // 2, size // 2
    canvas = np.zeros((size, size), np.uint8)
    span = slice(middle - half, middle + half + 1)
    canvas[span, span] = average
    shape, (pose,), good = fit([canvas])
    sides = cv2.minAreaRect(np.argwhere(average).astype(np.float32))[1]
    if min(pose[2:4]) < _TINY:
        plain = _SQUARE if max(sides) > _LONG * min(sides) else _CIRCLE
        _, (basic,), fair = fit([canvas], np.array([plain]))
        if fair > good - _PLAIN:
            shape, pose, good = plain, basic, fair
    thick = min(sides) / size
    if good < _GOOD * min(1.0, max(thick / _THIN, 0.6)):
        return None
    pose = pose.copy()
    pose[:2] -= (middle + 0.5) / size
    straight = round(pose[4] / (math.pi / 2)) * math.pi / 2
    if abs(pose[4] - straight) < math.radians(4):
        pose[4] = straight
    return shape, pose


def _same(a: _Part, b: _Part) -> bool:
    if a.color != b.color or a.around != b.around or not 0.7 < a.area / b.area < 1.43:
        return False
    return float((a.stamp & b.stamp).sum() / (a.stamp | b.stamp).sum()) > _LIKE


def _in_line(values: Arr, axis: float | None) -> Arr:
    """Values that are nearly equal made equal, and nearly even steps between them made even.

    All on the grid a player can see, and none moved by more than `_LEVEL`: a slope or an arc
    stays one.
    """
    order = np.argsort(values, kind="stable")
    lines: list[Arr] = []
    for line in np.split(order, np.nonzero(np.diff(values[order]) > _LEVEL)[0] + 1):
        level = np.abs(values[line] - values[line].mean()).max() <= _LEVEL
        lines += [line] if level else [line[i : i + 1] for i in range(len(line))]
    at = np.array([values[line].mean() for line in lines])
    if len(at) > 2:
        middle = (at[0] + at[-1]) / 2
        middle = axis if axis is not None and abs(middle - axis) < _LEVEL else middle
        step = round(float(np.ptp(at)) / (len(at) - 1), 2)
        first = middle - step * (len(at) - 1) / 2
        even = (first if middle == axis else round(first, 2)) + step * np.arange(len(at))
        at = even if np.abs(even - at).max() < _LEVEL else np.round(at, 2)
    else:
        at = np.round(at, 2)
    out = values.copy()
    for line, value in zip(lines, at, strict=True):
        out[line] = value
    return out


def _reflected(shape: int, pose: Arr, axis: float) -> Arr:
    other = mirrored(pose, axis)
    if shape in (_SQUARE, _CIRCLE):  # the same from both sides
        other[5] = pose[5]
    return other


def _placed(group: list[_Part], shape: int, pose: Arr, size: int, axis: float | None) -> list[Arr]:
    """A pose for each, from the one that suits them all about its own middle."""
    poses = [_reflected(shape, pose, 0.0) if m.flipped else pose for m in group]
    x = _in_line(np.array([m.x / size + p[0] for m, p in zip(group, poses, strict=True)]), axis)
    y = _in_line(np.array([m.y / size + p[1] for m, p in zip(group, poses, strict=True)]), None)
    if axis is not None:
        for i in range(len(x)):
            other = np.abs(x + x[i] - 2 * axis) < 0.021
            other &= np.isclose(y, y[i]) & (np.arange(len(x)) > i)
            if other.any():
                x[np.argmax(other)] = 2 * axis - x[i]
    return [np.array([a, b, *p[2:]]) for a, b, p in zip(x, y, poses, strict=True)]


def _one_half(group: list[_Part], shape: int, pose: Arr, size: int, axis: float) -> list[Arr]:
    """Poses for halves that match exactly: one side is kept and drawn again on the other.

    Nothing if something in the middle would not match itself.
    """
    sides: list[list[_Part]] = [[], [], []]
    for m in group:
        sides[1 + int(np.sign(m.x / size - axis)) * (abs(m.x / size - axis) > 0.011)].append(m)
    half = max(sides[0], sides[2], key=len)
    kept = _placed([*half, *sides[1]], shape, pose, size, None)
    middle = [np.array([axis, *p[1:]]) for p in kept[len(half) :]]
    for p in middle:
        there, back = (coverage(shape, q, size) > 0.5 for q in (p, _reflected(shape, p, axis)))
        if (there != back).mean() > 0.0002:
            return []
    return [*(q for p in kept[: len(half)] for q in (p, _reflected(shape, p, axis))), *middle]


def with_rows(sheet: Sheet, layers: int, *, match: bool = False) -> Sheet:
    """The sheet with things that repeat as layers of their own, all alike.

    A group comes whole or is left to the search, and together they take three eighths of the
    layers at most. With `match` the halves of a mirrored subject stay the same.
    """
    size, axis = len(sheet.labels), sheet.axis
    match = match and axis is not None
    gaps = np.stack([distance(oklab(sheet.source), c) for c in oklab(sheet.palette)])
    seen = np.where(gaps.min(0) < _CLOSE, gaps.argmin(0), len(sheet.palette)).astype(np.uint8)
    own = _parts(sheet.labels)
    found = [own, [p for p in _parts(seen) if max(p.color, p.around) < len(gaps)]]
    if axis is not None:
        # Things that lean the other way on the other side are one group too.
        turned = [
            [
                replace(p, stamp=p.stamp[:, ::-1], flipped=True) if p.x > axis * size else p
                for p in v
            ]
            for v in found
        ]
        found = turned if match else [*found, *turned]
    groups = sorted((g for v in found for g in _groups(v)), key=len, reverse=True)

    under = (sheet.labels if sheet.under is None else sheet.under).copy()
    labels, marks = sheet.labels.copy(), list(sheet.marks)
    taken, room = np.zeros((size, size), bool), 3 * layers // 8 - len(marks)
    for group in groups:
        here = np.any([m.mask for m in group], 0)
        if (taken & here).any():
            continue
        best = _one_shape(group, size) if len(group) <= room else None
        if best is None:
            poses = []
        elif match and axis is not None:
            poses = _one_half(group, *best, size, axis)
        else:
            poses = _placed(group, *best, size, axis)
        if best is None or not poses or len(poses) > room:
            # Nor may a part of the group come alone, on one side of an even subject.
            taken |= here & (axis is not None and len(group) > room)
            continue
        cover = np.any([coverage(best[0], p, size) > 0.5 for p in poses], 0)
        if any(p.color != group[0].color and cover[p.mask].mean() > 0.5 for p in own):
            continue  # it would hide what lies on it
        if match and axis is not None:
            columns = np.round(2 * axis * size - 1 - np.arange(size)).astype(int)
            here |= here[:, columns.clip(0, size - 1)] & ((columns >= 0) & (columns < size))
        near = cv2.dilate(here.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        taken |= near
        for page in (under, labels):
            page[here | (near & (page == group[0].color))] = group[0].around
        marks += [(best[0], p, group[0].color) for p in poses]
        room -= len(poses)
    if len(marks) == len(sheet.marks):
        return sheet
    for shape, pose, color in marks:
        labels[coverage(shape, pose, size) > 0] = color
    return replace(sheet, labels=labels, marks=tuple(marks), under=under)
