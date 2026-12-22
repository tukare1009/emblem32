"""The sheet of a human face: drawn part by part, the way one would draw it.

A photograph's light and dark say little about what a face is made of. So hair, skin, neck and
clothes come from a network, the features are drawn from the points of a face mesh, and only
then does light add a few tones to each.
"""

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from .color import distance, oklab, unoklab
from .face import (
    BODY,
    BROWS,
    CLOTHES,
    EYES,
    GROUND,
    HAIR,
    IRISES,
    LIPS,
    MOUTH,
    OTHER,
    OVAL,
    SKIN,
    Face,
)
from .marks import fit
from .outline import POOL, coverage
from .photo import _ground_color
from .sheet import SIZE, Arr, Sheet, fill, regions_of, soften

_UNDER_NOSE = [98, 97, 2, 326, 327]
_WINGS = [64, 294]


class _Page:
    """Colors laid over each other, last on top."""

    def __init__(self, base: Arr) -> None:
        self.labels = np.zeros((SIZE, SIZE), np.uint8)
        self.colors = [base]

    def paint(self, mask: Arr, color: Arr) -> None:
        if not mask.any():
            return
        gaps = distance(np.array(self.colors), color[None])
        same = int(gaps.argmin())
        if gaps[same] > 0.035:
            self.colors.append(color)
            same = len(self.colors) - 1
        self.labels[mask] = same


def _polygon(points: Arr) -> Arr:
    out = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(out, [np.round(points * SIZE * 16).astype(np.int32)], 1, shift=4)
    return out > 0


def _line(points: Arr, width: float) -> Arr:
    out = np.zeros((SIZE, SIZE), np.uint8)
    thick = max(1, round(width * SIZE))
    cv2.polylines(out, [np.round(points * SIZE * 16).astype(np.int32)], False, 1, thick, shift=4)
    return out > 0


def _grown(points: Arr, across: float, up: float | None = None) -> Arr:
    middle = (points.max(0) + points.min(0)) / 2
    out: Arr = middle + (points - middle) * [across, across if up is None else up]
    return out


def _tones(values: Arr, mask: Arr, most: int, apart: float, sigma: float, least: float) -> Arr:
    """Split a masked area into at most `most` smooth tones by its colors; -1 outside."""
    out = np.full(mask.shape, -1, np.int64)
    if mask.sum() < 40:
        return np.where(mask, 0, out)
    calm = np.stack([soften(fill(values, mask)[..., i], sigma) for i in range(3)], -1)
    data = calm[mask].astype(np.float32) * np.array([1, 1.5, 1.5], np.float32)
    for k in range(most, 0, -1):
        stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        cv2.setRNGSeed(1)
        _, which, middle = cv2.kmeans(  # type: ignore[call-overload]
            data, k, None, stop, 4, cv2.KMEANS_PP_CENTERS
        )
        gap = np.sqrt(((middle[:, None] - middle[None]) ** 2).sum(-1)) + np.eye(k) * 9
        if k == 1 or gap.min() > apart:
            break
    out[mask] = which.ravel()
    votes = np.stack([soften((out == i).astype(np.float32), sigma) for i in range(k)])
    out[mask] = votes.argmax(0)[mask]
    for _ in range(3):  # slivers go to whatever is around them
        piece = regions_of((out + 1).astype(np.uint8))
        count = np.bincount(piece.ravel())
        small = (count[piece] < least * mask.size) & mask
        if not small.any() or (small == mask).all():
            break
        out[mask] = fill(out, mask & ~small)[mask]
    return out


def _fewer(labels: Arr, colors: Arr, most: int) -> Arr:
    """For each color, the one to use in its place so that `most` are left. The ground stays."""
    use = np.arange(len(colors))
    area = np.bincount(labels.ravel(), minlength=len(colors)).astype(float)
    while len(left := np.unique(use)) > max(most, 2):
        a, b = np.array([(i, j) for i in left[1:] for j in left[1:] if i < j]).T
        gap = np.sqrt(((colors[a] - colors[b]) ** 2).sum(-1))
        k = int((gap * np.minimum(area[a], area[b]) ** 0.25).argmin())
        small, large = (a[k], b[k]) if area[a[k]] < area[b[k]] else (b[k], a[k])
        use[use == small] = large
        area[large] += area[small]
    return use


def portrait_sheet(image: Arr, face: Face, parts: Arr, layers: int = 32, colors: int = 0) -> Sheet:
    """A sheet from a square uint8 photograph, its face, and what `name_parts` says of it.

    Up to half of `layers` go to the features. `colors` limits the colors, ground included.
    """
    small = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lab = oklab(small).astype(np.float32)
    points = face.points
    tall = float(np.ptp(points[OVAL][:, 1]))
    unit = tall * SIZE

    share = np.stack([cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for p in parts])
    share[OTHER] *= 0.5
    share = np.stack([soften(p, 0.012 * unit) for p in share])
    part = share.argmax(0)
    for k in (HAIR, BODY, CLOTHES, OTHER, SKIN):  # nothing but large pieces
        piece = regions_of((part == k).astype(np.uint8))
        count = np.bincount(piece.ravel())
        part[(part == k) & (count[piece] < 0.004 * part.size)] = 9
    part = fill(part, part != 9)
    inside = part != GROUND

    features = np.zeros((SIZE, SIZE), bool)
    for group in (*BROWS, *EYES, LIPS):
        features |= _polygon(_grown(points[group], 1.3, 1.7))

    page = _Page(np.array([-9.0, 0.0, 0.0]))  # the ground, whose color comes last

    def tone(mask: Arr, vivid: float = 1.12) -> Arr:
        color: Arr = np.median(lab[mask], 0).astype(np.float64)
        return color * [1, vivid, vivid]

    def shades(mask: Arr, most: int, apart: float, sigma: float, least: float) -> None:
        if not mask.any():
            return
        level = _tones(lab, mask, most, apart, sigma * unit, least)
        for i in np.unique(level[mask]):
            page.paint(level == i, tone(level == i))

    shades(part == CLOTHES, 3, 0.14, 0.04, 0.006)
    body = part == BODY
    if body.any():
        page.paint(body, tone(body))
    skin = part == SKIN
    if not skin.any():
        raise ValueError("too little of the face can be seen in this picture")
    if not (skin & ~features).any():
        features &= ~skin
    bare = fill(lab, skin & ~features)
    level = _tones(bare, skin, 2, 0.065, 0.045 * unit, 0.02)
    whole = tone(skin & ~features)
    dark = None
    for i in np.unique(level[skin]):
        here = (level == i) & ~features
        color = tone(here if here.any() else level == i)
        # Colored light on a cheek reads as paint; shadow keeps most of the skin's own color.
        color[1:] = 0.25 * color[1:] + 0.75 * whole[1:] * np.clip(color[0] / whole[0], 0.7, 1.1)
        # With two tones only, a shadow at full strength cuts the face in half.
        color[0] += 0.3 * (whole[0] - color[0])
        page.paint(level == i, color)
        dark = color if dark is None or color[0] < dark[0] else dark
    assert dark is not None
    if (part == OTHER).any():
        page.paint(part == OTHER, tone(part == OTHER))
    shades(part == HAIR, 3, 0.1, 0.04, 0.008)

    # The features. They are drawn a little larger than they are, as in any small portrait.
    deep = np.array([max(dark[0] - 0.16, 0.12), *(dark[1:] * 0.9)])
    ink = np.array([0.17, *(dark[1:] * 0.25)])

    # What to draw, from the bottom up: how much a face needs it (1 is most), masks that get
    # one shape between them, and their color.
    wants: list[tuple[int, list[Arr], Arr, Arr]] = []

    def mark(rank: int, masks: list[Arr], color: Arr, shapes: Arr = POOL) -> None:
        masks = [m for m in masks if m.sum() > 12]
        if masks:
            wants.append((rank, masks, color, shapes))

    half = len(LIPS) // 2 + 1
    nose = points[_UNDER_NOSE]
    lift = np.array([[0, 0.0], [0, -0.035], [0, -0.02], [0, -0.035], [0, 0.0]]) * tall
    wide = points[_WINGS]
    mark(5, [_polygon(np.vstack([wide[:1], nose, wide[1:], (nose + lift)[::-1]]))], deep)

    # Frames of glasses are the one thing worn that a face is known by.
    frames = share[OTHER] * 2 > 0.3
    near = _polygon(_grown(points[[*EYES[0], *EYES[1]]], 1.7, 5.0))
    glasses = (frames & near).sum() > 0.02 * near.sum()
    if glasses:
        rims, holes = [], []
        edge = 0.024 * tall
        for group in EYES:
            eye = points[group]
            middle, reach = (eye.max(0) + eye.min(0)) / 2, np.ptp(eye[:, 0])
            around = middle + reach * np.array([[-1, -0.9], [1, -0.9], [1, 1], [-1, 1]])
            ys, xs = np.nonzero(frames & near & _polygon(around))
            if len(ys) < 20:
                continue
            least = (np.percentile([xs, ys], 3, axis=1) + 0.5) / SIZE
            most = (np.percentile([xs, ys], 97, axis=1) + 0.5) / SIZE
            turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
            round_ = np.stack([np.cos(turn), np.sin(turn)], -1)
            round_ = np.sign(round_) * np.abs(round_) ** 0.6
            rims.append(_polygon((least + most) / 2 + round_ * ((most - least) / 2 + edge / 2)))
            holes.append(_polygon((least + most) / 2 + round_ * ((most - least) / 2 - edge / 2)))
        color = np.median(lab[frames & near], 0).astype(np.float64)
        mark(8, [_line(points[[EYES[0][8], EYES[1][0]]], edge)], color)
        mark(8, rims, color)
        mark(8, holes, whole)

    eyes = []
    for group, iris in zip(EYES, IRISES, strict=True):
        eye = points[group]
        across, high_ = np.ptp(eye, 0)
        if across > 0.06 * tall:  # else it is turned out of sight
            eye = _grown(eye, 1.35, max(1.4, 0.05 * tall / max(high_, 1e-6)))
            eyes.append((eye, points[iris]))
    mark(4, [_polygon(eye) for eye, _ in eyes], np.array([0.9, *(dark[1:] * 0.15)]))
    balls = []
    for eye, iris_ in eyes:
        size = np.hypot(*(iris_[1:] - iris_[0]).T).mean()
        size = min(1.05 * size, 0.5 * np.ptp(eye[:, 1]))
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        balls.append(_polygon(iris_[0] + size * np.stack([np.cos(turn), np.sin(turn)], -1)))
    mark(1, balls, ink, np.array([SHAPE_IDS.index("full-circle")]))
    mark(7, [_line(eye[:9], 0.02 * tall) for eye, _ in eyes], ink)

    brows, colors_ = [], []
    for group in BROWS:
        seen = _polygon(_grown(points[group], 1.08, 1.25)) & (part != HAIR)
        if seen.sum() > 20:
            brows.append(seen)
            light = lab[seen][:, 0]
            colors_.append(np.median(lab[seen][light <= np.percentile(light, 45)], 0))
    if brows:
        color = np.mean(colors_, 0).astype(np.float64)
        color[0] = min(color[0], whole[0] - 0.16)
        mark(3, brows, color)

    lips, mouth = _polygon(points[LIPS]), _polygon(points[MOUTH])
    if lips.any():
        red = np.median(lab[lips], 0).astype(np.float64) * [1, 1.15, 1.15]
        mark(6, [lips], red)
    if points[14, 1] - points[13, 1] > 0.03 * tall and mouth.any():
        teeth = np.percentile(lab[mouth][:, 0], 60) > 0.6
        mark(2, [mouth], np.array([0.93, 0, 0.01]) if teeth else ink)
    else:
        mark(2, [_line(points[MOUTH[:half]], 0.022 * tall)], ink)

    room, ranks = layers // 2, set()
    for rank in sorted({w[0] for w in wants}):
        room -= sum(len(masks) for k, masks, _, _ in wants if k == rank)
        if room < 0:
            break
        ranks.add(rank)
    marks: list[tuple[int, Arr, int]] = []
    under = page.labels.copy()
    for rank, masks, color, shapes in wants:
        if rank not in ranks:
            continue
        shape, poses, _ = fit(masks, shapes)
        for pose in poses:
            seen = coverage(shape, pose, SIZE) > 0
            page.paint(seen, color)
            marks.append((shape, pose, int(np.bincount(page.labels[seen]).argmax())))

    page.labels[~inside] = under[~inside] = 0
    palette = np.array(page.colors)
    palette[:, 0] = np.clip(palette[:, 0], 0.05, 0.97)
    rim = cv2.dilate((~inside).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    count = np.bincount(page.labels[inside & rim], minlength=len(palette)).astype(float)
    labels = page.labels
    if colors:
        use = _fewer(labels, palette, colors)
        labels, under = use[labels], use[under]
        marks = [(s, p, int(use[c])) for s, p, c in marks]
    if not inside.all():
        palette[0] = _ground_color(
            np.median(lab[~inside], 0).astype(float), palette, count / max(float(count.sum()), 1.0)
        )
    focus = np.ones((SIZE, SIZE), np.float32)
    for group in (*EYES, *BROWS, LIPS):
        focus[_polygon(_grown(points[group], 1.4, 1.8))] = 4
    focus = soften(focus, 0.01 * unit)
    return Sheet(
        labels,
        unoklab(palette),
        small,
        ground=~inside,
        focus=focus,
        marks=tuple(marks),
        under=under,
    ).with_labels(labels)


__all__ = ["portrait_sheet"]
