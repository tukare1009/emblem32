"""The sheet of a face as a poster: four tones of light and shadow, in colors of its own.

Nothing is laid on such a face. Eyes, nose and mouth are what the masses of light and shadow
leave between them, cut deeper and a little larger than they are. What a person is known by is
then drawn on purpose, because light alone loses it: glasses, the set of the mouth, a mustache.
"""

from itertools import product
from pathlib import Path

import cv2
import numpy as np

from ..kinds import PALETTES
from ..shapes import SHAPE_IDS
from .budget import layers_needed
from .color import oklab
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
    look_again,
)
from .outline import coverage
from .portrait import _grown, _line, _polygon
from .sheet import SIZE, Arr, Sheet, ellipse, fill, regions_of, soften

TONES = 4
PRICE = 1.0  # of a draft, for each layer it needs too many
_DARK, _SHADE, _LIGHT = 0, 1, TONES - 1
_KEY = [*EYES[0], *EYES[1], *BROWS[0], *BROWS[1], *LIPS, 98, 97, 2, 326, 327, 4, *OVAL]
_RING = SHAPE_IDS.index("circle-02")  # the only one there is
_NOSE = [98, 97, 2, 326, 327, 64, 294, 4]


def _swell(face: Face) -> tuple[Arr, Arr]:
    """Where each pixel of the poster looks in the picture: eyes and mouth come out larger."""
    points = face.points * SIZE
    tall = np.ptp(points[OVAL][:, 1])
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    spots = [(points[e].mean(0), 0.17, 1.35) for e in EYES]
    for middle, reach, by in (*spots, (points[LIPS].mean(0), 0.24, 1.14)):
        dx, dy = x - middle[0], y - middle[1]
        far = np.hypot(dx, dy) / (reach * tall)
        near = np.where(far < 1, (1 - far**2) ** 2, 0) * (1 - 1 / by)
        x, y = middle[0] + dx * (1 - near), middle[1] + dy * (1 - near)
    return x.astype(np.float32), y.astype(np.float32)


def _cuts(values: Arr, mask: Arr, count: int) -> Arr:
    """The values that split a masked area into `count` tones."""
    data = values[mask].reshape(-1, 1).astype(np.float32)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    cv2.setRNGSeed(1)
    _, _, middle = cv2.kmeans(  # type: ignore[call-overload]
        data, count, None, stop, 4, cv2.KMEANS_PP_CENTERS
    )
    middle = np.sort(middle.ravel())
    out: Arr = (middle[1:] + middle[:-1]) / 2
    return out


def _without_crumbs(level: Arr, mask: Arr, need: Arr | float) -> Arr:
    """Pieces smaller than `need` pixels go to whatever is around them."""
    for _ in range(4):
        piece = regions_of((level + 1).astype(np.uint8))
        small = (np.bincount(piece.ravel())[piece] < need) & mask
        if not small.any() or (small == mask).all():
            break
        level = np.where(mask, fill(level, mask & ~small), -1)
    return level


def _calm(level: Arr, mask: Arr, near: Arr, unit: float, wide: float, least: float) -> Arr:
    """Take out what is thinner than a brush, and crumbs; features may be finer."""

    def tidy(level: Arr) -> Arr:
        votes = [soften(((level == i) & mask).astype(np.float32), 0.006 * unit) for i in range(4)]
        level = np.where(mask, np.stack(votes).argmax(0), -1)
        need = np.where(near > 0.4, least * 0.12, least) * SIZE**2
        return _without_crumbs(level, mask, need)

    level = tidy(level)
    keep: Arr = np.zeros_like(mask)
    for i in range(TONES):
        one = (level == i).astype(np.uint8)
        broad, fine = (
            cv2.morphologyEx(one, cv2.MORPH_OPEN, ellipse(max(low, int(size * unit) | 1)))
            for low, size in ((3, wide), (1, 0.016))
        )
        keep |= np.where(near > 0.35, fine, broad) > 0
    if (keep & mask).any():
        level = np.where(mask, fill(level, keep & mask), -1)
    return tidy(level)


def _masses(lab: Arr, part: Arr, inside: Arr, near: Arr, unit: float, relight: float) -> Arr:
    """Four tones for the skin, two each for hair and clothes."""
    skin = (part == SKIN) | (part == BODY)
    if skin.sum() < 200:
        raise ValueError("too little of the face can be seen in this picture")
    light = fill(lab, skin)[..., 0]
    # Part of the light that falls across the whole face is taken away.
    even = light - relight * (soften(light, 0.3 * unit) - np.median(light[skin]))
    broad = soften(cv2.medianBlur(even.astype(np.float32), 5), 0.04 * unit)
    fine = soften(even, 0.009 * unit)
    value = near * fine + (1 - near) * broad
    value += near * 0.6 * (fine - soften(even, 0.05 * unit))  # features are cut deeper
    cuts = _cuts(value, skin, TONES)
    level = np.where(skin, np.digitize(value, cuts), -1)
    out = np.where(skin, _calm(level, skin, near, unit, 0.05, 0.005), _DARK)
    # Hair no darker than the skin is a light mass; any other is a dark one.
    fair = float(np.median(light[skin & (near < 0.2)])) - 0.02
    for kind in (HAIR, CLOTHES, OTHER):
        here = part == kind
        if here.sum() < 200:
            continue
        soft = soften(fill(lab, here)[..., 0], 0.045 * unit)
        count = 1 if kind == OTHER else 2
        level = np.digitize(soft, _cuts(soft, here, count)) if count > 1 else here * 0
        level = _calm(np.where(here, level, -1), here, near * 0, unit, 0.06, 0.008)
        base = 2 if kind == HAIR and np.median(lab[here][:, 0]) > min(fair, 0.62) else 0
        for i in np.unique(level[here]):
            tone = base + i
            if kind != HAIR:
                tone = int(np.digitize(np.median(lab[level == i][:, 0]), cuts))
            out[level == i] = tone
    return np.where(inside, out, -1)


def _round_off(level: Arr, inside: Arr, near: Arr, unit: float, smooth: float) -> Arr:
    """Rounder borders away from the features, over the whole figure."""

    def blurred(sigma: float) -> Arr:
        return np.stack([soften((level == i).astype(np.float32), sigma) for i in range(TONES)])

    close = np.clip(near * 2.2, 0, 1)[None]
    votes = close * blurred(1.0) + (1 - close) * blurred(smooth * unit)
    need = np.where(near > 0.5, 0.0024, 0.012) * unit**2
    return _without_crumbs(np.where(inside, votes.argmax(0), -1), inside, need)


class _Pen:
    """Draws on the finished masses, in the coordinates of the face's own points."""

    def __init__(self, level: Arr, inside: Arr, face: Face) -> None:
        self.level, self.inside = level, inside
        self.points = face.points
        self.tall = float(np.ptp(face.points[OVAL][:, 1]))
        self.maps = _swell(face)

    def warped(self, mask: Arr) -> Arr:
        out: Arr = cv2.remap(mask.astype(np.float32), *self.maps, cv2.INTER_LINEAR) > 0.5
        return out & self.inside

    def around(self, mask: Arr, reach: float) -> Arr:
        wide = cv2.dilate(mask.astype(np.uint8), ellipse(int(reach * self.tall * SIZE) | 1))
        return (wide > 0) & ~mask & self.inside

    def tone(self, mask: Arr, other: int = 2) -> int:
        return int(np.median(self.level[mask])) if mask.any() else other

    def eyes(self) -> list[tuple[Arr, Arr]]:
        """For each eye in sight: all of it, and what is dark in it (iris and lashes)."""
        out = []
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for group, iris in zip(EYES, IRISES, strict=True):
            eye = self.points[group]
            if np.ptp(eye[:, 0]) < 0.06 * self.tall:
                continue
            ball = _polygon(_grown(eye, 1.15, 1.35))
            middle = self.points[iris[0]]
            size = 1.1 * np.hypot(*(self.points[iris[1:]] - middle).T).mean()
            disc = _polygon(middle + size * np.stack([np.cos(turn), np.sin(turn)], -1))
            lashes = ball & ~np.roll(ball, max(2, int(0.02 * self.tall * SIZE)), 0)
            out.append((self.warped(ball), self.warped((disc & ball) | lashes)))
        return out

    def glasses(self, other: Arr, near: Arr) -> list[Arr]:
        """Draw frames where the picture has some. Returns where the ring of each goes."""
        points, tall, edge = self.points, self.tall, 0.038 * self.tall
        frames = other > 0.3
        zone = _polygon(_grown(points[[*EYES[0], *EYES[1]]], 1.7, 5.0))
        if (frames & zone).sum() <= 0.02 * zone.sum():
            return []
        rings = []
        for group in EYES:
            eye = points[group]
            middle, reach = (eye.max(0) + eye.min(0)) / 2, np.ptp(eye[:, 0])
            near_eye = middle + reach * np.array([[-1, -0.9], [1, -0.9], [1, 1], [-1, 1]])
            found = self.warped(frames & zone & _polygon(near_eye))
            ys, xs = np.nonzero(found)
            if len(ys) < 20:
                return []
            low, high = ((np.percentile([xs, ys], p, axis=1) + 0.5) / SIZE for p in (3, 97))
            place = np.round((low + high) / 2, 2)
            half = np.maximum(np.round((high - low) / 2 + edge / 2, 2), 0.02)
            rings.append(np.array([*place, *half, 0.0, 0.0]))
        rings.sort(key=lambda ring: float(ring[0]))
        a, b = rings
        level = 0.35 * tall * 0.1
        y, z = a[1] - level, b[1] - level
        ears = points[OVAL][:, 0]
        bars = [
            ((a[0] + 0.85 * a[2], y), (b[0] - 0.85 * b[2], z)),
            ((ears.min(), y), (a[0] - 0.9 * a[2], y)),
            ((b[0] + 0.9 * b[2], z), (ears.max(), z)),
        ]
        rims = np.logical_or.reduce([coverage(_RING, ring, SIZE) > 0 for ring in rings])
        rims |= np.logical_or.reduce([_line(np.array(bar), edge) for bar in bars])
        rims &= self.inside
        disc = SHAPE_IDS.index("full-circle")
        glass = np.logical_or.reduce([coverage(disc, ring, SIZE) > 0 for ring in rings])
        glass &= self.inside & ~rims
        behind = self.tone((near > 0.2) & self.inside & ~rims)
        self.level[rims] = _DARK
        self.level[glass] = min(_LIGHT, max(behind, 2))
        # Brows of the frames' own tone would run into them.
        brows = np.logical_or.reduce([_polygon(_grown(points[g], 1.1, 1.5)) for g in BROWS])
        self.level[self.warped(brows) & ~rims & ~glass & (self.level == _DARK)] = _SHADE
        return rings

    def mouth(self, mustache: bool) -> None:
        points, tall = self.points, self.tall
        lips = self.warped(_polygon(_grown(points[LIPS], 1.03, 1.12)))
        ring = self.around(lips, 0.09)
        beside = self.tone(ring)
        line = points[MOUTH[: len(MOUTH) // 2 + 1]]
        if points[14, 1] - points[13, 1] > 0.03 * tall:
            self.level[ring & (self.level == _LIGHT)] = _LIGHT - 1  # only the teeth are bright
            self.level[lips] = _SHADE if beside > _SHADE else _DARK
            self.level[self.warped(_polygon(_grown(points[MOUTH], 1.04, 1.25)))] = _LIGHT
        else:
            left = np.arange(SIZE)[None] < points[0, 0] * SIZE
            for side in (left, ~left):
                if (ring & side).any():
                    self.level[lips & side] = max(self.tone(ring & side) - 1, _SHADE)
            first = line[:1] + 0.6 * (line[:1] - line[1:2])
            last = line[-1:] + 0.6 * (line[-1:] - line[-2:-1])
            self.level[self.warped(_line(np.vstack([first, line, last]), 0.034 * tall))] = _DARK
        if mustache:
            self._mustache(beside)

    def _mustache(self, beside: int) -> None:
        points, tall = self.points, self.tall

        def at(point: int, right: float = 0.0, down: float = 0.0) -> Arr:
            out: Arr = points[point] + np.array([right, down]) * tall
            return out

        top = [at(98, -0.01), at(97, 0, 0.012), at(2, 0, 0.012), at(326, 0, 0.012), at(327, 0.01)]
        right = [at(291, 0.055, -0.02), at(291, 0.05, 0.035), at(270, 0, 0.012)]
        left = [at(40, 0, 0.012), at(61, -0.05, 0.035), at(61, -0.055, -0.02)]
        self.level[self.warped(_polygon(np.array([*top, *right, at(0, 0, 0.02), *left])))] = (
            _LIGHT if beside < _LIGHT else _DARK
        )
        if beside < _LIGHT:
            under = np.array([at(p, 0, 0.02) for p in (61, 78, 13, 308, 291)])
            self.level[self.warped(_line(under, 0.03 * tall))] = _DARK


def _figure(inside: Arr, unit: float) -> Arr:
    """One figure, without the thin scraps at its edges."""
    pad = 60
    wide = cv2.copyMakeBorder(inside.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    opened = cv2.morphologyEx(wide, cv2.MORPH_OPEN, ellipse(int(0.13 * unit) | 1))
    body: Arr = opened[pad:-pad, pad:-pad] > 0
    if not body.any():
        return inside
    piece = regions_of(body.astype(np.uint8))
    out: Arr = body & (piece == np.bincount(piece[body]).argmax())
    return out


def poster_sheet(
    image: Arr,
    face: Face,
    parts: Arr,
    palette: str = "ember",
    mustache: bool = False,
    relight: float = 0.45,
    smooth: float = 0.03,
) -> Sheet:
    """A poster from a square uint8 photograph, its face, and what `name_parts` says of it.

    `relight` is how much of the light across the face to even out, and `smooth` how round the
    masses are, in heights of the face.
    """
    small = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    unit = float(np.ptp(face.points[OVAL][:, 1])) * SIZE
    maps = _swell(face)

    def warp(values: Arr) -> Arr:
        out: Arr = cv2.remap(values, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out

    lab = oklab(warp(small)).astype(np.float32)
    share = np.stack([cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for p in parts])
    part = np.stack([soften(warp(p), 0.01 * unit) for p in share]).argmax(0)
    near = np.zeros((SIZE, SIZE), np.float32)
    for group, across, up in (
        (EYES[0] + BROWS[0], 1.25, 1.3),
        (EYES[1] + BROWS[1], 1.25, 1.3),
        (LIPS, 1.2, 1.4),
        (_NOSE, 1.2, 1.2),
    ):
        near[_polygon(_grown(face.points[group], across, up))] = 1
    near = soften(near, 0.03 * unit)
    inside = _figure(part != GROUND, unit)
    level = _round_off(_masses(lab, part, inside, near, unit, relight), inside, near, unit, smooth)

    pen = _Pen(level, inside, face)
    eyes = pen.eyes()
    rings = pen.glasses(share[OTHER], near)
    pen.mouth(mustache)
    for ball, dark in eyes:
        level[ball] = min(_LIGHT, max(pen.tone(pen.around(ball, 0.05), 1) + 1, 2))
        level[dark] = _DARK

    labels = np.where(inside, level, TONES).astype(np.uint8)
    colors = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in PALETTES[palette]])
    covered = np.zeros(labels.shape, bool)
    for ring in rings:
        covered |= coverage(_RING, ring, SIZE) > 0
    return Sheet(
        labels,
        colors.astype(np.uint8),
        small,
        ground=~inside,
        focus=(1 + 9 * near).astype(np.float32),
        marks=tuple((_RING, ring, _DARK) for ring in rings),
        under=fill(labels, ~covered),  # or the search would draw the rings as well
    ).with_labels(labels)


def likeness(picture: Arr, image: Arr, face: Face) -> float:
    """Whether light and dark fall where they do in the photograph: -1 to 1, within the face."""
    oval = face.points[OVAL]
    unit = float(np.ptp(oval[:, 1])) * SIZE
    inside = _polygon(oval)
    if not inside.any():
        return 0.0
    weight = inside.astype(np.float32)
    whole = np.maximum(cv2.GaussianBlur(weight, (0, 0), 0.16 * unit), 1e-3)
    out = []
    for sigma in (0.015, 0.04):
        pair = []
        for one in (picture, image):
            small = cv2.resize(one, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            light = cv2.GaussianBlur(oklab(small)[..., 0].astype(np.float32), (0, 0), sigma * unit)
            local = cv2.GaussianBlur(light * weight, (0, 0), 0.16 * unit) / whole
            pair.append((light - local)[inside])
        out.append(float(np.corrcoef(pair[0], pair[1])[0, 1]))
    return float(np.nan_to_num(np.mean(out)))


def reading(picture: Arr, face: Face, models: Path) -> float:
    """How surely a picture still shows a face, with every feature where it was: 14 at best.

    The network that found the face is asked again, about the picture and a blurred copy.
    """
    small = cv2.resize(picture, (320, 320), interpolation=cv2.INTER_AREA)
    tall = float(np.ptp(face.points[OVAL][:, 1]))
    out = []
    for one in (picture, cv2.GaussianBlur(small, (0, 0), 1.5)):
        sure, points = look_again(one, face, models)
        off = np.hypot(*(points[_KEY] - face.points[_KEY]).T).mean() / tall
        out.append(min(max(sure, -2), 14) - 60 * min(off, 0.2))
    return float(np.mean(out))


def value(picture: Arr, image: Arr, face: Face, models: Path) -> float:
    """How good a poster is: it reads as a face, and as this one."""
    return reading(picture, face, models) + 25 * likeness(picture, image, face)


def best_poster(
    image: Arr, face: Face, parts: Arr, models: Path, palette: str, mustache: bool, layers: int
) -> Sheet:
    """The best of a few drafts. Which light suits a face cannot be told beforehand."""

    def worth(sheet: Sheet) -> float:
        assert sheet.ground is not None
        part = regions_of(sheet.labels)
        need = sum(layers_needed(part == i) for i in np.unique(part[~sheet.ground]))
        return value(sheet.picture(), image, face, models) - PRICE * max(need - layers, 0)

    drafts = [
        poster_sheet(image, face, parts, palette, mustache, relight, smooth)
        for relight, smooth in product((0.2, 0.45, 0.7), (0.03, 0.045, 0.065))
    ]
    return max(drafts, key=worth)


__all__ = ["best_poster", "likeness", "poster_sheet", "reading", "value"]
