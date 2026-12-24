"""The sheet of a face in the cartoon style: whole, plain masses, and every feature one shape.

The clean style (portrait.py) follows the light on a face, and a shadow then cuts the face into
patches. A cartoonist does not draw the light. One side of the face gets one plain shade, the
hair keeps its few tones, a beard, a shirt and a tie are whole things with an edge, and what a
person is known by, brows, glasses, a smile, curls, is drawn on top, a little larger than life.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from .color import oklab, unoklab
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
from .portrait import _fewer, _grown, _line, _Page, _tones
from .sheet import SIZE, Arr, Sheet, ellipse, fill

_W = 1024  # working width of the masks, in pixels
_DISC = np.array([SHAPE_IDS.index("full-circle")])
_PUPILS = 1  # their rank
_BROW = 0.1098  # usual height of the brows over the eyes, in heights of the face
_CLOTH = np.array([0.7, 2.5, 2.5], np.float32)  # in clothes, hue tells more than light
_GROUNDS = np.array(  # the plain grounds to choose from
    [
        [0.36, -0.03, -0.05],
        [0.84, -0.01, -0.02],
        [0.86, 0.01, 0.045],
        [0.62, -0.05, -0.035],
        [0.45, -0.06, 0.01],
    ]
)

Mass = tuple[Arr, Arr]  # a mask and its color


@dataclass
class _Mark:
    """Masks that get one shape between them. A face needs rank 1 the most."""

    rank: int
    masks: list[Arr]
    color: Arr
    shapes: Arr


@dataclass
class _Head:
    """What the parts of the style need to know of a face. Colors are in Oklab."""

    lab: Arr
    parts: Arr  # how sure the network is of each part
    part: Arr  # the likeliest part
    points: Arr
    tall: float  # height of the face, in canvas widths
    bare: Arr  # skin without the features
    locks: Arr  # hair, with the thin bits the network is less sure of
    skin: Arr
    shade: Arr
    ink: Arr
    hair: Arr
    side: int  # where the face is dark: -1 is left, 1 is right

    @property
    def light(self) -> Arr:
        out: Arr = self.lab[..., 0]
        return out

    def tone(self, mask: Arr) -> Arr:
        out: Arr = np.median(self.lab[mask], 0)
        return out


def _area(points: Arr) -> Arr:
    out = np.zeros((_W, _W), np.uint8)
    cv2.fillPoly(out, [np.round(points * _W * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return out > 0


def _curve(points: Arr, steps: int = 24) -> Arr:
    """A smooth closed outline through the points."""
    p = np.asarray(points, float)
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    out = []
    for i in range(len(p)):
        a, b, c, d = (p[(i + j) % len(p)] for j in (-1, 0, 1, 2))
        bend = (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3
        out.append(0.5 * (2 * b + (c - a) * t + bend))
    return np.vstack(out)


def _oval(middle: Arr, wide: float, high: float, turn: float = 0.0, power: float = 1.0) -> Arr:
    """Points around an ellipse; a power below 1 squares it off."""
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    p = np.stack([np.cos(t), np.sin(t)], -1)
    p = np.sign(p) * np.abs(p) ** power * [wide, high]
    spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    out: Arr = p @ spin.T + middle
    return out


def _bar(a: Arr, b: Arr, width: float) -> Arr:
    along = (b - a) / np.hypot(*(b - a))
    half = np.array([-along[1], along[0]]) * width / 2
    return np.array([a + half, b + half, b - half, a - half])


def _pieces(mask: Arr) -> tuple[Arr, Arr, Arr]:
    """Connected pieces: a number for every pixel, 0 outside; their areas; their middles."""
    _, number, stats, middle = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return number, stats[:, 4], middle


def _calm(mask: Arr, soft: float, least: float = 0.004) -> Arr:
    """The mask without small bumps, and without pieces smaller than this share of the canvas."""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), soft * _W) > 0.5
    number, area, _ = _pieces(m)
    keep = area > least * _W * _W
    keep[0] = False
    out: Arr = keep[number]
    return out


def _wider(mask: Arr, width: int) -> Arr:
    return cv2.dilate(mask.astype(np.uint8), np.ones((width, width), np.uint8)) > 0


def _opened(mask: Arr, width: float) -> Arr:
    """The mask without anything thinner than `width`."""
    disc = ellipse(int(width * _W) | 1)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disc) > 0


def _shrunk(mask: Arr) -> Arr:
    small = cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    out: Arr = small > 0.5
    return out


def _lighter(light: Arr, mask: Arr, percent: float) -> Arr:
    """The mask without its darkest part, unless it is all one tone."""
    out: Arr = mask & (light > np.percentile(light[mask], percent))
    return out if out.any() else mask


def _study(image: Arr, points: Arr, parts: Arr) -> _Head:
    """Measure a face."""
    lab = oklab(image).astype(float)
    light = lab[..., 0]
    tall = float(np.ptp(points[OVAL][:, 1]))
    part = parts.argmax(0)
    rows, columns = np.arange(_W)[:, None], np.arange(_W)[None]

    locks = (part == HAIR) | ((parts[HAIR] > 0.3) & (part == GROUND))
    over = rows < points[BROWS[0]][:, 1].min() * _W
    locks |= (part == OTHER) & (parts[HAIR] > 0.12) & over
    features = np.zeros((_W, _W), bool)
    for group in (*EYES, *BROWS, LIPS):
        features |= _wider(_area(points[group]), 25)
    bare = (part == SKIN) & ~features
    if bare.sum() < 0.002 * _W * _W:
        raise ValueError("too little of the face can be seen in this picture")

    skin = np.median(lab[_lighter(light, bare, 30)], 0)
    skin[1:] *= 1.1
    ink = np.array([0.24, *(skin[1:] * 0.25)])
    hair = ink.copy()
    if locks.any():
        core = cv2.erode(locks.astype(np.uint8), np.ones((int(0.05 * tall * _W) | 1,) * 2)) > 0
        core = core if core.sum() > 0.2 * locks.sum() else locks
        low = 10 if np.median(light[locks]) < 0.55 else 65
        hair = np.median(lab[_lighter(light, core, low)], 0)
        if hair[0] < skin[0] - 0.12:
            hair[0] += 0.15 * (hair[0] - skin[0])
        if hair[0] > 0.5:
            hair[1:] *= 1.25
    middle = points[4, 0] * _W
    left, right = light[bare & (columns < middle)], light[bare & (columns >= middle)]
    darker = len(left) > 0 and len(right) > 0 and left.mean() < right.mean()
    return _Head(
        lab,
        parts,
        part,
        points,
        tall,
        bare,
        locks,
        skin,
        shade=skin * [1, 1.05, 1.0] - [0.085, 0, 0],
        ink=ink,
        hair=hair,
        side=-1 if darker else 1,
    )


def _worn(h: _Head) -> Arr:
    """The clothes. The network at times takes shoulders for the ground; they are then
    whatever is joined to the clothes and unlike the ground beside the head."""
    q = h.points
    worn: Arr = h.part == CLOTHES
    wide = worn[int(0.93 * _W) :].any(0).sum() / _W
    if not worn.any() or wide >= 1.5 * abs(q[454, 0] - q[234, 0]):
        return worn
    y, x = np.arange(_W)[:, None] / _W, np.arange(_W)[None] / _W
    ground = h.part == GROUND
    beside = ground & (y < q[4, 1]) & (abs(x - q[4, 0]) < 1.1 * h.tall)
    if not beside.any():
        return worn
    far = np.linalg.norm((h.lab - h.tone(beside)) * [1, 1.5, 1.5], axis=-1) > 0.17
    unlike = cv2.GaussianBlur(far.astype(np.float32), (0, 0), 0.008 * _W) > 0.5
    number, _, _ = _pieces(worn | (ground & unlike & (y > q[152, 1] - 0.05 * h.tall)))
    out: Arr = np.isin(number, np.setdiff1d(np.unique(number[worn]), [0]))
    return out


def _dressed(h: _Head) -> list[Mass]:
    """The neck, the clothes, and at most a shirt and a tie."""
    q, tall = h.points, h.tall
    worn = _worn(h)
    body = _calm(worn | ((h.part == BODY) & ~worn), 0.012)
    cloth = _calm(worn, 0.012)
    number, area, _ = _pieces(cloth)
    if len(area) > 1:
        cloth = (area > 0.2 * area[1:].max())[number] & (number > 0)
    neck = _opened(body & ~cloth, 0.2 * tall)
    number, area, _ = _pieces(neck)
    if len(area) > 1:
        below = _area(_oval(q[152] + [0, 0.05 * tall], 0.3 * tall, 0.2 * tall))
        neck = np.isin(number, np.setdiff1d(np.unique(number[below]), [0]))
    cloth = np.maximum.accumulate(cloth, 0)
    throat = _area(_bar(q[152] - [0, 0.05 * tall], q[152] + [0, 0.2 * tall], 0.3 * tall))
    neck = _opened((neck | throat) & ~cloth, 0.16 * tall)

    out: list[Mass] = [(neck, h.shade)] if neck.any() else []
    seen = worn & cloth
    if seen.sum() < 100:
        return out
    pixels = cv2.bilateralFilter(h.lab.astype(np.float32), 9, 0.08, 9)[seen]
    close = np.abs(np.nonzero(seen)[1] / _W - q[152, 0]) < 0.42 * tall
    pick = np.random.default_rng(0).choice(len(pixels), min(len(pixels), 20000), replace=False)
    cv2.setRNGSeed(1)
    _, _, middle = cv2.kmeans(  # type: ignore[call-overload]
        (pixels * _CLOTH)[pick], 5, None, (3, 40, 1e-4), 4, cv2.KMEANS_PP_CENTERS
    )
    colors = middle / _CLOTH
    which = np.argmin((((pixels[:, None] - colors[None]) * _CLOTH) ** 2).sum(-1), 1)
    # A jacket is what covers the shoulders, not what lies nearest to the neck.
    outer = which[~close]
    main = int(np.bincount(outer if len(outer) > 0.15 * len(which) else which).argmax())
    coat = colors[main].astype(float)
    coat[0] = max(coat[0], 0.25)
    out.append((cloth, coat * [1, 1.25, 1.25]))

    # The grays are one shirt, if it is light enough to be one.
    vivid = np.hypot(*colors[:, 1:].T)
    gray = (vivid < 0.05) | (colors[:, 0] > 0.7) | ((colors[:, 0] > 0.55) & (vivid < 0.13))
    lightest = colors[gray, 0].max() if gray.any() else 0
    if lightest > max(coat[0] + 0.3, 0.74):
        shirt = gray & (colors[:, 0] > coat[0] + 0.15) & (np.arange(5) != main)
        which = np.where(shirt[which], 5, which)
        colors = np.vstack([colors, [lightest, 0, 0.004]])
        gray = np.append(gray, False)
    for k in np.argsort([-c[0] for c in colors]):
        apart = np.linalg.norm((colors[k] - colors[main]) * [1, 1.6, 1.6])
        if gray[k] or k == main or apart < 0.15:
            continue
        mask = np.zeros((_W, _W), bool)
        mask[seen] = (which == k) & close
        joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((31, 31)))
        mask = _calm(joined > 0, 0.008) & cloth
        number, _, at = _pieces(mask)
        low = at[:, 1] / _W > q[152, 1] + 0.05 * tall  # beside the jaw it is no shirt
        low[0] = False
        mask = low[number]
        if mask.sum() > 0.004 * _W * _W:
            strong = np.hypot(*colors[k][1:]) > 0.07
            out.append((mask, colors[k] * ([1, 1.25, 1.25] if strong else [1.05, 0.4, 0.4])))
    return out


def _is_curly(h: _Head, hair: Arr) -> bool:
    """Hair that stands high and whose strands run in no common direction."""
    rise = (h.points[10, 1] - np.nonzero(hair.any(1))[0].min() / _W) / h.tall
    calm = cv2.GaussianBlur(h.light.astype(np.float32), (0, 0), 2)
    across, down = cv2.Sobel(calm, cv2.CV_32F, 1, 0), cv2.Sobel(calm, cv2.CV_32F, 0, 1)
    weight = h.locks.astype(np.float32)
    xx, yy, xy = (
        cv2.GaussianBlur(m * weight, (0, 0), 0.02 * _W)
        for m in (across * across, down * down, across * down)
    )
    order = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1e-9)
    return bool(np.median(order[h.locks]) < 0.42 and rise > 0.38)


def _curls(h: _Head, hair: Arr, face: Arr) -> list[Arr]:
    """Eight equal discs along the edge of the hair."""
    q = h.points
    rims = cv2.findContours(
        (hair | face).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    rim = max(rims, key=len)[:, 0] / _W
    column, row = (rim * _W).astype(int).clip(0, _W - 1).T
    rim = rim[(rim[:, 1] < q[4, 1]) & hair[row, column]]
    if not len(rim):
        return []
    rim = rim[np.argsort(np.arctan2(*(rim - q[168]).T[::-1]))]
    angle = np.arctan2(rim[:, 1] - q[10, 1] - 0.05 * h.tall, rim[:, 0] - q[10, 0])
    out = []
    for want in np.radians(np.linspace(-172, -8, 8)):
        at = rim[np.argmin(abs(angle - want))]
        inward = (q[168] - at) / np.hypot(*(q[168] - at))
        out.append(_area(_oval(at + inward * 0.055 * h.tall, 0.09 * h.tall, 0.09 * h.tall)))
    return out


def _hair_tones(h: _Head, hair: Arr) -> list[Mass]:
    """Up to three tones, or two if the third would be a scrap."""
    lab = cv2.resize(h.lab.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(hair.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0
    if not mask.any():
        return []
    sigma = 0.05 * h.tall * SIZE
    level = _tones(lab, mask, 3, 0.08, sigma, 0.012)
    if np.bincount(level[mask]).min() <= 0.17 * mask.sum():
        level = _tones(lab, mask, 2, 0.08, sigma, 0.012)
    large = cv2.resize(level.astype(np.int16), (_W, _W), interpolation=cv2.INTER_NEAREST)
    usual = float(np.median(lab[mask][:, 0]))
    out = []
    for i in np.unique(level[mask]):
        color = np.median(lab[level == i], 0).astype(float) * [1, 1.12, 1.12]
        color[0] = usual + np.clip(color[0] - usual, -0.12, 0.14)
        out.append(((large == i) & hair, color))
    return out


def _facial_hair(h: _Head, face: Arr) -> list[Mass]:
    """A beard or a mustache. Shadow is dark too, so one sign alone is not enough: hair is dark
    in two places, or dark and rough."""
    q, tall, light = h.points, h.tall, h.light
    y = (np.arange(_W)[:, None] + 0.5) / _W
    lips = _wider(_area(q[LIPS]), 9)
    cheek = h.bare & (y > q[168, 1]) & (y < q[4, 1])
    if not cheek.any():
        return []
    calm = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 0.006 * _W)
    rough = cv2.GaussianBlur((light - calm).astype(np.float32) ** 2, (0, 0), 0.012 * _W)
    rough = np.sqrt(np.maximum(rough, 0))
    usual, smooth = np.median(light[cheek]), max(np.median(rough[cheek]), 1e-4)

    def signs(mask: Arr) -> tuple[float, float]:
        """How much darker than the cheeks, and how many times as rough."""
        if not mask.any():
            return 0.0, 0.0
        dark, coarse = usual - np.median(light[mask]), np.median(rough[mask]) / smooth
        return round(float(dark), 2), round(float(coarse), 2)

    low = _wider(face, int(0.12 * tall * _W) | 1) & ~lips
    low &= (y > q[2, 1] + 0.01 * tall) & (y < q[152, 1] + 0.13 * tall)
    low &= _wider(face, int(0.025 * tall * _W) | 1) | (y > q[152, 1] - 0.03 * tall)
    chin = signs(low & (y > q[17, 1]) & (y < q[152, 1]) & face)
    upper = _area(q[[98, 2, 327, 291, 0, 61]]) & ~lips
    lip = signs(upper)

    full = chin[0] > 0.11 and lip[0] > 0.18
    if full or (chin[0] > 0.2 and chin[1] > 1.05):
        start = q[2, 1] + (0.01 if full else 0.05) * tall
        beard = _calm(low & (calm < usual - 0.5 * chin[0]) & (y > start), 0.010, 0.008)
        if not beard.any():
            return []
        color = h.tone(beard)
        dark = color[0] if full else min(color[0], h.hair[0])
        return [(beard, np.array([dark, *(0.5 * (h.hair[1:] + color[1:]))]))]
    if lip[1] > 1.3 and (lip[0] > 0.2 or (abs(lip[0]) > 0.12 and chin[0] > 0.1)):
        a, b, top = q[61], q[291], q[2]
        outline = [
            top + [-0.04 * tall, 0.0],
            top + [0.04 * tall, 0.0],
            (top + b) / 2 + [0.08 * tall, 0],
            b + [0.07 * tall, 0.035 * tall],
            b + [-0.01 * tall, 0.01 * tall],
            q[0] + [0, 0.022 * tall],
            a + [0.01 * tall, 0.01 * tall],
            a + [-0.07 * tall, 0.035 * tall],
            (top + a) / 2 + [-0.08 * tall, 0],
        ]
        color = 0.5 * (h.tone(upper) + h.hair)
        if abs(color[0] - h.skin[0]) <= 0.1:
            color[0] += 0.12 if h.hair[0] > h.skin[0] else -0.12
        return [(_area(_curve(np.array(outline))), color)]
    return []


def _head(h: _Head) -> tuple[list[Mass], list[_Mark]]:
    """Face, hair and beard, from the back to the front, and what makes their outline."""
    q = h.points
    hair = _calm(h.locks, 0.018)
    if hair.sum() <= 0.8 * h.locks.sum():  # thin hair needs a lighter hand
        hair = _calm(h.locks, 0.006, 0.0012)
    face = _area(_curve(q[OVAL][::3]))
    face |= _calm(h.part == SKIN, 0.012) & (np.arange(_W)[:, None] < q[152, 1] * _W)
    number, _, _ = _pieces(hair | _wider(face, 9))
    column, row = (q[4] * _W).astype(int).clip(0, _W - 1)
    hair &= number == number[row, column]

    # The shade runs down the dark side of the face, from the temple to the chin.
    edge = q[454, 0] if h.side > 0 else q[234, 0]
    far = edge + h.side * 0.5
    turns = ((10, 0.95), (168, 0.72), (4, 0.70), (14, 0.55), (152, 0.25))
    cut = _curve(np.array([[q[4, 0] + (edge - q[4, 0]) * k, q[i, 1]] for i, k in turns]))[:97]
    shaded = _area(np.vstack([cut, [[far, q[152, 1] + 0.1], [far, q[10, 1]]]])) & face

    masses = [(hair, h.hair), (face, h.skin), (shaded, h.shade), (hair, h.hair)]
    marks = []
    if hair.any():
        if _is_curly(h, hair):
            marks.append(_Mark(9, _curls(h, hair, face), h.hair, _DISC))
        else:
            masses += _hair_tones(h, hair)
    masses += _facial_hair(h, face)
    # A hat, a cap or a scarf. The network has no name for it but "something else".
    over = np.arange(_W)[:, None] < min(q[group][:, 1].min() for group in BROWS) * _W
    hat = _calm((h.part == OTHER) & over & ~h.locks, 0.012, 0.1 * h.tall**2)
    if hat.any():
        masses.append((hat, h.tone(hat) * [1, 1.12, 1.12]))
    elif hair.sum() < 0.01 * _W * _W:  # a bald head is round
        top = np.nonzero(face.any(1))[0].min() / _W
        brow = min(q[group][:, 1].min() for group in BROWS)
        row = int(np.clip((0.45 * top + 0.55 * brow) * _W, 0, _W - 1))
        across = np.nonzero(face[row])[0] / _W
        if len(across) and brow > top:
            wide = (across.max() - across.min()) / 2 * 1.02
            middle = np.array([(across.max() + across.min()) / 2, brow])
            marks.append(_Mark(8, [_area(_oval(middle, wide, brow - top))], h.skin, _DISC))
    return masses, marks


def _nose(h: _Head) -> _Mark:
    """One wedge, on the dark side and under the tip."""
    q, tall, side = h.points, h.tall, h.side
    near, far = (q[294], q[64]) if side > 0 else (q[64], q[294])
    outline = [
        q[195],
        q[4] + [side * 0.01 * tall, -0.02 * tall],
        far + [0, 0.02 * tall],
        q[2] + [0, 0.012 * tall],
        near + [side * 0.012 * tall, 0.012 * tall],
        (q[195] + near) / 2 + [side * 0.005 * tall, 0],
    ]
    return _Mark(5, [_area(_curve(np.array(outline)))], h.shade - [0.03, 0, 0], POOL)


def _glasses(h: _Head) -> list[_Mark]:
    """Two equal rims and a bridge, sized by what is seen of the frame. Something in front of one
    eye only is a strand of hair or a hand."""
    q, tall = h.points, h.tall
    eyes = [q[group].mean(0) for group in EYES]
    near = _area(_oval((eyes[0] + eyes[1]) / 2, 0.55 * tall, 0.2 * tall))
    frame = (h.parts[OTHER] > 0.25) & near
    left = np.arange(_W)[None] + 0.5 < q[168, 0] * _W
    halves = (frame & left).sum(), (frame & ~left).sum()
    gap = abs(eyes[1][0] - eyes[0][0])
    seen = frame.sum() > 0.02 * near.sum() and min(halves) > 0.3 * max(halves)
    if not seen or gap < 0.1 * tall:
        return []
    ys = np.nonzero(frame)[0]
    high = (np.percentile(ys, 97) - np.percentile(ys, 3)) / 2 / _W
    high = float(np.clip(high, 0.42 * gap, 0.5 * gap))
    wide = min(1.1 * high, 0.47 * gap)
    corners = []
    for group, eye in zip(EYES, eyes, strict=True):  # each lens from its own part of the frame
        reach = np.ptp(q[group][:, 0])
        around = np.array([[-1.05, -0.9], [1.05, -0.9], [1.05, 1.1], [-1.05, 1.1]])
        at = np.array(np.nonzero(frame & _area(eye + reach * around)))[::-1]
        if at.shape[1] > 200:
            corners.append(np.percentile(at, [3, 97], axis=1) / _W)
        else:
            corners.append(np.array([eye - [wide, high * 0.8], eye + [wide, high]]))
    half = np.mean([(b - a) / 2 for a, b in corners], 0)
    wide = float(np.clip(half[0], 0.34 * gap, 0.47 * gap))
    high = float(np.clip(half[1], 0.24 * gap, 0.47 * gap))
    lens = [(a + b) / 2 for a, b in corners]
    rim, turn = 0.036 * tall, float(np.arctan2(*(eyes[1] - eyes[0])[::-1]))
    square = high < 0.8 * wide
    power = 0.6 if square else 0.8

    def both(grow: float) -> list[Arr]:
        return [_area(_oval(at, wide + grow, high + grow, turn, power)) for at in lens]

    color = h.tone(frame)
    color[0] = min(color[0], 0.32)
    step = (eyes[1] - eyes[0]) / gap * wide * 0.8
    return [
        _Mark(7, [_area(_bar(lens[0] + step, lens[1] - step, rim))], color, POOL),
        _Mark(7, both(rim / 2), color, POOL),
        _Mark(7, both(-rim / 2), h.skin, POOL),
    ]


def _eyes(h: _Head, glasses: bool) -> list[_Mark]:
    whites, irises, lids = [], [], []
    for group, iris in zip(EYES, IRISES, strict=True):
        eye = h.points[group]
        across, high = np.ptp(eye, 0)
        if across < 0.06 * h.tall:  # it is turned out of sight
            continue
        eye = _grown(eye, 1.35, max(1.4, 0.05 * h.tall / max(high, 1e-6)))
        middle, rim = h.points[iris[0]], h.points[iris[1:]]
        size = min(1.05 * np.hypot(*(rim - middle).T).mean(), 0.5 * np.ptp(eye[:, 1]))
        size = max(size, 0.022 * h.tall)
        whites.append(_area(eye))
        irises.append(_area(_oval(middle, size, size)))
        lid = _line(eye[:9], 0.02 * h.tall).astype(np.uint8)
        lids.append(cv2.resize(lid, (_W, _W), interpolation=cv2.INTER_NEAREST) > 0)
    out = [
        _Mark(4, whites, np.array([0.92, *(h.shade[1:] * 0.12)]), POOL),
        _Mark(_PUPILS, irises, np.array([0.17, 0, 0]), _DISC),
    ]
    return out if glasses else [*out, _Mark(6, lids, h.ink, POOL)]


def _brows(h: _Head, hair: Arr) -> _Mark:
    """The brows as they are. Only brows far lower than usual, a scowl, are drawn as bars, a
    little lower and steeper still."""
    q, tall = h.points, h.tall
    lift = (abs(q[105, 1] - q[159, 1]) + abs(q[334, 1] - q[386, 1])) / 2
    lift = float(np.log(max(lift / abs(q[10, 1] - q[152, 1]), 1e-6) / _BROW))
    eyes = q[263] - q[33]
    level = np.arctan2(eyes[1], eyes[0])
    masks = []
    for group in BROWS:
        brow = q[group]
        if lift > -0.2:
            masks.append(_area(_grown(brow, 1.08, 1.25)) & ~hair)
            continue
        middle = brow.mean(0)
        first = bool(middle[0] < q[168, 0])  # the one on the left of the picture
        along = brow[np.argmax(brow[:, 0])] - brow[np.argmin(brow[:, 0])]
        angle = np.arctan2(along[1], along[0])
        odd = angle - level - (-0.1 if first else 0.1)
        steep = angle + np.sign(odd) * np.clip(0.6 * (abs(odd) - 0.15), 0, 0.2)

        def spin(t: float) -> Arr:
            return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])

        flat = (brow - middle) @ spin(angle).T
        x = np.linspace(flat[:, 0].min(), flat[:, 0].max(), 5)
        y = np.polyval(np.polyfit(flat[:, 0], flat[:, 1], 2) * [0.6, 1, 1], x)
        thick = np.array([0.45, 0.8, 1, 1, 0.8] if first else [0.8, 1, 1, 0.8, 0.45])
        thick = 0.05 * tall * 1.4 * thick / 2
        ring = np.vstack([np.stack([x, y - thick], -1), np.stack([x, y + thick], -1)[::-1]])
        middle = middle - [0, max(0.5 * lift, -0.25) * 0.12 * tall]
        masks.append(_area(_curve(ring @ spin(steep) + middle)))
    colors = []
    for mask in masks:
        if mask.sum() > 300:
            light = h.light[mask]
            colors.append(np.median(h.lab[mask][light <= np.percentile(light, 45)], 0))
    color = np.mean(colors, 0) if colors else h.ink.copy()
    color[0] = min(color[0], h.skin[0] - 0.24)
    return _Mark(3, masks, color, POOL)


def _mouth(h: _Head) -> list[_Mark]:
    """Lips, and in an open mouth the teeth as one band, not one by one."""
    q, tall = h.points, h.tall
    lips, mouth = q[LIPS], q[MOUTH]
    red = h.skin.copy()
    if _area(lips).any():
        red = h.tone(_area(lips)) * [1, 1.2, 1.2]
    red[0] = min(red[0], h.skin[0] - 0.12)
    white = np.array([0.95, 0, 0.01])
    if q[14, 1] - q[13, 1] > 0.03 * tall and _area(mouth).any():
        middle = mouth.mean(0)
        inner = _area(_curve(middle + (mouth[::2] - middle) * [1.05, 1.15]))
        lit = h.light[_area(mouth)] > 0.62 * h.skin[0] + 0.14
        out = [_Mark(6, [_area(_curve(lips[::2]))], red, POOL)]
        if lit.mean() > 0.3:
            return [*out, _Mark(2, [inner], white, POOL)]
        return [*out, _Mark(2, [inner], np.array([0.2, 0.03, 0.01]), POOL), _teeth(q, inner, white)]
    a, b, low = q[61], q[291], q[17]
    lower = [
        a + [0.03 * tall, 0.0],
        (q[13] + q[14]) / 2,
        b - [0.03 * tall, 0.0],
        low + [0.08 * tall, -0.01 * tall],
        low + [0, 0.005 * tall],
        low - [0.08 * tall, 0.01 * tall],
    ]
    line = (q[[61, 81, 13, 311, 291]] + q[[61, 178, 14, 402, 291]]) / 2
    more = 0.15 * (line[[0, 4], 1].mean() - line[2, 1])  # a smile or a frown, a little more so
    line[[0, 4], 1] += np.clip(more, -0.01 * tall, 0.01 * tall)
    half = 0.018 * tall * np.array([0.5, 1, 1, 1, 0.5])[:, None] * [0, 1]
    return [
        _Mark(6, [_area(_curve(np.array(lower)))], red, POOL),
        _Mark(2, [_area(_curve(np.vstack([line - half, (line + half)[::-1]])))], h.ink, POOL),
    ]


def _teeth(q: Arr, inner: Arr, white: Arr) -> _Mark:
    band = np.arange(_W)[:, None] < (q[13, 1] + 0.62 * (q[14, 1] - q[13, 1])) * _W
    return _Mark(7, [inner & band], white, POOL)


def _gaps(labels: Arr, q: Arr, tall: float) -> Arr:
    """Ground that shows through between chin, neck and clothes, or is shut in by a head."""

    def shut(width: float, pad: int) -> Arr:
        padded = cv2.copyMakeBorder(
            (labels > 0).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE
        )
        disc = ellipse(int(width * tall * SIZE) | 1)
        closed: Arr = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disc)[pad:-pad, pad:-pad] > 0
        return closed

    y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / SIZE
    ground, aside = labels == 0, abs(x - q[152, 0])
    out: Arr = shut(0.12, 40) & ground & (y > q[14, 1]) & (aside < 0.8 * tall)
    out |= shut(0.4, 90) & ground & (y > q[17, 1]) & (aside < 0.75 * tall)
    number, _, _ = _pieces(ground)
    rim = np.unique(np.r_[number[0], number[:, 0], number[:, -1]])
    out |= ground & ~np.isin(number, rim)
    return out


def _touches(h: _Head, seen: Arr, irises: list[Arr]) -> list[tuple[Arr, Arr]]:
    """Small lights and a shadow, for layers that are left over: a pose and an Oklab color.

    `seen` is the finished sheet, in Oklab. A light on skin is left out where hair, a beard or
    anything else lies over the skin.
    """
    q, tall = h.points, h.tall
    out = []

    def add(at: Arr, wide: float, high: float, color: Arr) -> None:
        # Only what a player can set: tenths of a grid cell.
        x, y = np.round(at, 2)
        size = np.maximum(np.round(np.array([wide, high]) * 200) / 200, 0.005)
        if 0 < x < 1 and 0 < y < 1:
            out.append((np.array([x, y, *size, 0, 0]), color))

    def on_skin(at: Arr, wide: float, high: float, color: Arr) -> None:
        column, row = (at * SIZE).astype(int).clip(0, SIZE - 1)
        gaps = np.linalg.norm(np.array([h.skin, h.shade]) - seen[row, column], axis=-1)
        if gaps.min() < 0.045:  # colors closer than 0.035 share one on the sheet
            add(at, wide * tall, high * tall, color)

    on_skin(q[18] + [0, 0.012 * tall], 0.075, 0.018, h.shade)
    for x, y, wide, *_ in irises:
        add(np.array([x + 0.5 * wide, y - 0.5 * wide]), 0.005, 0.005, np.array([0.97, 0, 0]))
    for at, wide, high, light in (
        (q[10] + [0, 0.1 * tall], 0.1, 0.025, 0.02),
        (q[195], 0.012, 0.05, 0.025),
        (q[199], 0.05, 0.018, 0.02),
        (q[10] + [0, 0.17 * tall], 0.07, 0.018, 0.03),
        (q[4], 0.018, 0.012, 0.03),
        (q[205], 0.04, 0.03, 0.015),
        (q[425], 0.04, 0.03, 0.015),
        (q[151], 0.03, 0.015, 0.04),
        (q[50], 0.03, 0.02, 0.02),
        (q[280], 0.03, 0.02, 0.02),
        (q[108], 0.03, 0.015, 0.025),
        (q[337], 0.03, 0.015, 0.025),
    ):
        on_skin(at, wide, high, h.skin + [light, 0, 0])
    return out


def cartoon_sheet(image: Arr, face: Face, parts: Arr, layers: int = 32, colors: int = 0) -> Sheet:
    """A sheet from a square uint8 photograph, its face, and what `name_parts` says of it.

    Up to three quarters of `layers` go to the features. `colors` limits the colors, ground
    included.
    """
    if image.shape[0] != _W:
        way = cv2.INTER_AREA if image.shape[0] > _W else cv2.INTER_LINEAR
        image = cv2.resize(image, (_W, _W), interpolation=way)
    if parts.shape[1] != _W:
        parts = np.stack([cv2.resize(p, (_W, _W), interpolation=cv2.INTER_LINEAR) for p in parts])
    h = _study(image, face.points, parts)
    head, wants = _head(h)
    hair = head[0][0]
    glasses = _glasses(h)
    wants += [_nose(h), *glasses, *_eyes(h, bool(glasses)), _brows(h, hair), *_mouth(h)]
    masses = [*_dressed(h), *head]

    # The plain ground that is least like anything in front of it.
    page = _Page(_ground([color for _, color in masses]))
    for mask, color in masses:
        page.paint(_shrunk(mask), color)
    gap = _gaps(page.labels, h.points, h.tall)
    if gap.any():
        page.labels = np.where(gap, fill(page.labels, page.labels > 0), page.labels).astype(
            np.uint8
        )
    under = page.labels.copy()

    for want in wants:  # specks are left out, but an eye is nothing without its pupil
        least = 0 if want.rank == _PUPILS else 300
        small = [_shrunk(m) for m in want.masks if m.sum() > least]
        want.masks = [m for m in small if m.any()]
    room, ranks = layers * 3 // 4, set()
    for rank in sorted({want.rank for want in wants}):
        room -= sum(len(want.masks) for want in wants if want.rank == rank)
        if room < 0:
            break
        ranks.add(rank)
    marks: list[tuple[int, Arr, int]] = []
    irises: list[Arr] = []
    for want in wants:
        if not want.masks or want.rank not in ranks:
            continue
        shape, poses, _ = fit(want.masks, want.shapes)
        irises += poses if want.rank == _PUPILS else []
        for pose in poses:
            seen = coverage(shape, pose, SIZE) > 0
            page.paint(seen, want.color)
            marks.append((shape, pose, int(np.bincount(page.labels[seen]).argmax())))

    labels, palette = page.labels, np.array(page.colors)
    palette[:, 0] = palette[:, 0].clip(0.05, 0.97)
    ground = under == 0
    if colors:
        use = _fewer(labels, palette, colors)
        labels, under = use[labels], use[under]
        marks = [(s, p, int(use[c])) for s, p, c in marks]
    focus = np.ones((SIZE, SIZE), np.float32)
    focus[_shrunk(np.any([mask for mask, _ in head], 0))] = 1.6
    touches = [] if colors else _touches(h, palette[labels], irises)
    return Sheet(
        labels,
        unoklab(palette),
        cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
        ground=ground,
        focus=focus,
        marks=tuple(marks),
        under=under,
        touches=tuple((pose, unoklab(color[None])[0]) for pose, color in touches),
    ).with_labels(labels)


def _ground(colors: list[Arr]) -> Arr:
    gaps = (_GROUNDS[:, None] - np.array(colors)[None]) * [1, 1.5, 1.5]
    out: Arr = _GROUNDS[np.linalg.norm(gaps, axis=-1).min(1).argmax()]
    return out


__all__ = ["cartoon_sheet"]
