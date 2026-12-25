"""Find the line a subject mirrors about, and make a nearly mirrored sheet exactly so."""

from dataclasses import replace

import cv2
import numpy as np

from .color import oklab
from .sheet import Arr, Sheet, ellipse, soften


def find_axis(sheet: Sheet, need: float = 0.86) -> float | None:
    """The x of the line the whole sheet mirrors about, in canvas widths, or None."""
    labels = sheet.labels[::2, ::2]
    size = labels.shape[0]
    rim = np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]
    ground = np.bincount(rim).argmax()
    x = np.arange(size)
    best, axis = 0.0, None
    for twice in range(int(size * 0.8), int(size * 1.2) + 1):
        other = twice - 1 - x
        on = (other >= 0) & (other < size)
        a, b = labels[:, x[on]], labels[:, other[on]]
        subject = (a != ground) | (b != ground)
        lost = (labels[:, ~on] != ground).sum()
        score = ((a == b) & subject).sum() / max(subject.sum() + 2 * lost, 1)
        if score > best:
            best, axis = float(score), twice / 2 / size
    return axis if best >= need else None


def even_out(sheet: Sheet, least: float = 0.0035, keep: Arr | None = None) -> Sheet:
    """Make a nearly mirrored sheet exact, but keep what is lopsided on purpose.

    Differences thinner than a few pixels are drawing error. A solid one, such as the bent
    tip of a hat, stays, and so does a small one within `keep`.
    """
    axis = find_axis(sheet)
    if axis is None:
        return sheet
    labels = sheet.labels
    size = labels.shape[0]
    x = np.arange(size)
    other = np.round(2 * axis * size - 1 - x).astype(int)
    other = np.where((other >= 0) & (other < size), np.clip(other, 0, size - 1), x)
    color, source = oklab(sheet.palette), oklab(sheet.source)
    halves = []
    for left in (True, False):
        half = labels[:, np.where((x < axis * size) == left, x, other)]
        halves.append((float(((color[half] - source) ** 2).sum()), half))
    out = min(halves, key=lambda h: h[0])[1]

    differs = (labels != labels[:, other]).astype(np.uint8)
    n, part, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(differs, cv2.MORPH_OPEN, ellipse(9))
    )
    solid = np.isin(part, [i for i in range(1, n) if stats[i, 4] > least * size * size])
    if keep is not None:
        solid |= (part > 0) & keep
    if solid.any():
        wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        near = cv2.dilate(solid.astype(np.uint8), wide) > 0
        out = np.where(near | near[:, other], labels, out)
    return replace(sheet.with_labels(out), axis=axis, lopsided=bool(solid.any()))


def matched(sheet: Sheet) -> Sheet:
    """Both halves the same about the middle, whatever it takes: the half nearer the picture."""
    size = len(sheet.labels)
    color, source = oklab(sheet.palette), oklab(sheet.source)
    x = np.arange(size)
    halves = [np.minimum(x, size - 1 - x), np.maximum(x, size - 1 - x)]
    best = min(halves, key=lambda h: float(((color[sheet.labels[:, h]] - source) ** 2).sum()))
    ground = None if sheet.ground is None else sheet.ground[:, best]
    return replace(sheet.with_labels(sheet.labels[:, best]), axis=0.5, ground=ground)


def center(sheet: Sheet) -> Sheet:
    """Slide a mirrored subject onto the canvas's center line, the strongest line in the editor."""
    if sheet.axis is None:
        return sheet
    size = sheet.labels.shape[0]
    axis = 0.5 if abs(sheet.axis - 0.5) < 0.08 else round(sheet.axis * 100) / 100
    shift = round((axis - sheet.axis) * size)
    index = np.clip(np.arange(size) - shift, 0, size - 1)

    def moved(a: Arr | None) -> Arr | None:
        return None if a is None else a[:, index]

    return replace(
        sheet,
        labels=sheet.labels[:, index],
        source=sheet.source[:, index],
        ground=moved(sheet.ground),
        focus=moved(sheet.focus),
        axis=axis,
    )


def _local_tone(light: Arr, mask: Arr) -> Arr:
    """Light and dark compared with what is near, so light from one side does not count."""
    size = light.shape[0]
    wide = size * 0.05
    weight = np.maximum(soften(mask, wide), 1e-3)
    tone = soften((light - soften(light * mask, wide) / weight) * mask, size * 0.005)
    spread = np.sqrt(soften(tone * tone, wide) / weight)
    return np.asarray(tone / (spread + 0.03) * mask)


def _alike(tone: Arr, twin: Arr) -> float:
    return float((tone * twin).sum() / np.sqrt((tone**2).sum() * (twin**2).sum() + 1e-9))


def _overlap(mask: Arr, twin: Arr) -> float:
    return float(np.minimum(mask, twin).sum() / np.maximum(mask, twin).sum())


def _best_column(tone: Arr, mask: Arr) -> tuple[float, float]:
    """(how well the subject mirrors, the column it mirrors about, as a share of the width)."""
    quarter = tone.shape[0] // 4
    tone, mask = (
        cv2.resize(a, (quarter, quarter), interpolation=cv2.INTER_AREA) for a in (tone, mask)
    )
    x = np.arange(quarter)
    middle = float((mask.sum(0) * x).sum() / mask.sum())
    best = (-1.0, 0.5)
    for twice in range(int(2 * middle) - quarter // 4, int(2 * middle) + quarter // 4 + 1):
        other = twice - x
        on = (other >= 0) & (other < quarter)
        if not mask[:, on].any():
            continue
        score = 0.4 * _overlap(mask[:, on], mask[:, other[on]])
        score += 0.6 * max(0.0, _alike(tone[:, on], tone[:, other[on]]))
        score -= 0.5 * float(mask[:, ~on].sum() / mask.sum())
        best = max(best, (score, (twice + 1) / 2 / quarter))
    return best


def face_front(light: Arr, inside: Arr, *, sure: bool = False) -> Arr | None:
    """Where to read a nearly frontal subject from, so that it mirrors about the middle.

    Finds the tilt and the line of symmetry, then lets the two halves slide a little until
    they meet, which undoes a slightly turned head. The result is an (n, n, 2) map of source
    pixels for `cv2.remap`, or None if the subject does not mirror. `sure` skips that question.
    """
    size = light.shape[0]
    mask = inside.astype(np.float32)
    tone = _local_tone(light.astype(np.float32), mask)
    ys, xs = np.nonzero(inside)
    pivot = (float(xs.mean()), float(ys.mean()))

    def turned(a: Arr, move: Arr, border: int) -> Arr:
        out: Arr = cv2.warpAffine(a, move, (size, size), flags=cv2.INTER_LINEAR, borderMode=border)
        return out

    best, found = -np.inf, (0.0, 0.5)
    for angle in range(-18, 19, 2):
        move = cv2.getRotationMatrix2D(pivot, angle, 1)
        score, column = _best_column(
            turned(tone, move, cv2.BORDER_CONSTANT), turned(mask, move, cv2.BORDER_REPLICATE)
        )
        if score - 0.002 * abs(angle) > best:
            best, found = score - 0.002 * abs(angle), (angle, column)
    move = cv2.getRotationMatrix2D(pivot, found[0], 1)
    move[0, 2] += size * (0.5 - found[1])
    tone, mask = turned(tone, move, cv2.BORDER_CONSTANT), turned(mask, move, cv2.BORDER_REPLICATE)

    # Meet half way: each pixel is read from half its distance to its twin.
    picture = np.clip((tone + 1.5 * (mask - 0.5)) * 50 + 128, 0, 255).astype(np.uint8)
    flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(2)
    flow.setPatchSize(16)
    flow.setPatchStride(4)
    flow.setVariationalRefinementAlpha(60)
    slide = flow.calc(picture, np.ascontiguousarray(picture[:, ::-1]), None)  # type: ignore[call-overload]
    slide = soften(slide, size * 0.03) / -2
    y, x = np.mgrid[:size, :size].astype(np.float32)
    read = np.stack([x, y], -1) + slide

    if not sure:
        tone, mask = (cv2.remap(a, read, None, cv2.INTER_LINEAR) for a in (tone, mask))  # type: ignore[call-overload]
        alike, overlap = _alike(tone, tone[:, ::-1]), _overlap(mask, mask[:, ::-1])
        moved = float(np.percentile(np.hypot(*np.moveaxis(slide, -1, 0))[mask > 0.5], 90)) / size
        good = alike - 4 * moved + 0.3 * (overlap - 0.8)
        if good < 0.535 and not (overlap > 0.95 and alike > 0.45):
            return None
    back = cv2.invertAffineTransform(move)
    return np.asarray(read @ back[:, :2].T + back[:, 2], np.float32)


def average_halves(lab: Arr, inside: Arr, axis: float) -> tuple[Arr, Arr]:
    """The subject averaged with its mirror image, which removes light from one side."""
    size = inside.shape[0]
    other = np.round(2 * axis - 1 - np.arange(size)).astype(int)
    on = (other >= 0) & (other < size)
    other = np.clip(other, 0, size - 1)
    twin, twin_inside = lab[:, other], inside[:, other] & on
    out = lab.copy()
    both = inside & twin_inside
    out[both] = (lab[both] + twin[both]) / 2
    share = (inside.astype(np.float32) + np.where(on, inside[:, other], inside)) / 2
    new = cv2.GaussianBlur(share, (0, 0), 3) > 0.55
    only_twin = new & ~inside & twin_inside
    out[only_twin] = twin[only_twin]
    return out, new
