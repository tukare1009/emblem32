"""A sheet from a photograph: the subject in a few tones, like a stencil, on a plain ground."""

import math

import cv2
import numpy as np
from numba import njit, prange

from .budget import MARKED, thin_out
from .color import distance, oklab, unoklab
from .mirror import average_halves, face_front
from .sheet import SIZE, Arr, Sheet, feature_map, find_eyes, nearest, regions_of, soften

_CHROMA = np.array([1, 1.6, 1.6], np.float32)


@njit(parallel=True, fastmath=True, cache=True)
def _joint(image: Arr, guide: Arr, reach: int, sigma: float, tone: float) -> Arr:
    """Average each pixel with those nearby that look like it in `guide`."""
    h, w, _ = image.shape
    out = np.empty_like(image)
    a, b = -0.5 / sigma**2, -0.5 / tone**2
    for y in prange(h):
        for x in range(w):
            s0 = s1 = s2 = total = 0.0
            for j in range(max(0, y - reach), min(h, y + reach + 1)):
                for i in range(max(0, x - reach), min(w, x + reach + 1)):
                    d = (guide[j, i, 0] - guide[y, x, 0]) ** 2
                    d += 2.2 * (guide[j, i, 1] - guide[y, x, 1]) ** 2
                    d += 2.2 * (guide[j, i, 2] - guide[y, x, 2]) ** 2
                    k = math.exp(a * ((j - y) ** 2 + (i - x) ** 2) + b * d)
                    s0 += k * image[j, i, 0]
                    s1 += k * image[j, i, 1]
                    s2 += k * image[j, i, 2]
                    total += k
            out[y, x, 0] = s0 / total
            out[y, x, 1] = s1 / total
            out[y, x, 2] = s2 / total
    return out


def remove_texture(lab: Arr, size: float, rounds: int = 4) -> Arr:
    """Remove detail smaller than `size` pixels and keep larger edges sharp.

    Rolling guidance (Zhang and others, 2014).
    """
    lab = lab.astype(np.float32)
    guide: Arr = cv2.GaussianBlur(lab, (0, 0), size)
    for _ in range(rounds):
        guide = _joint(lab, guide, round(size * 2.2), size, 0.07)
    return guide


def _read(image: Arr, where: Arr) -> Arr:
    out: Arr = cv2.remap(image, where, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # type: ignore[call-overload]
    return out


def straightened(image: Arr, subject: Arr, focus: Arr | None) -> tuple[Arr, Arr, Arr | None]:
    """The picture, its subject and the marks, turned and moved so that the subject mirrors
    about the middle as well as it can."""
    size = (SIZE, SIZE)
    light = oklab(cv2.resize(image, size, interpolation=cv2.INTER_AREA)).astype(np.float32)[..., 0]
    inside = cv2.resize(subject.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    read = face_front(light, inside > 0.5, sure=True)
    assert read is not None  # it does not refuse when sure
    fine = cv2.resize(read, image.shape[1::-1]) * (image.shape[0] / SIZE)
    if focus is not None:
        focus = _read(focus.astype(np.float32), read)
        focus = np.maximum(focus, focus[:, ::-1])
    return _read(image, fine), _read(inside, read) > 0.5, focus


def _drop_specks(labels: Arr, lab: Arr, inside: Arr, least: float, keep: Arr | None) -> Arr:
    """Drop small regions unless they stand out strongly or lie within `keep`."""
    for _ in range(6):
        part = regions_of(labels)
        count = np.bincount(part.ravel())
        dropped = False
        for b in np.argsort(count):
            share = count[b] / labels.size
            if share >= least * 2.5:
                break
            m = part == b
            if not (m & inside).any():
                continue
            if keep is not None and 2 * (m & keep).sum() > count[b] > 12:
                continue
            ring = (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~m
            step = float(distance(np.median(lab[m], 0), np.median(lab[ring], 0)))
            if share < least * np.clip(2.5 - step * 9, 0.35, 2.5):
                labels[m] = np.bincount(labels[ring]).argmax()
                dropped = True
        if not dropped:
            break
    return labels


def _round_off(labels: Arr, inside: Arr, detail: Arr) -> Arr:
    """Even out the wandering borders of large tones, so that a few shapes can draw them.

    Where `detail` is 1 the borders stay as they are.
    """
    keep = np.clip(detail, 0, 1)
    votes = []
    for k in range(int(labels.max()) + 1):
        there = ((labels == k) & inside).astype(np.float32)
        votes.append((1 - keep) * soften(there, 6) + (0.05 + keep) * soften(there, 1.2))
    out: Arr = np.where(inside, np.stack(votes).argmax(0), labels).astype(np.uint8)
    return out


def _ground_color(ground: Arr, colors: Arr, share: Arr, need: float = 0.24) -> Arr:
    """The ground's own hue, at the lightness where every part along the outline shows.

    `share` is how much of the outline each of `colors` holds.
    """
    best, best_score = ground, -np.inf
    for light in np.linspace(0.12, 0.95, 84):
        color = np.array([light, *(ground[1:] * 1.1)])
        shows = np.minimum(distance(colors, color) / need, 1)
        score = (share * shows).sum() + 0.6 * shows[share > 0.06].min(initial=1)
        score -= 0.8 * abs(light - ground[0])
        if score > best_score:
            best, best_score = color, score
    return best


def photo_sheet(
    image: Arr,
    subject: Arr,
    *,
    tones: int = 4,
    most: int | None = None,
    budget: float = 20,
    focus: Arr | None = None,
    mirror: bool | None = None,
    calm: bool = False,
) -> Sheet:
    """A sheet from a square uint8 photograph and a mask of its subject.

    `tones` is the number of colors in the subject; the ground has one more, and very dark
    eyes and marked spots may each add another unless `most` forbids it. `focus` is a
    (SIZE, SIZE) map, 1 where nothing is asked for and more where detail matters. `mirror`
    makes the two halves match; None does so for a subject seen from the front. `calm` asks
    for broader patches and less contrast within them.
    """
    size = (SIZE, SIZE)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    raw = oklab(small).astype(np.float32)
    inside = cv2.resize(subject.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    read = None
    if mirror is not False:
        read = face_front(raw[..., 0], inside, sure=bool(mirror))
    axis = None if read is None else SIZE / 2
    if read is not None:
        fine = cv2.resize(read, image.shape[1::-1]) * (image.shape[0] / SIZE)
        small = cv2.resize(_read(image, fine), size, interpolation=cv2.INTER_AREA)
        raw = oklab(small).astype(np.float32)
        inside = _read(inside.astype(np.float32), read) > 0.5
        if focus is not None:
            focus = _read(focus.astype(np.float32), read)
            focus = np.maximum(focus, focus[:, ::-1])
    asked = focus
    keep = None if focus is None else focus > MARKED
    if axis is not None:
        raw, inside = average_halves(raw, inside, axis)
        eyes = find_eyes(raw[nearest(inside)][..., 0], inside)
        focus = eyes if focus is None else np.maximum(focus, eyes)
    # Spread the subject outwards first, so its outline is not blurred into the ground.
    lab = remove_texture(raw[nearest(inside)], 3.2)
    if keep is not None:
        lab[keep] = remove_texture(raw[nearest(inside)], 1.2, 2)[keep]

    # Stretch the subject's own lightness, and raise contrast at the size of a feature: an
    # eye is darker than the face around it, not than the picture.
    light, weight = lab[..., 0], inside.astype(np.float32)
    sigma = SIZE * 0.045
    around = soften(light * weight, sigma) / np.maximum(soften(weight, sigma), 1e-3)
    low, high = np.percentile(light[inside], (2, 98))
    gain = np.clip(high - low, 0.58, 0.8) / max(high - low, 0.05)
    middle = np.clip((low + high) / 2, 0.42, 0.62)
    local = 0.5 if calm else 0.9
    stretched = (
        (light - (low + high) / 2) * gain + middle + local * min(gain, 1.6) * (light - around)
    )
    lab[..., 0] = np.clip(stretched, 0.08, 0.97)
    lab = np.stack([soften(lab[..., i], 1.2) for i in range(3)], -1)

    features = feature_map(raw[nearest(inside)][..., 0], inside)
    if focus is not None:
        features = np.minimum(features + (focus - 1) / 3, 1.5)
    light = lab[..., 0]
    lab[..., 0] = np.clip(light + 0.5 * features * (light - soften(light, SIZE * 0.03)), 0.06, 0.98)

    cv2.setRNGSeed(3)
    points = lab[inside] * _CHROMA
    step = max(1, len(points) // 20000)
    _, _, centers = cv2.kmeans(  # type: ignore[call-overload]
        points[::step], tones, None, (3, 60, 1e-4), 6, cv2.KMEANS_PP_CENTERS
    )
    if focus is not None:
        # Eyes are read by their darks. If the darkest tone is a broad patch that is not very
        # dark, they would drown in it, so they get a tone of their own.
        eyes = lab[(focus > 2.5) & inside]
        dark = np.sort(eyes[:, 0])[: len(eyes) // 5]
        k = int(centers[:, 0].argmin())
        broad = (((points[:, None] - centers) ** 2).sum(-1).argmin(1) == k).mean() > 0.2
        lowest = centers[k, 0]
        if len(dark) and broad and lowest > 0.2 and np.median(dark) < lowest - 0.07:
            ink = np.median(eyes[eyes[:, 0] <= dark[-1]], 0)
            centers = np.vstack([centers, ink * _CHROMA])
    if keep is not None:
        # Likewise for a marked spot that no tone comes near.
        off = ((points[:, None] - centers) ** 2).sum(-1).min(1) ** 0.5
        lost = points[(off > 0.16) & keep[inside]]
        if len(lost) > 12:
            centers = np.vstack([centers, np.median(lost, 0)])
    tones = len(centers)
    # A wide vote settles texture; near a feature a narrow one keeps its shape.
    gap = np.minimum(((lab[:, :, None] * _CHROMA - centers[None, None]) ** 2).sum(-1), 0.05)
    close = np.clip(features, 0, 1)
    votes = [
        (1 - close) * soften(gap[..., k], 6 if calm else 4.5)
        + (0.3 + close) * soften(gap[..., k], 1.4)
        for k in range(tones)
    ]
    labels = np.stack(votes).argmin(0).astype(np.uint8)

    def colors_now() -> Arr:
        out = centers / _CHROMA
        for k in range(tones):
            m = (labels == k) & inside
            if m.any():
                # Stripes and shadow grey a color; its vivid half is what one remembers.
                strength = np.hypot(raw[m][:, 1], raw[m][:, 2])
                vivid = strength >= np.median(strength)
                color = np.median(raw[m][vivid], 0)
                lift = np.clip(color[0] - np.median(raw[m][:, 0]), 0, 0.12)
                out[k] = [min(np.median(lab[m][:, 0]) + lift, 0.97), *color[1:]]
        return np.asarray(out * np.array([1, 1.15, 1.15]), np.float64)

    # Tones too close to tell apart at a glance become one, and so do any beyond `most`.
    most = most or tones
    while (left := len(np.unique(labels[inside]))) > min(2, most):
        colors = colors_now()
        gap = distance(colors[:, None], colors[None])
        used = np.isin(np.arange(tones), labels[inside])
        gap[~used] = gap[:, ~used] = gap[np.diag_indices(tones)] = np.inf
        a, b = divmod(int(gap.argmin()), tones)
        if gap[a, b] > 0.085 and left <= most:
            break
        labels[labels == b] = a
    labels = _drop_specks(labels[nearest(inside)], lab, inside, 0.0026, keep)

    weight = (1 + 3 * features) ** 0.6
    if focus is not None:
        weight = weight * focus
    labels = _round_off(labels, inside, (weight - 1) / 1.5)
    labels, _ = thin_out(
        labels,
        colors_now(),
        budget,
        focus=weight,
        ground=~inside,
        axis=axis,
        size_counts=0.6,
        keep=keep,
    )
    smooth = [soften(((labels == k) & inside).astype(np.float32), 2.2) for k in range(tones)]
    labels = np.stack(smooth).argmax(0).astype(np.uint8)
    colors = colors_now()
    if not inside.all():
        inner = cv2.erode(inside.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=1) > 0
        rim = labels[inside & ~inner]
        share = np.bincount(rim, minlength=tones) / max(len(rim), 1)
        ground = _ground_color(np.median(raw[~inside], 0).astype(float), colors, share)
        colors = np.vstack([colors, ground])
        labels = np.where(inside, labels, tones).astype(np.uint8)
    return Sheet(
        labels,
        unoklab(colors),
        small,
        ground=~inside,
        focus=asked,
        axis=None if axis is None else axis / SIZE,
    ).with_labels(labels)
