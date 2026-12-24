"""The sheet: the picture as a few flat parts in a small locked palette, like a cel.

This is what the emblem is built from, so it decides how good the emblem can be. Photographs
are handled in photo.py; this file has the shared pieces and the path for drawn art.
"""

import heapq
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from .color import WEIGHTS, oklab, unoklab
from .outline import coverage

Arr = np.ndarray[Any, Any]

SIZE = 384  # width of a sheet
_SCALE = WEIGHTS.astype(np.float32)


@dataclass(frozen=True)
class Sheet:
    labels: Arr  # (SIZE, SIZE) palette index
    palette: Arr  # (colors, 3) sRGB
    source: Arr  # (SIZE, SIZE, 3) uint8, the picture it was made from
    ground: Arr | None = None  # (SIZE, SIZE) bool, where the ground is, if that is known
    focus: Arr | None = None  # (SIZE, SIZE) extra weight, 1 where there is none
    axis: float | None = None  # x of the line the subject mirrors about, in canvas widths
    lopsided: bool = False  # mirrored, but with a part that is not
    # Layers already decided, to go on top: shape, pose, color. And the labels without them.
    marks: tuple[tuple[int, Arr, int], ...] = ()
    under: Arr | None = None
    # Small full circles for layers that are left over: a pose and an sRGB color.
    touches: tuple[tuple[Arr, Arr], ...] = ()

    def picture(self, size: int = 512) -> Arr:
        small = cv2.INTER_AREA if size < SIZE else cv2.INTER_LINEAR
        out: Arr = cv2.resize(
            self.palette[self.labels].astype(np.uint8), (size, size), interpolation=small
        )
        return out

    def with_labels(self, labels: Arr, palette: Arr | None = None) -> "Sheet":
        """The same sheet with other labels, dropping colors that are no longer used."""
        palette = self.palette if palette is None else palette
        used = np.unique(labels if self.under is None else np.stack([labels, self.under]))
        index = np.zeros(len(palette), np.uint8)
        index[used] = np.arange(len(used))
        marks = tuple((s, p, int(index[c])) for s, p, c in self.marks)
        under = None if self.under is None else index[self.under]
        return replace(self, labels=index[labels], palette=palette[used], marks=marks, under=under)

    def without_marks(self) -> "Sheet":
        """What lies under the marks. Where they cover it, nothing is worth getting right."""
        if self.under is None:
            return self
        covered = np.zeros(self.labels.shape, np.uint8)
        for shape, pose, _ in self.marks:
            covered |= coverage(shape, pose, len(covered))
        focus = np.ones(covered.shape, np.float32) if self.focus is None else self.focus
        shown = cv2.erode(covered, np.ones((3, 3), np.uint8)) == 0  # leave no gap at their edges
        return replace(self, labels=self.under, marks=(), under=None, focus=focus * shown)


def regions_of(labels: Arr) -> Arr:
    """Number the connected areas of one color."""
    out = np.zeros(labels.shape, np.int32)
    n = 0
    for k in np.unique(labels):
        count, part = cv2.connectedComponents((labels == k).astype(np.uint8), connectivity=4)
        out[part > 0] = part[part > 0] + n
        n += count - 1
    return out - 1


def fill(values: Arr, ok: Arr) -> Arr:
    """Pixels that are not `ok` take the value of the nearest one that is."""
    if ok.all():
        return values
    near: Arr = cv2.distanceTransformWithLabels(
        (~ok).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )[1]
    y, x = np.nonzero(ok)
    first: Arr = np.zeros(int(near.max()) + 1, np.int64)
    first[near[y, x]] = np.arange(len(y))
    out: Arr = values[y[first[near]], x[first[near]]]
    return out


def nearest(ok: Arr) -> tuple[Arr, Arr]:
    """(rows, columns) that send every pixel to the nearest one that is `ok`."""
    index = fill(np.arange(ok.size).reshape(ok.shape), ok)
    return index // ok.shape[1], index % ok.shape[1]


def ground_parts(parts: Arr) -> Arr:
    """For each part, whether it touches the canvas border a lot for its size."""
    n = int(parts.max()) + 1
    area = np.bincount(parts.ravel(), minlength=n)
    rim = np.bincount(np.r_[parts[0], parts[-1], parts[:, 0], parts[:, -1]], minlength=n)
    out: Arr = rim / np.sqrt(np.maximum(area, 1)) > 1.0
    return out


def ellipse(size: int) -> Arr:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def soften(image: Arr, sigma: float) -> Arr:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def feature_map(lightness: Arr, inside: Arr) -> Arr:
    """0..1: small marks that stand out from what surrounds them, such as eyes and a mouth."""
    size = lightness.shape[0]
    top = np.zeros_like(lightness)
    padded = cv2.copyMakeBorder(inside.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    depth = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    for s in (0.010, 0.016, 0.025):
        step = soften(lightness, s * size) - soften(lightness, s * size * 2.2)
        top = np.maximum(top, np.where(step < 0, -step, 0.6 * step))
    top *= np.clip(depth / (0.04 * size), 0, 1) * inside
    low, high = np.percentile(top[inside], (86, 99))
    return soften(np.clip((top - low) / (high - low + 1e-6), 0, 1), 0.008 * size)


def find_eyes(light: Arr, inside: Arr, axis: float | None = None) -> Arr:
    """A focus map on the strongest small pairs either side of a mirrored subject's middle.

    Nothing here knows what an eye is: only that a face is read from two marks at about half
    its height, usually darker than what is around them. The second best pair counts too if it
    is nearly as strong, because horns and brows can look the part.
    """
    size = light.shape[0]
    middle = size / 2 if axis is None else axis
    ys, xs = np.nonzero(inside)
    top, tall, wide = ys.min(), np.ptp(ys) + 1, np.ptp(xs) + 1
    y, x = np.mgrid[:size, :size]
    out = np.abs(x + 0.5 - middle) / wide
    likely = np.exp(-0.5 * (((y - top) / tall - 0.45) / 0.12) ** 2)
    likely *= np.exp(-0.5 * ((out - 0.19) / 0.08) ** 2)
    deep = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    strength, radius = np.zeros((size, size)), np.ones((size, size))
    for scale in (0.012, 0.018, 0.026):
        darker = soften(light, size * scale * 2.2) - soften(light, size * scale)
        blob = np.maximum(darker, -0.7 * darker) * likely * (deep > size * scale * 2)
        radius = np.where(blob > strength, size * scale * 2, radius)
        strength = np.maximum(strength, blob)
    focus, first = np.ones((size, size)), 0.0
    for _ in range(2):
        row, column = divmod(int(strength.argmax()), size)
        best, r = float(strength[row, column]), float(radius[row, column])
        if best < max(0.01, 0.6 * first):
            break
        first = first or best
        for at in (column, round(2 * middle) - 1 - column):
            away = np.hypot(x - at, y - row) / r
            focus = np.maximum(focus, 1 + 3 * np.exp(-0.5 * np.maximum(away - 1, 0) ** 2 * 4))
            strength[away < 2.5] = 0
    return focus


def _strokes(lab: Arr, same: float = 0.11) -> tuple[Arr, Arr]:
    """Thin dark lines: (all of them, those that are drawing rather than outline).

    A line with one color on both sides is a mouth or a whisker. A line between two
    colors only repeats an edge that the colors already show.
    """
    size = lab.shape[0]
    light = (np.clip(lab[..., 0], 0, 1) * 255).astype(np.uint8)
    w = round(size * 0.028) | 1
    dip = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, ellipse(w))

    def lines(solid: int) -> tuple[Arr, Arr]:
        line = dip > 0.085 * 255
        core = cv2.erode(line.astype(np.uint8), ellipse(solid))
        line &= cv2.dilate(core, ellipse(w)) == 0  # a solid dark shape is not a line
        line = _long(line, 0.035 * size, 12)
        if not line.any():
            return line, line
        wide = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        clean = lab[nearest(~wide)]
        span = np.zeros(lab.shape[:2])
        for i, weight in enumerate((1, 2.2, 2.2)):
            c = clean[..., i]
            span += (cv2.dilate(c, ellipse(7)) - cv2.erode(c, ellipse(7))) ** 2 * weight
        drawn = line & (np.sqrt(span) < same) & (dip > 0.14 * 255)
        closed = cv2.morphologyEx(
            drawn.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        return wide, _long(closed > 0, 0.035 * size)

    wide, drawn = lines(w // 2 | 1)
    # A thin line is drawn a little heavier than it was, so it holds when seen small. One as
    # thick as an outline counts too, but only when it can be nothing but drawing.
    drawn = cv2.dilate(drawn.astype(np.uint8), ellipse(3)) > 0
    more = lines((w // 2 | 1) + 2)[1]
    if more.any():
        wide |= cv2.dilate(more.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        drawn |= more
    return wide, drawn


def _long(mask: Arr, length: float, area: int = 0) -> Arr:
    n, part, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = [i for i in range(1, n) if max(stats[i, 2], stats[i, 3]) > length and stats[i, 4] > area]
    return np.isin(part, keep)


def _merge(
    lab: Arr, parts: Arr, stop: float, target: int, least: float, keep: Arr | None = None
) -> Arr:
    """Merge neighbors that have no real edge between them, cheapest pair first.

    An edge is judged a few pixels either side of the shared border, so the two ends of a
    smooth gradient still count as one part. Parts smaller than `least` always go, except
    those within `keep`.
    """
    ids, parts = np.unique(parts, return_inverse=True)
    size = lab.shape[0]
    parts = parts.reshape(size, size)
    n = len(ids)
    area = np.bincount(parts.ravel(), minlength=n).astype(float)
    mean = np.stack([np.bincount(parts.ravel(), lab[..., i].ravel(), n) for i in range(3)], 1)
    mean /= area[:, None]
    soft = soften(lab, 1.2)
    border: list[dict[int, tuple[float, int]]] = [{} for _ in range(n)]
    reach = 4
    for axis in (0, 1):
        a, b = (parts[:-1], parts[1:]) if axis == 0 else (parts[:, :-1], parts[:, 1:])
        y, x = np.nonzero(a != b)
        one, two = a[y, x], b[y, x]
        if axis == 0:
            p = soft[np.maximum(y - reach + 1, 0), x]
            q = soft[np.minimum(y + reach, size - 1), x]
        else:
            p = soft[y, np.maximum(x - reach + 1, 0)]
            q = soft[y, np.minimum(x + reach, size - 1)]
        gap = np.sqrt((((p - q) * _SCALE) ** 2).sum(-1))
        pair, at = np.unique(
            np.minimum(one, two).astype(np.int64) * n + np.maximum(one, two), return_inverse=True
        )
        for key, total, count in zip(pair, np.bincount(at, gap), np.bincount(at), strict=True):
            i, j = int(key // n), int(key % n)
            old = border[i].get(j, (0.0, 0))
            border[i][j] = border[j][i] = (old[0] + float(total), old[1] + int(count))

    held = np.zeros(n, bool)
    if keep is not None:
        held = (np.bincount(parts.ravel(), keep.ravel(), n) > 0.5 * area) & (area > 12)
    alive = np.ones(n, bool)
    parent = list(range(n))
    left = n

    def cost(u: int, v: int) -> float:
        total, count = border[u][v]
        apart = float(np.sqrt((((mean[u] - mean[v]) * WEIGHTS) ** 2).sum()))
        k = min(total / count, apart * 1.2 + 0.01)
        share = min(area[u], area[v]) / (size * size)
        small = u if area[u] < area[v] else v
        if held[small]:
            return k
        if share < least:
            return float(k * 0.05 + share)
        return float(k * min(1.0, (share / 0.02) ** 0.25))

    heap: list[tuple[float, int, int, int, int]] = [
        (cost(u, v), u, v, area[u], area[v]) for u in range(n) for v in border[u] if u < v
    ]
    heapq.heapify(heap)
    while heap and left > 2:
        c, u, v, au, av = heapq.heappop(heap)
        if not alive[u] or not alive[v] or area[u] != au or area[v] != av:
            continue
        small = u if au < av else v
        if (min(au, av) >= least * size * size or held[small]) and c > stop and left <= target:
            break
        if area[u] < area[v]:
            u, v = v, u
        mean[u] = (mean[u] * area[u] + mean[v] * area[v]) / (area[u] + area[v])
        area[u] += area[v]
        alive[v] = False
        left -= 1
        parent[v] = u
        for w, (whole, spots) in border[v].items():
            if w != u:
                old = border[u].get(w, (0.0, 0))
                border[u][w] = border[w][u] = (old[0] + whole, old[1] + spots)
                border[w].pop(v, None)
        border[u].pop(v, None)
        for w in border[u]:
            a_, b_ = min(u, w), max(u, w)
            heapq.heappush(heap, (cost(a_, b_), a_, b_, area[a_], area[b_]))
    root = np.arange(n)
    for i in range(n):
        while parent[root[i]] != root[i]:
            root[i] = parent[root[i]]
    out: Arr = np.unique(root[parts], return_inverse=True)[1].reshape(size, size)
    return out


def _resolve(lab: Arr, parts: Arr, fringe: Arr) -> Arr:
    """Give every edge pixel to whichever part within reach it looks most like."""
    core = np.where(fringe, -1, parts)
    best = np.full(parts.shape, np.inf, np.float32)
    out = parts.copy()
    reach = ellipse(7)
    for i in range(int(parts.max()) + 1):
        m = core == i
        if m.sum() < 8:
            m = parts == i
        near = (cv2.dilate(m.astype(np.uint8), reach) > 0) & fringe
        if not near.any():
            continue
        beside = (cv2.dilate(near.astype(np.uint8), reach) > 0) & m
        color = np.median(lab[beside] if beside.any() else lab[m], axis=0)
        gap = ((lab - color) ** 2).sum(-1)
        win = near & (gap < best)
        out[win], best[win] = i, gap[win]
    return out


def _shade(lab: Arr, parts: Arr, ground: Arr) -> tuple[Arr, dict[int, tuple[int, bool]]]:
    """Give a large shaded part one shadow and, if it is bright and compact, one light.

    Returns the parts and, for each new one, (the part it lies on, whether it is a shadow).
    """
    out = parts.copy()
    kind: dict[int, tuple[int, bool]] = {}
    light = soften(lab[..., 0], 3)
    new = int(parts.max()) + 1
    for i in range(int(parts.max()) + 1):
        m = parts == i
        if ground[i] or m.sum() < 0.05 * parts.size:
            continue
        inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
        if inner.sum() < 50:
            continue
        low, high = np.percentile(light[inner], (6, 94))
        if high - low < 0.13:
            continue
        v = np.clip((light - low) / (high - low) * 255, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(v[m].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = m & (v < t * 0.92)
        lit = m & (v > t + (255 - t) * 0.62)
        for mask, shadow, least, most in ((dark, True, 0.10, 0.60), (lit, False, 0.02, 0.22)):
            opened = cv2.morphologyEx(
                mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=2
            )
            n, part, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
            if n < 2:
                continue
            one = (part == 1 + stats[1:, 4].argmax()).astype(np.uint8)
            outline, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(one, outline, -1, 1, -1)  # one deliberate shape, no holes
            whole = (one > 0) & m & (out == i)
            if least * m.sum() < whole.sum() < most * m.sum():
                out[whole] = new
                kind[new] = (i, shadow)
                new += 1
    return out, kind


def _despeckle(labels: Arr, least: float, keep: Arr | None = None) -> Arr:
    for _ in range(4):
        parts = regions_of(labels)
        count = np.bincount(parts.ravel())
        small = np.nonzero(count < least)[0]
        if not len(small):
            break
        for b in small[np.argsort(count[small])]:
            m = parts == b
            if keep is not None and 2 * (m & keep).sum() > count[b] > 12:
                continue
            ring = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~m
            if ring.any():
                labels[m] = np.bincount(labels[ring]).argmax()
    return labels


def _palette(colors: Arr, area: Arr, k: int, same: float = 0.055) -> tuple[Arr, Arr]:
    """Join part colors until at most `k` are left; small vivid parts keep a say."""
    weight = area**0.5
    center = colors.copy().astype(float)
    groups = [[i] for i in range(len(colors))]
    alive = list(range(len(colors)))
    scale = np.array([1, 1.6, 1.6])
    while len(alive) > 1:
        a = np.array(alive)
        c, w = center[a], weight[a]
        d = np.sqrt((((c[:, None] - c[None]) * scale) ** 2).sum(-1))
        d[np.diag_indices(len(a))] = 9
        if (d < same).any():
            i, j = np.unravel_index(d.argmin(), d.shape)
        elif len(a) > k:
            ward = d * np.sqrt(w[:, None] * w[None] / (w[:, None] + w[None]))
            ward[np.diag_indices(len(a))] = 1e9
            i, j = np.unravel_index(ward.argmin(), d.shape)
        else:
            break
        i, j = a[i], a[j]
        if weight[i] < weight[j]:
            i, j = j, i
        # The larger member names the color; averaging is what makes mud.
        f = weight[j] / (weight[i] + weight[j])
        if f >= 0.35:
            center[i] = center[i] * (1 - f) + center[j] * f
        weight[i] = np.hypot(weight[i], weight[j])
        groups[i] += groups[j]
        alive.remove(j)
    index = np.zeros(len(colors), int)
    for n, a_ in enumerate(alive):
        index[groups[a_]] = n
    return center[alive], index


_OWN_INK = 0.12  # drawn lines this far from every other color get one of their own


def _nearest_color(palette: Arr, color: Arr) -> tuple[int, float]:
    gap = np.sqrt((((palette - color) * np.array([1, 1.6, 1.6])) ** 2).sum(1))
    at = int(gap.argmin())
    return at, float(gap[at])


def drawn_sheet(
    image: Arr,
    colors: int = 8,
    *,
    most: int | None = None,
    flat: bool = True,
    parts: int = 24,
    keep: Arr | None = None,
) -> Sheet:
    """A sheet from drawn art, or (`flat=False`) from a painting or a scene with no one subject.

    `image` is a square uint8 picture. Drawn lines may add a color to `colors` unless `most`
    forbids it. Small parts within `keep`, a (SIZE, SIZE) mask, are not cleaned away.
    """
    least = 0.0007
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    smooth = image
    if not flat:
        for _ in range(3):
            smooth = cv2.bilateralFilter(smooth, 9, 40, 7)
        smooth = cv2.pyrMeanShiftFiltering(smooth, 10, 20, maxLevel=2)
    size = (SIZE, SIZE)
    lab = oklab(cv2.resize(smooth, size, interpolation=cv2.INTER_AREA)).astype(np.float32)

    ink: Arr | None = None
    dark = np.zeros(3)
    if flat:
        line, drawn = _strokes(lab)
        if line.any():
            dark = np.median(lab[drawn if drawn.any() else line], axis=0)
            lab = lab[nearest(~line)]
            lab = np.stack([cv2.medianBlur(lab[..., i], 5) for i in range(3)], -1)
        ink = drawn if drawn.any() else None

    slope = np.zeros(size, np.float32)
    for i in range(3):
        slope += np.hypot(
            cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1)
        )
    calm = slope < (0.06 if flat else 0.10)
    q = np.round(lab / (0.03 if flat else 0.045)).astype(np.int64) + 100
    key = q[..., 0] * 1_000_000 + q[..., 1] * 1000 + q[..., 2]
    key = np.unique(key, return_inverse=True)[1].reshape(size) + 1
    seed = regions_of(np.where(calm, key, 0)) + 1
    seed[~calm] = 0
    seed[np.bincount(seed.ravel())[seed] < 6] = 0
    relief = np.clip(slope / (slope.max() + 1e-6) * 765, 0, 255).astype(np.uint8)
    basins = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), seed.astype(np.int32).copy())
    basins = fill(basins, basins > 0)
    part = _resolve(lab, _merge(lab, basins, 0.055, parts, least, keep), ~calm)
    part = np.unique(part, return_inverse=True)[1].reshape(size)

    kind: dict[int, tuple[int, bool]] = {}
    if not flat:
        part, kind = _shade(lab, part, ground_parts(part))
    n = int(part.max()) + 1
    area = np.bincount(part.ravel(), minlength=n).astype(float)
    color = np.zeros((n, 3))
    for i in range(n):
        px = lab[part == i]
        if not flat and i not in kind and area[i] > 0.01 * part.size:  # the lit side, not the shine
            low, high = np.percentile(px[:, 0], (35, 85))
            px = px[(px[:, 0] >= low) & (px[:, 0] <= high)]
        color[i] = np.median(px, axis=0)
    for i, (base, shadow) in kind.items():
        # A shadow or a light is the part's own color with less or more light on it.
        step = color[i][0] - color[base][0]
        step = np.clip(step, -0.20, -0.09) if shadow else np.clip(step, 0.07, 0.18)
        color[i] = [color[base][0] + step, *(color[base][1:] * (0.95 if shadow else 0.9))]

    palette, index = _palette(color, area, colors)
    full = most is not None and len(palette) >= most
    if ink is not None and full and _nearest_color(palette, dark)[1] > _OWN_INK:
        palette, index = _palette(color, area, len(palette) - 1)  # leave a place for the lines
    if not flat:
        palette[:, 1:] *= 1.12
    labels = index[part]
    share = np.bincount(regions_of(labels).ravel())[regions_of(labels)]
    boost = np.where(share < 0.012 * labels.size, 1.5, 1.0).astype(np.float32)
    votes = [soften((labels == i) * boost, 1.3 if flat else 2.0) for i in range(len(palette))]
    labels = _despeckle(np.stack(votes).argmax(0).astype(np.uint8), least * labels.size, keep)
    if ink is not None:
        at, gap = _nearest_color(palette, dark)
        if gap > _OWN_INK:
            palette, at = np.vstack([palette, dark]), len(palette)
        labels = np.where(ink, at, labels).astype(np.uint8)
    source = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return Sheet(labels, unoklab(palette), source).with_labels(labels)
