"""Cut a sheet down to what a number of layers can draw, dropping what matters least first."""

import cv2
import numpy as np

from .color import distance, oklab
from .sheet import Arr, Sheet, feature_map, ground_parts, regions_of, soften

MARKED = 2.5  # focus above this was asked for by hand
_SMALL = 0.03  # share of the canvas below which a part can be a feature


def layers_needed(mask: Arr) -> float:
    """Rough number of shapes a region takes: one, plus more for hollows and wander."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    outlines, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(outlines, key=cv2.contourArea)
    outline = cv2.approxPolyDP(outline, 0.006 * mask.shape[0], True)
    if len(outline) < 4:
        return 1.0
    hull = cv2.convexHull(outline)
    hollow = 1 - cv2.contourArea(outline) / max(cv2.contourArea(hull), 1)
    wander = cv2.arcLength(outline, True) / max(cv2.arcLength(hull, True), 1) - 1
    return float(1 + 3.2 * hollow + 1.6 * max(wander, 0))


def _calm(labels: Arr, ground: Arr, keep: Arr | None, most: int = 400) -> Arr:
    """Dissolve a fine pattern into its commonest colors, until few enough parts are left.

    Nothing in it could be drawn, and weighing each piece against its neighbors takes minutes.
    """
    out = labels
    still = ground if keep is None else ground | keep
    # A regular pattern stays one however much it is blurred, so near ties go to one color.
    common = np.bincount(labels[~ground], minlength=1).argmax()
    for sigma in (2, 3, 5, 8, 13):
        if regions_of(np.where(ground, 255, out).astype(np.uint8)).max() < most:
            break
        votes = [
            soften(((labels == k) & ~ground).astype(np.float32), sigma) + 0.1 * (k == common)
            for k in range(int(labels.max()) + 1)
        ]
        out = np.where(still, labels, np.stack(votes).argmax(0)).astype(labels.dtype)
    return out


def thin_out(
    labels: Arr,
    colors: Arr,
    budget: float,
    *,
    focus: Arr,
    ground: Arr,
    axis: float | None = None,
    size_counts: float = 0.42,
    keep: Arr | None = None,
) -> tuple[Arr, float]:
    """Repaint the least important part in a neighbor's color until the rest fits `budget`.

    `colors` are OKLab and `focus` is 1 or more, higher where detail matters. Ground is left
    alone. The higher `size_counts`, the more a large part is worth next to a small one.
    With an `axis` (in pixels) a part and its mirror image go together. A small part that
    lies mostly within `keep` is never given up, whatever it costs. Returns the
    labels and the layers they should need.
    """
    out = _calm(labels, ground, keep).copy()
    n = out.size
    known: dict[tuple[int, int], float] = {}
    while True:
        part = regions_of(np.where(ground, 255, out).astype(np.uint8))
        m = int(part.max()) + 1
        flat = part.ravel()
        size = np.bincount(flat)
        first = np.argsort(flat, kind="stable")[np.r_[0, np.cumsum(size)[:-1]]]
        color, is_ground = out.ravel()[first], ground.ravel()[first]
        mean = np.bincount(flat, focus.ravel()) / size
        peak = np.ones(m)
        np.maximum.at(peak, flat, focus.ravel())
        feature = np.where(size < 0.02 * n, 0.4 * mean + 0.6 * peak, mean)
        a = np.r_[part[:, 1:].ravel(), part[:, :-1].ravel(), part[1:].ravel(), part[:-1].ravel()]
        b = np.r_[part[:, :-1].ravel(), part[:, 1:].ravel(), part[:-1].ravel(), part[1:].ravel()]
        pair, border = np.unique((a.astype(np.int64) * m + b)[a != b], return_counts=True)
        worth = (size / n) ** size_counts * feature
        guarded = (size < _SMALL * n) & (feature > 1.4)
        held = np.zeros(m, bool)
        if keep is not None:
            held = (np.bincount(flat, keep.ravel()) > 0.5 * size) & (size < _SMALL * n)
        total, worst = 0.0, (np.inf, -1, 0)
        for i in range(m):
            if is_ground[i]:
                continue
            key = (int(size[i]), int(first[i]))
            if key not in known:
                known[key] = layers_needed(part == i)
            need = known[key]
            total += need
            if held[i]:
                continue
            mine = pair // m == i
            near, shared = pair[mine] % m, border[mine]
            near, shared = near[~is_ground[near]], shared[~is_ground[near]]
            if not len(near):
                continue  # a part standing alone is never dropped
            step = distance(colors[color[near]], colors[color[i]])
            value = np.maximum(step, 0.02) * worth[i] * (1.0 if need < 1.8 else 0.8) / need**0.5
            for k, t in enumerate(near):
                if (held[near] & (color[near] == color[t])).any():
                    value[k] = np.inf  # it would vanish into its surroundings
                    continue
                # Taking a neighbor's color also swallows small features of that color.
                same = near[(color[near] == color[t]) & guarded[near] & (size[near] < size[i])]
                value[k] += sum(
                    worth[s] * float(distance(colors[color[s]], colors[color[i]])) for s in same
                )
            k = int((value - 0.02 * shared / shared.sum()).argmin())
            if value[k] < worst[0]:
                worst = (float(value[k]), i, int(color[near[k]]))
        value_, i, paint = worst
        if i < 0 or (total <= budget and value_ > 0.008):
            return out, total
        gone = part == i
        if axis is not None:
            x = np.round(2 * axis - 1 - np.arange(out.shape[1])).astype(int)
            on = (x >= 0) & (x < out.shape[1])
            twin = gone[:, np.clip(x, 0, out.shape[1] - 1)] & on & ~ground & (out == color[i])
            share = np.bincount(part[twin], minlength=m) / size
            gone |= np.isin(part, np.nonzero(share > 0.6)[0])
        out[gone] = paint


def fit_budget(sheet: Sheet, budget: float, focus: Arr | None = None) -> Sheet:
    """`thin_out` for a drawn sheet, which finds its own ground and features."""
    size = sheet.labels.shape[0]
    part = regions_of(sheet.labels)
    ground = ground_parts(part)[part] if sheet.ground is None else sheet.ground
    inside = ~ground if (~ground).sum() > 500 else np.ones_like(ground)
    features = feature_map(oklab(sheet.source).astype(np.float32)[..., 0], inside)
    weight = 1 + 2 * features
    if focus is not None:
        weight = weight * focus
    axis = None if sheet.axis is None else sheet.axis * size
    labels, _ = thin_out(
        sheet.labels,
        oklab(sheet.palette),
        budget,
        focus=weight,
        ground=ground,
        axis=axis,
        keep=None if focus is None else focus > MARKED,
    )
    return sheet.with_labels(labels)
