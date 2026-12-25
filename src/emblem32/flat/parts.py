"""A sheet from a photograph by its parts: a head, a leg and a shell, each in a color of its own.

The parts come from MobileSAM (Zhang and others, 2023), run by onnxruntime, which is an
optional install. The drawing of light in photo.py needs neither.
"""

import hashlib
from dataclasses import replace
from functools import lru_cache
from importlib.util import find_spec
from typing import Any

import cv2
import numpy as np
from numba import get_num_threads

from .color import distance, oklab, unoklab
from .photo import _ground_color, photo_sheet, remove_texture
from .sheet import SIZE, Arr, Sheet, _despeckle, ellipse, feature_map, nearest, soften
from .subject import download, keep, model_path

_FROM = "https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8/"
_FILES = {  # and the SHA-256 each must have
    "mobile_sam_image_encoder.onnx": (
        "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749"
    ),
    "sam_mask_decoder_multi.onnx": (
        "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe"
    ),
}
NO_RUNTIME = (
    "drawing by parts needs ONNX Runtime: uv sync --extra parts, or pip install onnxruntime"
)
NO_FILES = (
    "drawing by parts needs the part finder, a 45 MB download: add --fetch-parts once, "
    "or press the button in the app"
)
_MASK = 2 * SIZE  # finer than this, a mask is only memory
_VIVID = np.array([1, 1.15, 1.15])


def can_run() -> bool:
    """Whether the runtime is installed."""
    return find_spec("onnxruntime") is not None


def has_files() -> bool:
    return all(model_path(sha, name) is not None for name, sha in _FILES.items())


def fetch_parts() -> None:
    """Download the part finder, check it, and keep it. Once is enough."""
    for name, sha in _FILES.items():
        if model_path(sha, name) is None:
            keep(download(_FROM + name), name, sha)


@lru_cache(maxsize=1)
def _sessions(encoder: str, decoder: str) -> tuple[Any, Any]:
    try:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # As many threads as the search takes, and none that wait by spinning.
        options.intra_op_num_threads = get_num_threads()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        cpu = ["CPUExecutionProvider"]
        first, second = (
            onnxruntime.InferenceSession(f, options, providers=cpu) for f in (encoder, decoder)
        )
    except Exception as error:  # its errors share no type of their own
        raise ValueError(f"the part finder does not run here: {error}") from error
    return first, second


def _box_overlap(a: Arr, b: Arr) -> float:
    wide, high = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    both = float(wide * high)
    return both / (float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])) - both + 1e-6)


def _closer(inside: Arr, room: float = 0.05) -> tuple[slice, slice]:
    """The square around the subject, never past the picture."""
    size = len(inside)
    y, x = np.nonzero(inside)
    side = min(size, int(max(np.ptp(x), np.ptp(y)) * (1 + 2 * room)) + 1)
    left, top = (int(np.clip((v.min() + v.max() - side) / 2, 0, size - side)) for v in (x, y))
    return slice(top, top + side), slice(left, left + side)


def find_parts(image: Arr, subject: Arr, points: int = 14) -> list[Arr]:
    """Masks of the subject's parts in a square picture, large ones first.

    The finder is asked about a grid of points on the subject, seen as close as it fits.
    """
    if not can_run():
        raise ValueError(NO_RUNTIME)
    paths = [model_path(sha, name) for name, sha in _FILES.items()]
    if None in paths:
        raise ValueError(NO_FILES)
    encoder, decoder = _sessions(*map(str, paths))
    size = len(image)
    whole = cv2.resize(subject.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    if not whole.any():
        return []
    close = _closer(whole)
    inside = whole[close]
    side = len(inside)
    big = cv2.resize(
        image[close], (1024, 1024), interpolation=cv2.INTER_AREA if side > 1024 else cv2.INTER_CUBIC
    )
    seen = encoder.run(None, {"input_image": big.astype(np.float32)})[0]
    ask = {
        "image_embeddings": seen,
        "point_labels": np.array([[1, -1]], np.float32),
        "mask_input": np.zeros((1, 1, 256, 256), np.float32),
        "has_mask_input": np.zeros(1, np.float32),
        "orig_im_size": np.array([64, 64], np.float32),  # the large masks are not used
    }
    small = cv2.resize(inside.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0.5
    found = []
    grid = (np.arange(points) + 0.5) / points
    for y in grid:
        for x in grid:
            if not inside[int(y * side), int(x * side)]:
                continue
            at = np.array([[[x * 1024, y * 1024], [0, 0]]], np.float32)
            _, sure, masks = decoder.run(None, {**ask, "point_coords": at})
            for score, mask in zip(sure[0, 1:], masks[0, 1:], strict=True):
                # A mask that changes much with the threshold is a guess.
                loose = int((mask > -1).sum())
                if score < 0.82 or not loose or (mask > 1).sum() < 0.88 * loose:
                    continue
                cells = mask > 0
                if cells.any():
                    b, a = np.nonzero(cells)
                    box = np.array([a.min(), b.min(), a.max() + 1, b.max() + 1], float)
                    found.append((float(score), box, cells, mask))
    kept: list[Arr] = []
    out = []
    for _, box, cells, mask in sorted(found, key=lambda f: -f[0]):
        if any(_box_overlap(box, other) >= 0.75 for other in kept):
            continue
        kept.append(box)
        share = cells.sum() / max(small.sum(), 1)
        if 0.002 < share < 0.75 and (cells & small).sum() > 0.85 * cells.sum():
            full = np.zeros((size, size), bool)
            full[close] = cv2.resize(mask, (side, side), interpolation=cv2.INTER_LINEAR) > 0
            if size > _MASK:
                part = cv2.resize(
                    full.astype(np.float32), (_MASK, _MASK), interpolation=cv2.INTER_AREA
                )
                full = part > 0.5
            out.append(full)
    return sorted(out, key=lambda m: -int(m.sum()))


_kept: dict[tuple[str, str], list[Arr]] = {}


def parts_of(image: Arr, subject: Arr) -> list[Arr]:
    """As find_parts, but the last few pictures are remembered: a draft asks again each time
    a slider moves, and the parts stay the same."""
    key = (
        hashlib.sha256(image.tobytes()).hexdigest(),
        hashlib.sha256(subject.tobytes()).hexdigest(),
    )
    if key not in _kept:
        found = find_parts(image, subject)
        while len(_kept) >= 4:
            del _kept[next(iter(_kept))]
        _kept[key] = found
    return _kept[key]


def _even(mask: Arr, width: float) -> Arr:
    out: Arr = soften(mask.astype(np.float32), width) > 0.5
    return out


def _around(mask: Arr, reach: int) -> Arr:
    out: Arr = (cv2.dilate(mask.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0) & ~mask
    return out


def _inner(mask: Arr, reach: int) -> Arr:
    out: Arr = cv2.erode(mask.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    return out


def _strong(pixels: Arr) -> Arr:
    """The color one remembers: that of the vivid half."""
    strength = np.hypot(pixels[:, 1], pixels[:, 2])
    out: Arr = np.median(pixels[strength >= np.median(strength)], 0) * _VIVID
    return out


def _box(mask: Arr) -> tuple[float, float]:
    """The short and the long side of the smallest box around a mask."""
    (_, _), sides, _ = cv2.minAreaRect(cv2.findNonZero(mask.astype(np.uint8)))
    return min(sides), max(sides)


def _two_lights(light: Arr, mask: Arr, width: float) -> tuple[Arr, Arr]:
    """The light within a mask, softened, and where it is on the dark side of the best cut."""
    weight = mask.astype(np.float32)
    soft = soften(np.where(mask, light, 0), width) / np.maximum(soften(weight, width), 1e-3)
    low, spread = soft[mask].min(), np.ptp(soft[mask]) + 1e-6
    level = np.clip((soft - low) / spread * 255, 0, 255).astype(np.uint8)
    cut, _ = cv2.threshold(level[mask].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return soft, mask & (level < cut)


class _Drawing:
    """Where each color goes. Later calls paint over earlier ones."""

    def __init__(self, image: Arr, subject: Arr, masks: list[Arr], least: float) -> None:
        size = (SIZE, SIZE)
        self.picture = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self.inside = (
            cv2.resize(subject.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
        )
        self.raw = oklab(self.picture).astype(np.float32)
        self.area = int(self.inside.sum())
        self.calm = remove_texture(self.raw[nearest(self.inside)], 3.2)
        region = np.zeros(size, int)
        taken: list[Arr] = []
        for mask in masks:
            m = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
            m = _even(m, 3) & self.inside
            if m.sum() < least * self.area:
                continue
            if any((m & t).sum() > 0.8 * (m | t).sum() for t in taken):
                continue
            ring = _around(m, 9) & self.inside
            if m.sum() < 0.015 * self.area and ring.any():
                step = distance(np.median(self.raw[m], 0), np.median(self.raw[ring], 0))
                if float(step) < 0.15:
                    continue
            taken.append(m)
            region[m] = len(taken)
        self.region = region
        self.parts = [(region == i) & self.inside for i in range(len(taken) + 1)]  # 0: the rest
        self.where = np.where(self.inside, region, -1)
        self.colors: list[Arr] = []
        self.split: set[int] = set()

    def paint(self, mask: Arr, color: Arr | list[float]) -> None:
        self.where[mask] = len(self.colors)
        self.colors.append(np.asarray(color, float))

    def first_colors(self, apart: float = 0.13) -> None:
        """One color for each part, spread over the light, and neighbors told apart."""
        for i, m in enumerate(self.parts):
            if m.sum() <= 20:
                self.colors.append(np.array([0.5, 0, 0]))
            else:
                px = self.raw[m]
                self.colors.append(_strong(px) if i == 0 else np.median(px, 0) * _VIVID)
        before = [float(c[0]) for c in self.colors]
        low, high = np.percentile(self.raw[self.inside][:, 0], (3, 97))
        gain, middle = np.clip(0.62 / max(high - low, 0.05), 1, 1.7), (low + high) / 2
        for c in self.colors:
            c[0] = np.clip((c[0] - middle) * gain + np.clip(middle, 0.42, 0.8), 0.12, 0.95)
        for i in np.argsort([m.sum() for m in self.parts]):
            ring = _around(self.parts[i], 7) & self.inside
            if not ring.any() or not self.parts[i].any():
                continue
            j = int(np.bincount(self.region[ring]).argmax())
            mine, other = self.colors[i], self.colors[j]
            if float(distance(mine, other)) < apart:
                way = np.sign(before[i] - before[j]) or 1
                if not 0.15 < mine[0] + way * 0.12 < 0.95:
                    way = -way
                mine[0] = np.clip(other[0] + way * apart, 0.1, 0.95)

    def shade(self, image: Arr, subject: Arr) -> None:
        """A shadow on each large part, and soft tones in what no part covers."""
        for i, m in enumerate(self.parts):
            if m.sum() < 0.12 * self.area:
                continue
            light = self.calm[..., 0]
            spread = np.ptp(np.percentile(light[m], (10, 90)))
            if i == 0 and (m.sum() > 0.72 * self.area or spread > 0.3):
                tones = photo_sheet(image, subject, tones=3, budget=16, mirror=False, calm=True)
                for k, color in enumerate(oklab(tones.palette)):
                    here = m & (tones.labels == k)
                    if here.sum() > 60:
                        self.paint(here, color)
                continue
            soft, dark = _two_lights(light, m, 9)
            if not 0.12 < dark.sum() / m.sum() < 0.6:
                continue
            if np.median(soft[m & ~dark]) - np.median(soft[dark]) > 0.09:
                base = self.colors[i]
                self.paint(_even(dark, 5) & m, [max(base[0] - 0.13, 0.06), *(base[1:] * 0.95)])

    def split_colors(self) -> None:
        """A part of two clear colors keeps both."""
        cv2.setRNGSeed(3)
        for i, m in enumerate(self.parts[1:], 1):
            if m.sum() < 0.012 * self.area:
                continue
            _, which, centers = cv2.kmeans(  # type: ignore[call-overload]
                self.calm[m].astype(np.float32), 2, None, (3, 30, 1e-4), 2, cv2.KMEANS_PP_CENTERS
            )
            count = np.bincount(which[:, 0], minlength=2)
            few = int(count.argmin())
            if count[few] < 0.15 * m.sum() or float(distance(centers[0], centers[1])) < 0.16:
                continue
            second = np.zeros_like(m)
            second[m] = which[:, 0] == few
            second = _even(second, 2) & m
            first = m & ~second
            if min(first.sum(), second.sum()) < 0.1 * m.sum():
                continue
            self.colors[i] = np.median(self.raw[first], 0) * _VIVID
            self.paint(second, np.median(self.raw[second], 0) * _VIVID)
            self.split.add(i)

    def head(self) -> None:
        """The part most like a head gets a light side and, if a pair of them is clear, eyes."""
        busy = feature_map(self.raw[nearest(self.inside)][..., 0], self.inside)
        best, head = 0.0, 0
        for i, m in enumerate(self.parts[1:], 1):
            if not 0.015 * self.area < m.sum() < 0.3 * self.area:
                continue
            short, long = _box(m)
            score = float(busy[m].mean() * m.sum() ** 0.5)
            if m.sum() > 0.6 * max(short * long, 1) and short > 0.45 * long and score > best:
                best, head = score, i
        if not head:
            return
        m, base, light = self.parts[head], self.colors[head], self.raw[..., 0]
        soft, dark = _two_lights(light, m, 6)
        bright = m & ~dark
        if head not in self.split and 0.15 < bright.sum() / m.sum() < 0.85:
            side = _even(bright, 4) & m
            if np.median(soft[bright]) - np.median(soft[dark]) > 0.07 and side.sum() > 60:
                self.paint(side, [min(base[0] + 0.15, 0.95), *_strong(self.raw[side])[1:]])
        for eye in self._pair(m, light):
            self.paint(eye & m, [max(base[0] - 0.34, 0.07), *(base[1:] * 0.6)])

    def _pair(self, m: Arr, light: Arr) -> list[Arr]:
        """Two small dark spots of one size, side by side, or nothing."""
        deep = _inner(m, 7)
        if not deep.any():
            return []
        dip = (soften(light, 9) - soften(light, 2)) * deep
        level = max(0.05, float(np.percentile(dip[deep], 88)))
        n, spot, stats, middle = cv2.connectedComponentsWithStats((dip > level).astype(np.uint8))
        size, wide = stats[:, 4], float(m.sum()) ** 0.5
        spots = []
        for j in range(1, n):
            if max(0.0004 * SIZE**2, 0.006 * m.sum()) < size[j] < 0.08 * m.sum():
                short, long = _box(spot == j)
                if long < 2.6 * short and size[j] > 0.55 * short * long:
                    spots.append((float(dip[spot == j].sum()), j))
        pairs = []
        for a, (one, i) in enumerate(spots):
            for two, j in spots[:a]:
                across = np.abs(middle[i] - middle[j])
                alike = max(size[i], size[j]) < 2.5 * min(size[i], size[j])
                if (
                    alike
                    and 0.25 * wide < np.hypot(*across) < 0.75 * wide
                    and across[1] < 0.35 * wide
                ):
                    pairs.append((one + two, i, j))
        return (
            [soften((spot == j).astype(np.float32), 1.5) > 0.4 for j in max(pairs)[1:]]
            if pairs
            else []
        )

    def round_eyes(self) -> None:
        """A small round part with a dark middle is an eye."""
        y, x = np.mgrid[:SIZE, :SIZE]
        for m in self.parts[1:]:
            if not 0.002 * self.area < m.sum() < 0.03 * self.area:
                continue
            (a, b), r = cv2.minEnclosingCircle(cv2.findNonZero(m.astype(np.uint8)))
            far = np.hypot(x - a, y - b)
            ring, core = m & (far > 0.55 * r) & (far < 0.9 * r), far < max(0.4 * r, 4.8)
            if m.sum() < 0.7 * np.pi * r * r or not ring.any() or not core.any():
                continue
            if r > 7 and np.median(self.raw[ring][:, 0]) - np.median(self.raw[core][:, 0]) > 0.1:
                self.paint(core, np.array([0.1, 0, 0]))

    def stripes(self, fewest: int = 5, most: int = 9) -> None:
        """Long dark lines, if there are several: the longest, bold and with room between."""
        level = np.clip(self.raw[..., 0] * 255, 0, 255).astype(np.uint8)
        lines = cv2.morphologyEx(
            cv2.GaussianBlur(level, (0, 0), 1), cv2.MORPH_BLACKHAT, ellipse(17)
        )
        # What runs along the outline is the outline.
        middle = (
            cv2.erode(self.inside.astype(np.uint8), np.ones((21, 21), np.uint8), borderValue=1) > 0
        )
        for i, m in enumerate(self.parts):
            if m.sum() < 0.08 * self.area:
                continue
            n, line, stats, _ = cv2.connectedComponentsWithStats(
                ((lines > 38) & _inner(m, 9)).astype(np.uint8)
            )
            long = []
            for j in range(1, n):
                if stats[j, 4] >= 40 and (line == j)[middle].sum() > 0.4 * stats[j, 4]:
                    a, b = _box(line == j)
                    if b > 0.07 * SIZE and b > 2.6 * a:
                        long.append((b, j))
            drawn, count = np.zeros_like(m), 0
            for _, j in sorted(long, reverse=True):
                bold = cv2.dilate((line == j).astype(np.uint8), ellipse(5)) > 0
                if count < most and not (_around(bold, 15) | bold)[drawn].any():
                    drawn |= bold
                    count += 1
            if count >= fewest:
                base = self.colors[i]
                self.paint(drawn & m, [max(base[0] - 0.3, 0.1), *(base[1:] * 0.4)])

    def marked(self, keep: Arr) -> None:
        """What was marked by hand keeps a lighter and a darker color of its own."""
        fine = remove_texture(self.raw[nearest(self.inside)], 1.2, 2)
        for i in np.unique(self.where[keep & self.inside]):
            here = self.where == i
            usual, spot = np.median(self.raw[here], 0), here & keep
            off = spot & (distance(fine, usual) > 0.1)
            for side in (fine[..., 0] >= usual[0], fine[..., 0] < usual[0]):
                if (off & side).sum() > 12:
                    self.paint(off & side, np.median(fine[off & side], 0) * _VIVID)

    def join(self, most: int) -> tuple[Arr, Arr]:
        """Labels and colors, once alike colors that never touch have become one."""
        colors = np.array(self.colors)
        size = {i: int((self.where == i).sum()) for i in range(len(colors))}
        group = {i: i for i, n in size.items() if n}
        touch = set()
        for u, v in ((self.where[1:], self.where[:-1]), (self.where[:, 1:], self.where[:, :-1])):
            edge = (u != v) & (u >= 0) & (v >= 0)
            pairs, count = np.unique(np.stack([u[edge], v[edge]], 1), axis=0, return_counts=True)
            for (a, b), c in zip(pairs, count, strict=True):
                if c > 6 and float(distance(colors[a], colors[b])) > 0.03:
                    touch |= {(int(a), int(b)), (int(b), int(a))}
        while len(left := sorted(set(group.values()))) > min(2, most):
            near = {(group[a], group[b]) for a, b in touch}
            free = [(a, b) for k, a in enumerate(left) for b in left[:k] if (a, b) not in near]
            if not free and len(left) > most:  # as asked, even if two that touch become one
                free = [(a, b) for k, a in enumerate(left) for b in left[:k]]
            if not free:
                break
            gap, a, b = min((float(distance(colors[a], colors[b])), a, b) for a, b in free)
            if gap > 0.06 and len(left) <= most:
                break
            a, b = (a, b) if size[a] >= size[b] else (b, a)
            size[a] += size[b]
            group = {k: a if v == b else v for k, v in group.items()}
        labels = np.zeros((SIZE, SIZE), np.uint8)
        for k, to in group.items():
            labels[self.where == k] = left.index(to)
        return labels, colors[left]


def _stretch(colors: Arr, share: Arr) -> Arr:
    """Spread the light of the colors that count over the range a flat picture needs."""
    out, big = colors.copy(), share > 0.025
    if big.sum() < 2:
        return out
    low, high = out[big, 0].min(), out[big, 0].max()
    gain = np.clip(0.62 / max(high - low, 0.05), 1, 1.7)
    half = (high - low) * gain / 2
    middle = np.clip((low + high) / 2, 0.12 + half, max(0.95 - half, 0.12 + half))
    out[:, 0] = np.clip((out[:, 0] - (low + high) / 2) * gain + middle, 0.06, 0.97)
    return out


def parts_sheet(
    image: Arr,
    subject: Arr,
    masks: list[Arr],
    *,
    most: int = 7,
    detail: float = 0.5,
    keep: Arr | None = None,
) -> Sheet:
    """A sheet from a square uint8 photograph, a mask of its subject and masks of its parts.

    `most` is the number of colors in the subject; the ground has one more. More `detail`
    keeps smaller parts. `keep` is where something was marked by hand.
    """
    drawing = _Drawing(image, subject, masks, least=0.004 * 4 ** (1 - 2 * detail))
    drawing.first_colors()
    drawing.shade(image, subject)
    drawing.split_colors()
    drawing.head()
    drawing.round_eyes()
    drawing.stripes()
    if keep is not None:
        drawing.marked(keep)
    labels, colors = drawing.join(most)
    inside, raw = drawing.inside, drawing.raw
    share = np.bincount(labels[inside], minlength=len(colors)) / max(drawing.area, 1)
    colors = _stretch(colors, share)
    if not inside.all():
        inner = cv2.erode(inside.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=1) > 0
        rim = labels[inside & ~inner]
        edge = np.bincount(rim, minlength=len(colors)) / max(len(rim), 1)
        ground = _ground_color(np.median(raw[~inside], 0).astype(float), colors, edge)
        if (colors[:, 0] * share).sum() > 0.68 and ground[0] > 0.38:
            ground = np.array([0.38, *ground[1:]])  # a white subject stands on a darker one
        labels[~inside] = len(colors)
        colors = np.vstack([colors, ground])
    labels = _despeckle(labels, 60, keep)
    sheet = Sheet(labels, unoklab(colors), drawing.picture, ground=~inside)
    return replace(sheet.with_labels(labels), ground=~inside)
