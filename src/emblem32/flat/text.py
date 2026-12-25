"""Writing in a picture, read and set again in the editor's own letters and digits.

The rest of the engine never uses a letter: a stray E in a tiger would look like a mistake.
Writing is found and read first, then painted out, so nothing else tries to draw it. The letters
go on top at the end, each a layer of its own.
"""

import itertools
import math
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from .color import distance, oklab, unoklab
from .outline import coverage, half_sizes
from .sheet import Arr, Sheet
from .subject import download, keep, model_path

_FROM = "https://huggingface.co/opencv/"
_FILES = {  # where each is, and the SHA-256 it must have
    "text_detection_en_ppocrv3_2023may.onnx": (
        "text_detection_ppocr/resolve/c299e81aedeaf5d4f741fccccea491fb32db005f/",
        "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587",
    ),
    "text_recognition_CRNN_EN_2021sep.onnx": (
        "text_recognition_crnn/resolve/6487ac545965a2c277aff293e2fdded8b0e6f9b9/",
        "a84b1f6e11a65c2d733cb0cc1f014aae3f99051e3f11447dc282faa678eee544",
    ),
}
_CHARACTERS = "0123456789abcdefghijklmnopqrstuvwxyz"
_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_SHAPE = {
    c: SHAPE_IDS.index(_DIGITS[int(c)] if c.isdigit() else f"letter-{c}") for c in _CHARACTERS
}
_SAYS = {i: c for c, i in _SHAPE.items()}
_WIDTH = {c: float(np.divide(*half_sizes()[SHAPE_IDS[i]])) for c, i in _SHAPE.items()}
_GAP = 0.12  # least space between two letters, as a share of their height
_SIDE = 736  # what the detector looks at
_TALL = 96  # height a line is straightened to
_LEAST = 0.045  # lower letters than this, as a share of the canvas, cannot be read at a glance
_PLAIN, _ALIKE = 0.5, 0.3  # how far the ink must look like the letters it was read as
_SURE = 0.98  # mean certainty of the characters of a line; windows and spokes reach 0.97


@dataclass(frozen=True)
class Line:
    """One line of writing: what it says, and a pose for each character."""

    says: str
    poses: tuple[Arr, ...]  # (x, y, half width, half height, angle, flip), in canvas widths
    color: Arr  # OKLab
    ink: Arr  # where it is in the picture
    sure: float = 1.0  # how certain the reading is
    match: float = 1.0  # how much the ink is like the editor's letters


def has_reader() -> bool:
    return all(model_path(sha, name) is not None for name, (_, sha) in _FILES.items())


def fetch_reader() -> None:
    """Download the two networks that find and read writing, check them, and keep them."""
    for name, (where, sha) in _FILES.items():
        if model_path(sha, name) is None:
            keep(download(_FROM + where + name), name, sha)


@lru_cache(maxsize=1)
def _networks(finder: str, reader: str) -> tuple[cv2.dnn.TextDetectionModel_DB, cv2.dnn.Net]:
    find = cv2.dnn.TextDetectionModel_DB(cv2.dnn.readNet(finder))
    find.setBinaryThreshold(0.3)
    find.setPolygonThreshold(0.5)
    find.setUnclipRatio(1.8)
    find.setMaxCandidates(60)
    deviation = 1 / 255 / np.array([0.229, 0.224, 0.225])
    find.setInputScale(deviation.tolist())
    find.setInputSize((_SIDE, _SIDE))
    find.setInputMean((123.675, 116.28, 103.53))
    return find, cv2.dnn.readNet(reader)


def _read(net: cv2.dnn.Net, line: Arr) -> tuple[str, float, list[float]]:
    """What a straightened line says, how sure that is, and where along it each character is."""
    grey = cv2.resize(
        cv2.cvtColor(line, cv2.COLOR_RGB2GRAY), (100, 32), interpolation=cv2.INTER_AREA
    )
    net.setInput(cv2.dnn.blobFromImage(grey, 1 / 127.5, (100, 32), 127.5))
    score = net.forward()[:, 0]
    score = np.exp(score - score.max(1, keepdims=True))
    score = score / score.sum(1, keepdims=True)
    best, sure = score.argmax(1), score.max(1)
    says, sureness, places = "", [], []
    start = 0
    for t in range(1, len(best) + 1):
        if t < len(best) and best[t] == best[start]:
            continue
        if best[start]:
            says += _CHARACTERS[best[start] - 1]
            sureness.append(float(sure[start:t].max()))
            places.append((start + t) / 2 / len(best))
        start = t
    return says, float(np.mean(sureness)) if says else 0.0, places


def _inks(line: Arr, tones: int) -> list[tuple[Arr, Arr]]:
    """Where the writing may be in a straightened line, with a rim of ground around it, and all
    that belongs to it, such as an outline in a third color."""
    lab = oklab(line).astype(np.float32)
    cv2.setRNGSeed(3)
    _, which, _ = cv2.kmeans(  # type: ignore[call-overload]
        lab.reshape(-1, 3), tones, None, (3, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS
    )
    which = which.reshape(line.shape[:2])
    rim = np.r_[which[0], which[-1], which[:, 0], which[:, -1]]
    ground = int(np.bincount(rim, minlength=tones).argmax())
    # An outline may be too thin for a tone of its own, so it is whatever is not ground.
    other = _inside(distance(lab, np.median(lab[which == ground], 0)) > 0.08)
    reach = np.ones((2 * (_TALL // 8) + 1,) * 2, np.uint8)
    out = []
    for i in range(tones):
        ink = _within(which == i, lab)
        if i != ground and ink.any():
            near = cv2.dilate(ink.astype(np.uint8), reach) > 0
            out.append((ink, ink | (other & near)))
    return out


def _inside(mask: Arr) -> Arr:
    """The parts of a mask that do not run off the line."""
    _, part = cv2.connectedComponents(mask.astype(np.uint8))
    ends = np.unique(np.r_[part[0], part[-1], part[:, 0], part[:, -1]])
    out: Arr = mask & ~np.isin(part, ends[ends > 0])
    return out


def _within(out: Arr, lab: Arr) -> Arr:
    """One color of a line without what runs in from beyond a sign."""
    if out.any():
        # What lies beyond the edge of a sign may be nearer to the ink than to the sign. It
        # runs off the line, and is not quite the ink's color.
        off = out & (distance(lab, np.median(lab[out], 0)) > 0.08)
        out = out & (~off | _inside(off))
    return out


def _characters(ink: Arr, places: list[float]) -> list[tuple[int, int, int, int]] | None:
    """The box (left, top, right, bottom) of each character, or nothing if one is missing."""
    high, wide = ink.shape
    count, part, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    solid = [
        i for i in range(1, count) if stats[i, 3] > 0.35 * high and stats[i, 4] > 0.02 * high**2
    ]
    if not solid:
        return None
    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[solid]]
    boxes.sort()
    if len(boxes) == len(places):
        return boxes
    # Some touch, or one is broken: cut half way between where the characters were read.
    kept = np.isin(part, solid)
    cuts = [0, *(round((a + b) / 2 * wide) for a, b in zip(places, places[1:], strict=False)), wide]
    out = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        y, x = np.nonzero(kept[:, a:b])
        if len(y) < 0.02 * high**2:
            return None
        out.append((a + int(x.min()), int(y.min()), a + int(x.max()) + 1, int(y.max()) + 1))
    return out


def _likeness(ink: Arr, boxes: list[tuple[int, int, int, int]], says: str) -> float:
    """How far the ink in each box overlaps the letter it was read as, on average."""
    out = []
    for (left, top, right, bottom), c in zip(boxes, says, strict=True):
        it = ink[top:bottom, left:right].astype(np.float32)
        have = cv2.resize(it, (64, 64), interpolation=cv2.INTER_AREA) > 0.5
        want = coverage(_SHAPE[c], np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0]), 64) > 0.5
        out.append(float((have & want).sum()) / (int((have | want).sum()) or 1))
    return float(np.mean(out))


def _set(
    old: list[tuple[int, int]], natural: list[float], tall: float
) -> list[tuple[float, float]] | None:
    """The middle and width of each letter, set word by word over the room the writing had.

    The editor's letters keep their own proportions and stand evenly, whatever the lettering
    in the picture was like. Nothing if they would be too narrow to read.
    """
    gaps = [b[0] - a[1] for a, b in zip(old, old[1:], strict=False)]
    usual = float(np.median(gaps)) if gaps else 0.0
    breaks = [i + 1 for i, g in enumerate(gaps) if g > usual + 0.2 * tall]
    words = list(zip([0, *breaks], [*breaks, len(old)], strict=True))
    room = [old[b - 1][1] - old[a][0] - (b - a - 1) * _GAP * tall for a, b in words]
    stretch = min(r / sum(natural[a:b]) for r, (a, b) in zip(room, words, strict=True))
    if stretch < 0.45:
        return None
    stretch = min(stretch, 1.4)
    out = []
    for a, b in words:
        widths = [n * stretch for n in natural[a:b]]
        spare = old[b - 1][1] - old[a][0] - sum(widths)
        gap = min(spare / max(b - a - 1, 1), max(0.3 * tall, usual))
        at = (old[a][0] + old[b - 1][1] - sum(widths) - gap * (b - a - 1)) / 2
        for width in widths:
            out.append((at + width / 2, width))
            at += width + gap
    return out


def _line(image: Arr, corners: Arr, net: cv2.dnn.Net) -> Line | None:
    size = len(image)
    low_left, top_left, top_right, _ = corners
    wide = float(np.linalg.norm(top_right - top_left))
    high = float(np.linalg.norm(low_left - top_left))
    if high < _LEAST * size or wide < 0.3 * high:
        return None
    long = max(round(_TALL * wide / high), 16)
    flat = np.array([[0, _TALL], [0, 0], [long, 0], [long, _TALL]], np.float32)
    move = cv2.getPerspectiveTransform(corners.astype(np.float32), flat)
    line = cv2.warpPerspective(image, move, (long, _TALL), borderMode=cv2.BORDER_REPLICATE)
    says, sure, places = _read(net, line)
    if not says or sure < _SURE:
        return None
    best = None
    for tones in (2, 3):
        for ink, whole in _inks(line, tones):
            boxes = _characters(ink, places)
            if boxes is None:
                continue
            match = _likeness(ink, boxes, says)
            if best is None or match > best[0] + 0.1:
                best = match, ink, whole, boxes
        if best is not None and best[0] > _PLAIN:
            break  # else the letters may have an outline, or share a color with something
    if best is None or best[0] < _ALIKE:
        return None
    match, ink, whole, boxes = best
    # One line has one height. Capitals are all there is, so small letters become them.
    top = float(np.percentile([b[1] for b in boxes], 25))
    bottom = float(np.percentile([b[3] for b in boxes], 75))
    if (bottom - top) / _TALL * high < _LEAST * size:
        return None
    tall = bottom - top
    placed = _set([(b[0], b[2]) for b in boxes], [_WIDTH[c] * tall for c in says], tall)
    if placed is None:
        return None
    back = np.linalg.inv(move)
    along = (top_right - top_left) / wide
    turn = math.atan2(along[1], along[0])
    poses = []
    for across, width in placed:
        middle = back @ np.array([across, (top + bottom) / 2, 1])
        x, y = middle[:2] / middle[2] / size
        half = width / 2 / _TALL * high / size, tall / 2 / _TALL * high / size
        poses.append(np.array([x, y, *half, turn, 0.0]))
    core = cv2.erode(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    color = np.median(oklab(line)[core if core.sum() > 30 else ink], 0)
    where = cv2.warpPerspective(
        whole.astype(np.uint8) * 255, back, (size, size), flags=cv2.INTER_LINEAR
    )
    return Line(says, tuple(poses), color, where > 60, sure, match)


def _in_line(one: Line, word: Line) -> bool:
    """Whether a character has the height of a word and stands just before or after it."""
    it, ends = one.poses[0], (word.poses[0], word.poses[-1])
    tall, turn = 2 * ends[0][3], ends[0][4]
    if not 0.75 < 2 * it[3] / tall < 1.33:
        return False
    off = min((it[:2] - e[:2] for e in ends), key=lambda d: float(np.hypot(*d)))
    along = off[0] * math.cos(turn) + off[1] * math.sin(turn)
    across = off[1] * math.cos(turn) - off[0] * math.sin(turn)
    return bool(abs(along) < 2.5 * tall and abs(across) < 0.3 * tall)


def find_writing(image: Arr, most: int) -> list[Line]:
    """The lines in a square uint8 picture that can be read for sure, largest first, with at
    most `most` characters between them."""
    files = [model_path(sha, name) for name, (_, sha) in _FILES.items()]
    if None in files:
        return []
    find, net = _networks(*map(str, files))
    size = len(image)
    small = cv2.resize(image, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA)
    found, _ = find.detect(small[..., ::-1].copy())
    lines = [_line(image, np.asarray(q, float) * size / _SIDE, net) for q in found]
    read = [v for v in lines if v]
    words = [v for v in read if len(v.says) > 1]
    # One stroke alone is too easily an I or a 1, unless it stands in line with a word.
    words += [v for v in read if len(v.says) == 1 and any(_in_line(v, w) for w in words)]
    out, left = [], most
    for line in sorted(words, key=lambda v: -v.poses[0][3]):
        if len(line.says) <= left:
            out.append(line)
            left -= len(line.says)
    return out


def without_writing(image: Arr, lines: list[Line]) -> Arr:
    """The picture as if the lines had never been written on it."""
    size = len(image)
    ink = cv2.dilate(
        np.any([v.ink for v in lines], 0).astype(np.uint8),
        np.ones((max(size // 100, 3),) * 2, np.uint8),
    )
    small = min(size, 512)
    shape = (small, small)
    rough = cv2.inpaint(
        cv2.resize(image, shape, interpolation=cv2.INTER_AREA),
        cv2.resize(ink, shape, interpolation=cv2.INTER_NEAREST), 4, cv2.INPAINT_TELEA,
    )  # fmt: skip
    out: Arr = np.where(ink[..., None] > 0, cv2.resize(rough, (size, size)), image)
    return out


def written(sheet: Sheet) -> str:
    """What the letters on a sheet say, word by word."""
    marks = [(_SAYS[shape], pose) for shape, pose, _ in sheet.marks if shape in _SAYS]
    if not marks:
        return ""
    # How far each letter stands from the one before, and nothing where a new line begins.
    gaps: list[float | None] = []
    for (_, a), (_, b) in zip(marks, marks[1:], strict=False):
        x, y = b[:2] - a[:2]
        along = x * math.cos(a[4]) + y * math.sin(a[4])
        across = y * math.cos(a[4]) - x * math.sin(a[4])
        same = np.allclose(a[3:5], b[3:5]) and along > 0 and abs(across) < 0.5 * a[3]
        gaps.append((along - a[2] - b[2]) / a[3] if same else None)
    out, usual = marks[0][0], 0.0
    for i, ((c, _), gap) in enumerate(zip(marks[1:], gaps, strict=True)):
        if i == 0 or gaps[i - 1] is None:
            line = list(itertools.takewhile(lambda g: g is not None, gaps[i:]))
            usual = float(np.median(np.array(line, float))) if line else 0.0
        out += c if gap is not None and gap < usual + 0.45 else " " + c
    return out.upper()


def with_writing(sheet: Sheet, lines: list[Line], most: int = 0) -> Sheet:
    """The sheet with the lines on top, a layer for each character, in `most` colors if any."""
    size, palette = len(sheet.labels), sheet.palette
    labels, marks = sheet.labels.copy(), list(sheet.marks)
    for line in lines:
        poses = [np.r_[np.round(p[:2], 3), np.round(p[2:4], 3), p[4:]] for p in line.poses]
        covers = [coverage(_SHAPE[c], p, size) > 0.5 for c, p in zip(line.says, poses, strict=True)]
        beneath = oklab(palette)[sheet.labels[np.any(covers, 0)]]
        ground = np.median(beneath, 0) if len(beneath) else np.zeros(3)
        color = line.color.copy()
        # What is written must be seen, whatever has become of the ground.
        if abs(color[0] - ground[0]) < 0.25 and float(distance(color, ground)) < 0.3:
            up = color[0] >= ground[0] if ground[0] < 0.75 else False
            color[0] = np.clip(ground[0] + (0.35 if up else -0.35), 0.05, 0.97)
        gaps = distance(oklab(palette), color)
        index = int(gaps.argmin())
        used = np.unique([*np.unique(labels), *(m[2] for m in marks)])
        if most and len(used) + (gaps[index] > 0.05 or index not in used) > most:
            # No color to spare: of those there are, the one that is seen best.
            index = int(used[distance(oklab(palette)[used], ground).argmax()])
        elif gaps[index] > 0.05:
            palette, index = np.vstack([palette, unoklab(color[None])]), len(palette)
        for c, pose, cover in zip(line.says, poses, covers, strict=True):
            labels[cover] = index
            marks.append((_SHAPE[c], pose, index))
    under = sheet.labels if sheet.under is None else sheet.under
    return replace(sheet, labels=labels, palette=palette, marks=tuple(marks), under=under)
