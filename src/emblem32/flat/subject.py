"""Find the subject of a photograph.

The good way is a small network, U2-Net's `u2netp`, run by OpenCV. Its weights (4.6 MB,
Apache-2.0) are not part of this package: `fetch_model` gets them once, when asked, and
checks them. Without them, or with a box drawn by hand, GrabCut does the job alone.
"""

import hashlib
import os
import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .color import oklab
from .sheet import Arr, ellipse

MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
MODEL_SHA256 = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
NOT_IT = "the download is not the file that was expected; nothing was kept"
Box = tuple[float, float, float, float]  # left, top, right, bottom, in canvas widths


def cache_dir() -> Path:
    """Where downloads are kept; `EMBLEM32_CACHE` overrides it."""
    if chosen := os.environ.get("EMBLEM32_CACHE"):
        return Path(chosen)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "emblem32"


@cache
def _sound(path: Path, size: int, changed: int, sha256: str) -> bool:
    return hashlib.sha256(path.read_bytes()).hexdigest() == sha256


def model_path(sha256: str = MODEL_SHA256, name: str = "u2netp.onnx") -> Path | None:
    """A network's file, if it is here and whole; the subject finder unless told otherwise."""
    path = cache_dir() / name
    if not path.is_file():
        return None
    now = path.stat()
    return path if _sound(path, now.st_size, now.st_mtime_ns, sha256) else None


def download(url: str) -> bytes:
    """What lies at an address, over a connection whose certificate was checked."""
    try:
        with urllib.request.urlopen(url, timeout=60) as reply:
            data: bytes = reply.read()
            return data
    except urllib.error.URLError as error:
        # Windows installs a root certificate when one of its own programs first needs it, and
        # Python only sees those already there. The system's curl checks certificates as well.
        curl = shutil.which("curl")
        if curl is None or not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        patience = ["--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30"]
        command = [curl, "-fsSL", "--proto", "=https", *patience, "--", url]
        got = subprocess.run(command, capture_output=True, check=False)
        if got.returncode != 0:
            raise
        return got.stdout


def fetch_model(url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> Path:
    """Download the subject finder, check it, and keep it. Once is enough."""
    if (kept := model_path(sha256)) is not None:
        return kept
    return keep(download(url), "u2netp.onnx", sha256)


def keep(data: bytes, name: str, sha256: str) -> Path:
    """Save a download, if it is what was expected."""
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(NOT_IT)
    path = cache_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)
    return path


def _main_parts(mask: Arr, share: float) -> Arr:
    """Drop pieces much smaller than the largest one."""
    n, part, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros(mask.shape, np.uint8)
    keep = [i for i in range(1, n) if stats[i, 4] > share * stats[1:, 4].max()]
    return np.isin(part, keep).astype(np.uint8)


def _attached(image: Arr, mask: Arr, sure: Arr) -> Arr:
    """Small parts that touch the subject and look like nothing in the ground: a stem, a leaf."""
    size = mask.shape[0]
    far = cv2.dilate(mask, ellipse(9)) == 0
    if mask.sum() < 50 or far.sum() < 500:
        return np.zeros_like(mask)
    lab = cv2.bilateralFilter(image, 7, 30, 5)
    lab = oklab(lab).astype(np.float32) * np.array([1, 2, 2], np.float32)
    cv2.setRNGSeed(1)
    _, which, centers = cv2.kmeans(  # type: ignore[call-overload]
        lab[far], 8, None, (3, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS
    )
    common = np.bincount(which.ravel(), minlength=8) > 0.03 * far.sum()
    gap = np.sqrt(((lab[:, :, None] - centers[None, None, common]) ** 2).sum(-1)).min(-1)
    odd = ((gap > 0.10) | (sure > 0.5)) & (mask == 0)
    # What runs along the outline is only its fringe, so look past that. There, a part that
    # belongs to the subject hangs on by a narrow neck.
    rim = cv2.dilate(mask, ellipse(9)) > 0
    n, part, stats, _ = cv2.connectedComponentsWithStats((odd & ~rim).astype(np.uint8))
    neck = np.bincount(part[cv2.dilate(mask, ellipse(13)) > 0], minlength=n)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        inside = x > 0 and y > 0 and x + w < size and y + h < size
        if 0 < neck[i] < 3 * area**0.5 and inside and 0.015 < area / mask.sum() < 0.12:
            out[part == i] = 1
    out |= (cv2.dilate(out, ellipse(11)) > 0) & odd & rim
    return out


def _full_size(mask: Arr, image: Arr) -> Arr:
    size = (image.shape[1], image.shape[0])
    big = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    out: Arr = cv2.GaussianBlur(big, (0, 0), 2.3) > 0.5
    return out


def _grab(image: Arr, marks: Arr, rounds: int) -> Arr:
    """GrabCut from `marks`; 1 where the subject is."""
    cv2.setRNGSeed(1)
    cv2.grabCut(
        image, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), rounds, cv2.GC_INIT_WITH_MASK
    )  # type: ignore[call-overload]
    return np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)


@cache
def _network(path: Path) -> cv2.dnn.Net:
    return cv2.dnn.readNetFromONNX(str(path))


def by_network(image: Arr, path: Path) -> Arr:
    """The network's idea of the subject, with its outline moved onto the picture's own edges."""
    size = 320
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    x = small.astype(np.float32) / max(int(small.max()), 1)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    net = _network(path)
    net.setInput(x.transpose(2, 0, 1)[None])
    sure: Arr = np.asarray(net.forward(net.getUnconnectedOutLayersNames()[0]))[0, 0]
    sure = (sure - sure.min()) / (sure.max() - sure.min() + 1e-6)

    mask = (sure > 0.5).astype(np.uint8)
    marks = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    marks[(cv2.erode(mask, ellipse(13)) > 0) | (sure > 0.97)] = cv2.GC_FGD
    marks[cv2.dilate(mask, ellipse(13)) == 0] = cv2.GC_BGD
    if (marks == cv2.GC_FGD).sum() > 50 and (marks == cv2.GC_BGD).sum() > 50:
        cut = _grab(cv2.bilateralFilter(small, 7, 30, 5), marks, 3)
        if (cut & mask).sum() > 0.85 * (cut | mask).sum():
            mask = cut
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = _main_parts(mask, 0.06)
    return _full_size(mask | _attached(small, mask, sure), image)


def by_color(image: Arr, box: Box | None = None) -> tuple[Arr, float]:
    """The subject as what differs from the picture's border, and how sure that is, 0 to 1.

    With a `box`, everything outside it is ground.
    """
    size = 256
    small = cv2.bilateralFilter(
        cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA), 7, 30, 5
    )
    lab = oklab(small).astype(np.float32) * np.array([1, 2, 2], np.float32)
    inside = np.ones((size, size), bool)
    if box is None:
        inside[: size // 20] = inside[:, : size // 20] = inside[:, -(size // 20) :] = False
    else:
        left, top, right, bottom = (round(np.clip(v, 0, 1) * size) for v in box)
        inside[:] = False
        inside[top:bottom, left:right] = True
    cv2.setRNGSeed(1)
    _, which, centers = cv2.kmeans(  # type: ignore[call-overload]
        lab[~inside], 5, None, (3, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS
    )
    share = np.bincount(which.ravel(), minlength=5) / len(which)
    gap = np.sqrt(((lab[:, :, None] - centers[None, None]) ** 2).sum(-1))
    y, x = np.mgrid[:size, :size] / size
    out = np.hypot((x - 0.5) / 0.5, (y - 0.52) / 0.52)
    marks = np.full((size, size), cv2.GC_PR_FGD, np.uint8)
    if box is None:
        # A color common in the middle is not ground just because it touches the border.
        middle = np.bincount(gap.argmin(-1)[out < 0.45], minlength=5) / (out < 0.45).sum()
        ground = (share > 0.08) & (share > middle * 0.7)
        ground[share.argmax()] |= not ground.any()
        from_ground = gap[:, :, ground].min(-1)
        usual = np.percentile(from_ground[~inside], 80)
        stands_out = np.clip(from_ground / (3 * usual + 0.06), 0, 1) * np.clip(
            1.35 - out * 0.75, 0.15, 1
        )
        marks[stands_out <= 0.5] = cv2.GC_PR_BGD
        marks[(stands_out > 0.75) & (out < 0.7)] = cv2.GC_FGD
        marks[~inside & (from_ground < usual)] = cv2.GC_BGD
    else:
        marks[~inside] = cv2.GC_BGD
    if not (marks == cv2.GC_BGD).any() or not np.isin(marks, (1, 3)).any():
        return np.ones(image.shape[:2], bool), 0.0
    mask = _grab(small, marks, 6)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = _main_parts(mask, 0.08)
    if not mask.any():
        return np.ones(image.shape[:2], bool), 0.0
    wide = np.ones((9, 9), np.uint8)
    outside, within = (
        (cv2.dilate(mask, wide) > 0) & (mask == 0),
        (cv2.erode(mask, wide) == 0) & (mask > 0),
    )
    if not outside.any() or not within.any():
        return np.ones(image.shape[:2], bool), 0.0
    step = float(np.linalg.norm(np.median(lab[outside], 0) - np.median(lab[within], 0)))
    sure = min(1.0, step / 0.12) if 0.06 < mask.mean() < 0.9 else 0.0
    return _full_size(mask, image), sure


def find_subject(image: Arr, box: Box | None = None) -> Arr | None:
    """A mask of the subject at the picture's size, or None if there is no one clear subject."""
    path = model_path()
    if box is not None:
        mask, _ = by_color(image, box)
        if not 0 < mask.mean() < 0.99:  # nothing stood out in there, so take all of it
            h, w = image.shape[:2]
            mask = np.zeros((h, w), bool)
            left, top, right, bottom = box
            mask[round(top * h) : round(bottom * h), round(left * w) : round(right * w)] = True
        return mask
    if path is not None:
        mask = by_network(image, path)
    else:
        mask, sure = by_color(image)
        if sure < 0.6:
            return None
    return mask if 0.10 < mask.mean() < 0.93 else None
