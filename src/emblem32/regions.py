"""Find connected regions and describe each by its position, size and angle."""

import math
from collections import deque
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from PIL import Image

from .arrays import Array, to_image


class Fit(NamedTuple):
    """A placement for a shape that should cover a region. Sizes are half-extents."""

    score: float
    cx: float
    cy: float
    sx: float
    sy: float
    theta: float


class Region(NamedTuple):
    area: float  # share of the canvas
    fit: Fit
    mask: Array  # (res, res), 0 or 1


def fit_pixels(pixels: list[tuple[int, int]], res: int, score: float) -> Fit:
    """Centroid, half-extents and angle of a pixel set, from its second moments."""
    ys = np.array([p[0] for p in pixels], np.float32) / res
    xs = np.array([p[1] for p in pixels], np.float32) / res
    covariance = np.cov(np.stack([xs, ys])) + 1e-8 * np.eye(2)
    values, vectors = np.linalg.eigh(covariance)
    half = [min(max(2.0 * math.sqrt(max(float(v), 1e-8)), 0.02), 0.9) for v in values]
    theta = math.atan2(vectors[1, 1], vectors[0, 1])
    return Fit(score, float(xs.mean()), float(ys.mean()), half[1], half[0], theta)


def _components(labels: Array) -> Iterator[tuple[int, list[tuple[int, int]]]]:
    """Yield (label, pixels) for each 4-connected run of equal labels, in scan order."""
    height, width = labels.shape
    grid = labels.tolist()
    seen = [[False] * width for _ in range(height)]
    for y0 in range(height):
        for x0 in range(width):
            if seen[y0][x0]:
                continue
            label = grid[y0][x0]
            queue = deque([(y0, x0)])
            seen[y0][x0] = True
            pixels = []
            while queue:
                y, x = queue.popleft()
                pixels.append((y, x))
                for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and not seen[ny][nx]
                        and grid[ny][nx] == label
                    ):
                        seen[ny][nx] = True
                        queue.append((ny, nx))
            yield label, pixels


def color_regions(target: Array, colors: int = 16, max_regions: int = 40) -> list[Region]:
    """The target's flat color regions, largest first."""
    res = target.shape[0]
    quantized = to_image(target).quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, kmeans=colors
    )
    regions = []
    for _, pixels in _components(np.asarray(quantized, dtype=np.int32)):
        area = len(pixels) / (res * res)
        if area < 0.0008 or len(pixels) < 2:
            continue
        mask = np.zeros((res, res), dtype=np.float32)
        mask[tuple(np.array(pixels).T)] = 1.0
        regions.append(Region(area, fit_pixels(pixels, res, area), mask))
    regions.sort(key=lambda r: -r.area)
    return regions[:max_regions]


def residual_regions(
    canvas: Array, target: Array, weight: Array, max_regions: int = 6
) -> list[Fit]:
    """Regions where the canvas is still wrong, largest total error first."""
    low = 96
    residual = (weight * (canvas - target) ** 2).sum(-1).astype(np.float32)
    small = np.asarray(Image.fromarray(residual).resize((low, low), Image.Resampling.BILINEAR))
    wrong = small > max(float(small.mean()) * 2.0, 1e-3)
    fits = [
        fit_pixels(pixels, low, float(small[tuple(np.array(pixels).T)].sum()))
        for label, pixels in _components(wrong)
        if label and len(pixels) >= 6
    ]
    fits.sort(reverse=True)
    return fits[:max_regions]
