"""Load an image and flatten it to a few solid regions.

Thirty-two flat shapes cannot draw a gradient, so matching one wastes layers. The
search therefore works from a flattened copy. Art that is already flat only has its
palette reduced. Anything else is redrawn as polygons in a small palette.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .arrays import Array, to_array

SIZE = 512
LONGEST = 2400  # larger pictures are scaled down to this first
FLAT_SHARE = 0.65  # share of pixels without a gradient that makes an image "flat"


def load_image(path: str | Path) -> Image.Image:
    """Open an image file and normalize it."""
    try:
        with Image.open(path) as source:
            return normalize(source)
    except Image.DecompressionBombError as error:
        raise OSError(f"{path} has too many pixels to open safely") from error


def normalize(image: Image.Image) -> Image.Image:
    """The image as RGB, turned upright, with any transparency placed on white."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):  # 16 bits a pixel, which convert() would cut off at 255
        gray = np.clip(np.asarray(image).astype(np.int64), 0, 65535)
        shift = 8 if image.mode != "I" or gray.max() > 255 else 0
        image = Image.fromarray((gray >> shift).astype(np.uint8))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("RGB")


def window(w: int, h: int) -> tuple[int, int, int]:
    """The left, top and side of the square to keep of a picture this wide and high.

    Tall pictures keep the part near the top, where a portrait's face usually is.
    """
    side = min(w, h)
    return (w - side) // 2, int(0.03 * h) if h > w * 1.15 else (h - side) // 2, side


def square(image: Image.Image) -> Image.Image:
    """The image cropped square and scaled to 512 x 512."""
    left, top, side = window(*image.size)
    return cut(image, left, top, side)


def cut(image: Image.Image, left: int, top: int, side: int) -> Image.Image:
    """A square window of the image, scaled to 512 x 512."""
    return image.crop((left, top, left + side, top + side)).resize(
        (SIZE, SIZE), Image.Resampling.LANCZOS
    )


def within_reason(image: Image.Image) -> Image.Image:
    """The image itself, or a smaller copy if it is very large."""
    if max(image.size) <= LONGEST:
        return image
    image = image.copy()
    image.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    return image


def is_flat(image: Image.Image) -> bool:
    """True if most of the image has no gradient, as in cartoons and logos."""
    gy, gx = np.gradient(to_array(image).mean(-1))
    return float((np.sqrt(gx * gx + gy * gy) < 1.5).mean()) >= FLAT_SHARE


def reduce_palette(image: Image.Image, colors: int, smoothing: int = 1) -> Image.Image:
    """Quantize to `colors` and remove speckle, keeping small features."""
    for _ in range(smoothing):
        image = image.filter(ImageFilter.ModeFilter(7))
    image = image.filter(ImageFilter.GaussianBlur(1.0))
    quantized = image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, kmeans=colors)
    palette = np.array(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)[:colors]
    # A majority vote on palette indices cannot create colors outside the palette.
    indices = Image.fromarray(np.asarray(quantized, dtype=np.uint8))
    indices = indices.filter(ImageFilter.ModeFilter(5)).filter(ImageFilter.ModeFilter(5))
    return Image.fromarray(palette[np.clip(np.asarray(indices), 0, len(palette) - 1)])


def _kmeans(samples: Array, colors: int) -> tuple[Array, Array]:
    """(label per sample, center per color)."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(
        np.ascontiguousarray(samples),
        colors,
        None,  # type: ignore[call-overload]
        criteria,
        4,
        cv2.KMEANS_PP_CENTERS,
    )
    return np.asarray(labels), np.asarray(centers)


def _smooth(image: Image.Image, saturation: float) -> Array:
    """Strong edge-preserving smoothing and a little more saturation, as BGR."""
    bgr: Array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    for _ in range(3):
        bgr = cv2.bilateralFilter(bgr, 9, 60, 9)
    bgr = cv2.pyrMeanShiftFiltering(bgr, sp=18, sr=40, maxLevel=2)
    bgr = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv: Array = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _components(mask: Array) -> list[tuple[int, Array]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [
        (int(stats[i, cv2.CC_STAT_AREA]), (labels == i).astype(np.uint8)) for i in range(1, count)
    ]


def redraw_as_polygons(
    image: Image.Image,
    colors: int = 14,
    seed: int = 0,
    saliency: Array | None = None,
    detail: float = 0.025,
    saturation: float = 1.35,
    min_area: float = 0.0012,
    max_regions: int = 48,
) -> Image.Image:
    """Redraw a 512 x 512 image as flat polygons, painted large to small.

    `saliency` (512, 512, in [0, 1]) marks what matters. There, colors count for
    more in the palette, small regions survive and outlines keep more points.
    `detail` is the outline tolerance as a share of its length.
    """
    cv2.setRNGSeed(
        seed % 2**31
    )  # OpenCV takes a C int; the palette's starting centers are the only random part
    bgr = _smooth(image, saturation)
    pixels = bgr.reshape(-1, 3).astype(np.float32)
    if saliency is None:
        found, centers = _kmeans(pixels, colors)
        labels: Array = found.reshape(SIZE, SIZE).astype(np.uint8)
    else:
        chance = 1.0 + 4.0 * saliency.reshape(-1)
        picks = np.random.default_rng(seed).choice(
            len(pixels), size=len(pixels) // 2, p=chance / chance.sum()
        )
        _, centers = _kmeans(pixels[picks], colors)
        distance = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = distance.argmin(1).astype(np.uint8).reshape(SIZE, SIZE)
    centers = centers.astype(np.uint8)
    clean: Array = np.asarray(cv2.medianBlur(labels, 7))
    labels = clean if saliency is None else np.where(saliency > 0.45, labels, clean)

    def element(size: int) -> Array:
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    smallest = int(min_area * SIZE * SIZE)
    regions: list[tuple[int, int, Array]] = []
    fine: list[tuple[int, int, Array]] = []
    for k in range(colors):
        mask = (labels == k).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element(5))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, element(5))
        regions += [(area, k, m) for area, m in _components(closed) if area >= smallest]
        if saliency is not None:
            gentle = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element(3))
            fine += [
                (area, k, m)
                for area, m in _components(gentle)
                if smallest * 0.12 <= area < smallest and float(saliency[m > 0].mean()) >= 0.4
            ]
    regions.sort(key=lambda r: -r[0])
    fine.sort(key=lambda r: -r[0])
    regions = sorted(regions[:max_regions] + fine[:16], key=lambda r: -r[0])

    out = centers[clean].copy()  # shows through any gap between polygons
    for _, k, mask in regions:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tolerance = detail
        if saliency is not None:
            tolerance *= 1.0 - 0.6 * float(saliency[mask > 0].mean())
        polygons = [cv2.approxPolyDP(c, tolerance * cv2.arcLength(c, True), True) for c in contours]
        polygons = [p for p in polygons if len(p) >= 3]
        if polygons:
            cv2.fillPoly(out, polygons, tuple(int(v) for v in centers[k]))
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
