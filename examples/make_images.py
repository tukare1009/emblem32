"""Draw the example images. Everything here is generated; no photo or artwork is used.

python examples/make_images.py [outdir]
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 512
SCALE = 4  # drawn large, then reduced, for smooth edges
Points = list[tuple[float, float]]


def _canvas(color: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (SIZE * SCALE, SIZE * SCALE), color)
    return image, ImageDraw.Draw(image)


def _pts(points: Points) -> Points:
    return [(x * SCALE, y * SCALE) for x, y in points]


def _box(cx: float, cy: float, rx: float, ry: float) -> tuple[float, float, float, float]:
    return ((cx - rx) * SCALE, (cy - ry) * SCALE, (cx + rx) * SCALE, (cy + ry) * SCALE)


def _finish(image: Image.Image) -> Image.Image:
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def fox() -> Image.Image:
    """A flat, symmetric fox head."""
    image, draw = _canvas("#1f5c66")

    def both(points: Points, color: str) -> None:
        draw.polygon(_pts(points), fill=color)
        draw.polygon(_pts([(SIZE - x, y) for x, y in points]), fill=color)

    both([(84, 52), (76, 262), (226, 182)], "#d9622b")
    both([(108, 104), (106, 214), (182, 172)], "#3a2230")
    draw.polygon(_pts([(76, 250), (190, 160), (322, 160), (436, 250), (256, 446)]), fill="#e8763a")
    both([(76, 250), (196, 292), (256, 446)], "#f7ead6")
    draw.polygon(_pts([(256, 190), (206, 300), (256, 420), (306, 300)]), fill="#d9622b")
    for x in (178, 334):
        draw.ellipse(_box(x, 268, 25, 21), fill="#f7ead6")
        draw.ellipse(_box(x, 270, 14, 16), fill="#241820")
    draw.ellipse(_box(256, 432, 31, 23), fill="#241820")
    return _finish(image)


def lighthouse() -> Image.Image:
    """A flat night scene with a few large shapes and some small ones."""
    image, draw = _canvas("#1c2748")
    draw.ellipse(_box(410, 96, 42, 42), fill="#f4e7b8")
    draw.polygon(_pts([(262, 118), (0, 36), (0, 188)]), fill="#e3c766")
    draw.rectangle((0, 392 * SCALE, SIZE * SCALE, SIZE * SCALE), fill="#2f7f93")
    draw.polygon(_pts([(112, 512), (168, 400), (270, 372), (396, 404), (470, 512)]), fill="#3b3440")
    draw.polygon(_pts([(232, 150), (304, 150), (330, 392), (206, 392)]), fill="#f2ede4")
    draw.polygon(_pts([(226, 204), (310, 204), (317, 268), (219, 268)]), fill="#c8403a")
    draw.polygon(_pts([(213, 326), (323, 326), (330, 392), (206, 392)]), fill="#c8403a")
    draw.rectangle(tuple(v * SCALE for v in (238, 92, 298, 150)), fill="#f6d65a")
    draw.rectangle(tuple(v * SCALE for v in (222, 144, 314, 158)), fill="#3b3440")
    draw.polygon(_pts([(230, 94), (268, 52), (306, 94)]), fill="#c8403a")
    return _finish(image)


def _grain(rgb: np.ndarray, amount: float, seed: int) -> Image.Image:
    noise = np.random.default_rng(seed).normal(0, amount, (SIZE, SIZE, 1))
    return Image.fromarray(np.clip(rgb + noise, 0, 255).astype(np.uint8))


def balloon() -> Image.Image:
    """A shaded hot-air balloon on a graded sky, with grain like a photo."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    top, bottom = np.array([92, 150, 205.0]), np.array([240, 214, 178.0])
    rgb = top + (bottom - top) * (yy / SIZE)[..., None]
    hills = 430 + 22 * np.sin(xx / 70) + 10 * np.sin(xx / 23)
    ground = np.array([88, 122, 84.0]) - 40 * ((yy - 400) / 112)[..., None]
    rgb = np.where((yy > hills)[..., None], ground, rgb)

    # The envelope: a circle that narrows to a throat, striped along its meridians.
    cx, cy, radius = 256.0, 196.0, 142.0
    half = np.where(
        yy <= cy + 40,
        np.sqrt(np.clip(radius**2 - (yy - cy) ** 2, 0, None)),
        np.interp(yy, [cy + 40, cy + 176], [np.sqrt(radius**2 - 40.0**2), 30.0]),
    )
    inside = (np.abs(xx - cx) < half) & (yy > cy - radius) & (yy < cy + 176)
    across = np.clip((xx - cx) / np.maximum(half, 1), -1, 1)
    stripe = (np.floor((np.arcsin(across) / np.pi + 0.5) * 5) % 2).astype(bool)
    skin = np.where(stripe[..., None], np.array([242, 226, 196.0]), np.array([204, 62, 52.0]))
    light = 1.06 - 0.42 * np.clip((across + 0.35) / 1.35, 0, 1) ** 2
    rgb = np.where(inside[..., None], skin * light[..., None], rgb)

    basket = (np.abs(xx - cx) < 27) & (yy > 398) & (yy < 440)
    rgb = np.where(basket[..., None], np.array([120, 78, 46.0]) - 0.6 * (xx - cx)[..., None], rgb)
    for side in (-1, 1):
        rope = (np.abs(xx - cx - side * 26) < 2) & (yy >= 370) & (yy <= 400)
        rgb = np.where(rope[..., None], np.array([70, 50, 40.0]), rgb)
    soft = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    soft = soft.filter(ImageFilter.GaussianBlur(0.8))
    return _grain(np.asarray(soft, dtype=np.float64), 5.0, seed=1)


def pear() -> Image.Image:
    """A lit pear on a table: soft shading, a cast shadow and grain."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    wall = np.array([74, 92, 112.0]) + 46 * np.exp(-((xx - 130) ** 2 + (yy - 90) ** 2) / 52000)[
        ..., None
    ] * np.array([1.0, 0.95, 0.8])
    table = np.array([150, 104, 68.0]) - 0.22 * (yy - 372)[..., None]
    rgb = np.where((yy > 372)[..., None], table, wall)
    shadow = np.exp(-((((xx - 318) / 150) ** 2 + ((yy - 428) / 26) ** 2) ** 2))
    rgb = rgb * (1 - 0.55 * shadow * (yy > 372))[..., None]

    # A smooth union of two spheres gives the body and the normals to light it.
    height = np.zeros((SIZE, SIZE))
    for cx, cy, r in ((256.0, 322.0, 112.0), (256.0, 190.0, 62.0)):
        height = np.maximum(height, np.clip(r**2 - (xx - cx) ** 2 - (yy - cy) ** 2, 0, None))
    neck = np.interp(yy, [190, 250, 322], [62, 78, 112]) * ((yy >= 190) & (yy <= 322))
    height = np.maximum(height, np.clip(neck**2 - (xx - 256) ** 2, 0, None))
    body = height > 0
    z = np.sqrt(height)
    kernel = np.exp(-0.5 * (np.arange(-18, 19) / 6) ** 2)
    kernel /= kernel.sum()
    soft_z = z
    for axis in (0, 1):
        soft_z = np.apply_along_axis(np.convolve, axis, soft_z, kernel, mode="same")
    gy, gx = np.gradient(soft_z)
    norm = np.sqrt(gx**2 + gy**2 + 1)
    lit = np.clip((0.55 * gx + 0.55 * gy + 0.63) / norm, 0, 1)
    color = np.array([88, 96, 30.0]) + lit[..., None] * np.array([132, 110, 42.0])
    color += 90 * (lit[..., None] ** 24)
    rgb = np.where(body[..., None], color, rgb)

    picture = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    draw.line([(258, 134), (266, 104), (284, 78)], fill="#4a3322", width=11, joint="curve")
    draw.polygon([(270, 104), (318, 62), (384, 74), (334, 112)], fill="#4f7a34")
    picture = picture.filter(ImageFilter.GaussianBlur(0.8))
    return _grain(np.asarray(picture, dtype=np.float64), 5.0, seed=2)


IMAGES: dict[str, Callable[[], Image.Image]] = {
    "fox": fox,
    "lighthouse": lighthouse,
    "balloon": balloon,
    "pear": pear,
}


def main(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name, make in IMAGES.items():
        make().save(outdir / f"{name}.png", optimize=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "images")
