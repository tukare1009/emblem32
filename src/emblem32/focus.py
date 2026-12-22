"""Where to spend attention: edges, chosen spots, and faces found by OpenCV."""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .arrays import Array

MAX_WEIGHT = 1000.0  # beyond this, one area would drown out the rest of the image
FACE_SHARE = 0.42  # face height as a share of the frame after zooming


@dataclass(frozen=True)
class FeatureSpot:
    """A place that deserves extra attention, in percent of the canvas."""

    x: float
    y: float
    radius: float = 6.0
    gain: float = 8.0

    def __post_init__(self) -> None:
        # Written so that NaN, which fails every comparison, is refused too.
        for name, low, high in (
            ("position", 0.0, 100.0),
            ("radius", 0.1, 100.0),
            ("gain", 0.0, MAX_WEIGHT),
        ):
            values = (self.x, self.y) if name == "position" else (getattr(self, name),)
            if not all(low <= value <= high for value in values):
                raise ValueError(f"a spot's {name} must be between {low:g} and {high:g}")

    @classmethod
    def parse(cls, text: str) -> "FeatureSpot":
        """Read "X,Y[,RADIUS[,GAIN]]"."""
        try:
            values = [float(part) for part in text.split(",")]
        except ValueError:
            values = []
        if not 2 <= len(values) <= 4:
            raise ValueError(f"expected X,Y[,RADIUS[,GAIN]], got {text!r}")
        return cls(*values)


def attention_map(target: Array, edge_strength: float, spots: Sequence[FeatureSpot]) -> Array:
    """Pixel weights (res, res, 1): 1 on flat areas, more on edges and around spots."""
    gy, gx = np.gradient(target.mean(axis=-1))
    edges = np.sqrt(gx * gx + gy * gy)
    edges = edges / max(float(edges.max()), 1e-6) * 255.0
    blurred = Image.fromarray(edges.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0))
    edges = np.asarray(blurred, dtype=np.float32)
    weight = 1.0 + edge_strength * (edges / max(float(edges.max()), 1e-6))
    res = target.shape[0]
    xx, yy = np.meshgrid(*[(np.arange(res, dtype=np.float32) + 0.5) / res] * 2)
    for spot in spots:
        squared = (xx - spot.x / 100) ** 2 + (yy - spot.y / 100) ** 2
        weight += spot.gain * np.exp(-squared / (2 * (spot.radius / 100) ** 2))
    result: Array = weight[..., None].astype(np.float32)
    return result


def _cascade(name: str) -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(str(files("cv2") / "data" / name))


def _find_face(gray: Array) -> tuple[int, int, int, int] | None:
    """The largest frontal face as (x, y, width, height)."""
    cascade = _cascade("haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.15, 5, minSize=(90, 90))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return int(x), int(y), int(w), int(h)


def face_spots(reference: Image.Image) -> list[FeatureSpot]:
    """Spots on the eyes and mouth of a square image's largest face, if it has one.

    The detector is trained on photographs of frontal faces and usually finds nothing
    in drawings.
    """
    size = reference.width
    gray = cv2.cvtColor(np.asarray(reference), cv2.COLOR_RGB2GRAY)
    face = _find_face(gray)
    if face is None:
        return []
    x, y, w, h = face
    eyes = _cascade("haarcascade_eye.xml").detectMultiScale(
        gray[y : y + int(h * 0.6), x : x + w], 1.1, 5, minSize=(int(w * 0.12),) * 2
    )

    def spot(px: float, py: float, radius: float, gain: float) -> FeatureSpot:
        return FeatureSpot(round(px / size * 100, 1), round(py / size * 100, 1), radius, gain)

    largest = sorted(eyes, key=lambda e: -int(e[2]) * int(e[3]))[:2]
    spots = [spot(x + ex + ew / 2, y + ey + eh / 2, 5.0, 10.0) for ex, ey, ew, eh in largest]
    if not spots:  # typical eye positions inside a face box
        spots = [spot(x + share * w, y + 0.42 * h, 5.0, 8.0) for share in (0.31, 0.69)]
    return [*spots, spot(x + 0.5 * w, y + 0.8 * h, 6.0, 6.0)]


def zoom_to_face(reference: Image.Image) -> tuple[Image.Image, float]:
    """Crop to head and shoulders if a face is small in the frame. Returns (image, zoom)."""
    size = reference.width
    face = _find_face(cv2.cvtColor(np.asarray(reference), cv2.COLOR_RGB2GRAY))
    if face is None:
        return reference, 1.0
    x, y, w, h = face
    side = min(int(h / FACE_SHARE), size)
    if side >= size * 0.92:
        return reference, 1.0
    left = int(min(max(x + w / 2.0 - side / 2.0, 0), size - side))
    top = int(min(max(y - 0.42 * h, 0), size - side))  # leaves room for hair
    crop = reference.crop((left, top, left + side, top + side))
    return crop.resize((size, size), Image.Resampling.LANCZOS), size / side
