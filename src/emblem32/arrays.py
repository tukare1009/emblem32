"""Array alias and conversions between float arrays and images."""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Array = NDArray[Any]


def to_image(canvas: Array) -> Image.Image:
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


def to_array(image: Image.Image) -> Array:
    return np.asarray(image, dtype=np.float32)
