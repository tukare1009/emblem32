import functools
from collections.abc import Iterator

import numpy as np
import pytest
from PIL import Image, ImageDraw

from emblem32 import raster, torch_search
from emblem32.arrays import Array


@pytest.fixture
def scene() -> Image.Image:
    """A flat 512 x 512 picture: a pale disc and a dark bar on teal."""
    image = Image.new("RGB", (512, 512), "#1f5c66")
    draw = ImageDraw.Draw(image)
    draw.ellipse((130, 90, 380, 340), fill="#f0d9a8")
    draw.rectangle((90, 380, 430, 440), fill="#3a2230")
    return image


@pytest.fixture
def target(scene: Image.Image) -> Array:
    small = scene.resize((48, 48), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float32)


@pytest.fixture(autouse=True, scope="session")
def shared_textures() -> Iterator[None]:
    """Build the shape textures once: they never change and take seconds to make."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch_search, "build_textures", functools.cache(raster.build_textures))
        yield
