"""OKLab, a color space where equal steps look about equal.

Björn Ottosson, https://bottosson.github.io/posts/oklab/ (public domain).
"""

from typing import Any

import numpy as np

Arr = np.ndarray[Any, Any]

_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_FROM_LMS = np.linalg.inv(_TO_LMS)
_FROM_LAB = np.linalg.inv(_TO_LAB)

# A step in hue shows a little more than the same step in lightness.
WEIGHTS = np.array([1.0, 1.5, 1.5])


def oklab(rgb: Arr) -> Arr:
    """sRGB in [0, 255] to OKLab."""
    c = np.asarray(rgb, np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    out: Arr = np.cbrt(linear @ _TO_LMS.T) @ _TO_LAB.T
    return out


def unoklab(lab: Arr) -> Arr:
    """OKLab to whole sRGB values in [0, 255], clipped to what a screen can show."""
    lms = (np.asarray(lab) @ _FROM_LAB.T) ** 3
    linear = np.clip(lms @ _FROM_LMS.T, 0, 1)
    c = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    out: Arr = np.clip(np.round(c * 255), 0, 255)
    return out


def distance(a: Arr, b: Arr) -> Arr:
    """How different OKLab colors look; broadcasts."""
    out: Arr = np.sqrt((((a - b) * WEIGHTS) ** 2).sum(-1))
    return out
