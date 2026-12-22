"""Layers, how they composite, and how a candidate layer is scored."""

import math
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from .arrays import Array, to_array, to_image
from .shapes import SHAPE_IDS, render_mask

MAX_LAYERS = 32  # the game's limit
MAX_RES = 512  # images are reduced to this size first, so more would add nothing
BACKGROUND = "square-full"
OPACITIES = (0.25, 0.5, 0.75, 1.0)
MIN_SIZE, MAX_SIZE = 0.012, 0.95
# Small see-through shapes read as clutter, so only large ones may be translucent.
MIN_TRANSLUCENT_SIZE = 0.12

# Subjects are recognized by light and dark more than by hue, so the error adds a
# luminance term. It changes which shape wins, not that shape's best color.
LUMINANCE = np.array([0.299, 0.587, 0.114], dtype=np.float32)
LUMINANCE_WEIGHT = 1.5

STRUCTURE_END = 0.2  # share of the layers spent on large regions
FEATURE_END = 0.75  # then features; the rest is shading


@dataclass
class Layer:
    """One editor layer: a shape, its transform, and its color (0 to 255)."""

    shape: str
    cx: float
    cy: float
    sx: float  # half-extents: a layer of width 40% has sx = 0.2
    sy: float
    theta: float
    flip: bool = False
    outline: bool = False
    opacity: float = 1.0
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def mutated(
        self, rng: random.Random, shapes: list[str], amount: float = 1.0, outlines: bool = False
    ) -> "Layer":
        """A randomly changed copy.

        It gets a new shape, flip, outline or opacity, or a nudge to its position, size,
        angle or all three. `amount` scales the nudges. Small results are made opaque.
        """
        m = Layer(
            self.shape,
            self.cx,
            self.cy,
            self.sx,
            self.sy,
            self.theta,
            self.flip,
            self.outline,
            self.opacity,
        )
        roll = rng.random()
        if roll < 0.08:
            m.shape = rng.choice(shapes)
            return m
        if roll < 0.14:
            m.flip = not m.flip
            return m
        if roll < 0.16:
            if outlines:
                m.outline = not m.outline
                return m
            m.outline = False
        if roll < 0.20:
            step = OPACITIES.index(m.opacity) + rng.choice((-1, 1))
            m.opacity = OPACITIES[max(0, min(len(OPACITIES) - 1, step))]
        else:
            which = rng.randrange(4)  # move, scale, rotate, or all three
            if which in (0, 3):
                m.cx = min(1.1, max(-0.1, m.cx + rng.gauss(0, 0.04 * amount)))
                m.cy = min(1.1, max(-0.1, m.cy + rng.gauss(0, 0.04 * amount)))
            if which in (1, 3):
                m.sx = _clamp_size(m.sx * math.exp(rng.gauss(0, 0.2 * amount)))
                m.sy = _clamp_size(m.sy * math.exp(rng.gauss(0, 0.2 * amount)))
            if which in (2, 3):
                m.theta = (m.theta + rng.gauss(0, 0.3 * amount)) % (2 * math.pi)
        if m.opacity < 1.0 and min(m.sx, m.sy) < MIN_TRANSLUCENT_SIZE:
            m.opacity = 1.0
        return m


@dataclass
class SearchConfig:
    """Budgets shared by both engines. The candidate search fields are the CPU engine's."""

    layers: int = MAX_LAYERS
    res: int = 192  # working resolution
    seed: int = 0
    builder: str = "greedy"  # or "structure" (torch engine): paint large regions first
    outlines: bool = False  # allow outline-only shapes
    # Shapes the search may use. The background is always a full square.
    shapes: list[str] = field(default_factory=lambda: list(SHAPE_IDS))
    search_res: int = 96  # resolution of the random search
    n_random: int = 2500
    n_climb: int = 8  # candidates hill-climbed at search_res
    climb_steps: int = 180
    n_refine: int = 3  # of those, candidates climbed again at full resolution
    refine_steps: int = 120
    refine_passes: int = 4  # sweeps over the finished stack
    refine_pass_steps: int = 250

    def __post_init__(self) -> None:
        if not 1 <= self.layers <= MAX_LAYERS:
            raise ValueError(f"layers must be between 1 and {MAX_LAYERS}, got {self.layers}")
        if not 16 <= self.res <= MAX_RES:
            raise ValueError(f"res must be between 16 and {MAX_RES}, got {self.res}")
        if not self.shapes or not set(self.shapes) <= set(SHAPE_IDS):
            raise ValueError("shapes must name at least one shape, all from the library")


def _clamp_size(size: float) -> float:
    return min(MAX_SIZE, max(MIN_SIZE, size))


def phase_at(t: float) -> str:
    """Build phase for progress `t` in [0, 1]."""
    if t < STRUCTURE_END:
        return "structure"
    return "feature" if t < FEATURE_END else "polish"


def as_color(values: Array) -> tuple[float, float, float]:
    r, g, b = (float(v) for v in values)
    return r, g, b


def background(target: Array) -> Layer:
    """Layer 1: a full-canvas square in the target's mean color."""
    return Layer(BACKGROUND, 0.5, 0.5, 0.5, 0.5, 0.0, color=as_color(target.mean(axis=(0, 1))))


def layer_alpha(layer: Layer, res: int) -> Array:
    """The layer's mask times its opacity, shape (res, res, 1)."""
    mask = render_mask(
        layer.shape,
        layer.cx,
        layer.cy,
        layer.sx,
        layer.sy,
        layer.theta,
        res,
        layer.flip,
        layer.outline,
    )
    return mask[..., None] * layer.opacity


def composite(canvas: Array, alpha: Array, color: Array | tuple[float, float, float]) -> Array:
    return canvas * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha


def render_layers(layers: list[Layer], res: int) -> Array:
    """Composite the stack, bottom first, at any resolution. Values are 0 to 255."""
    canvas: Array = np.zeros((res, res, 3), dtype=np.float32)
    for layer in layers:
        canvas = composite(canvas, layer_alpha(layer, res), layer.color)
    return canvas


def full_error(canvas: Array, target: Array, weight: Array) -> float:
    """Weighted squared error in RGB plus the luminance term."""
    residual = canvas - target
    return float((weight * residual**2).sum()) + LUMINANCE_WEIGHT * float(
        (weight[..., 0] * (residual @ LUMINANCE) ** 2).sum()
    )


def score(
    canvas: Array, target: Array, layer: Layer, res: int, weight: Array
) -> tuple[float, Array | None]:
    """Error after adding `layer` on top, with its best color.

    The error is quadratic in the color, so the best color is a weighted least
    squares solution and the search only has to explore shape and placement. The
    color is None when the layer covers nothing.
    """
    alpha = layer_alpha(layer, res)
    covered = float((weight * alpha * alpha).sum())
    if covered < 1e-6:
        return math.inf, None
    base = canvas * (1.0 - alpha)
    color = np.clip(
        (weight * alpha * (target - base)).sum(axis=(0, 1)) / covered,
        0.0,
        255.0,
    )
    return full_error(base + color * alpha, target, weight), color


def blur_target(target: Array, radius: float) -> Array:
    """A soft target for the structure phase, so large shapes follow mass, not detail."""
    return to_array(to_image(target).filter(ImageFilter.GaussianBlur(radius)))


def downscale(target: Array, res: int) -> Array:
    return to_array(to_image(target).resize((res, res), Image.Resampling.LANCZOS))
