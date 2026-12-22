"""The CPU engine: a greedy build, one layer at a time, then two whole-stack passes.

For each layer it samples random candidates at low resolution, hill-climbs the
best few, climbs the best of those again at full resolution and keeps the winner.
`refine_stack` and `solve_colors` also finish the torch engine's builds.
"""

import math
import random
from collections.abc import Callable

import numpy as np
from PIL import Image

from .arrays import Array
from .layers import (
    MIN_TRANSLUCENT_SIZE,
    Layer,
    SearchConfig,
    as_color,
    background,
    blur_target,
    composite,
    downscale,
    full_error,
    layer_alpha,
    phase_at,
    render_layers,
    score,
)

Progress = Callable[[int, int, Array], None]  # layers so far, layer limit, canvas


def _random_layer(
    rng: random.Random,
    shapes: list[str],
    t: float,
    position: tuple[float, float] | None,
    outlines: bool,
) -> Layer:
    """A random candidate: large and opaque early, small later, sometimes translucent last."""
    phase = phase_at(t)
    opacity = 1.0
    if phase == "structure":
        lo, hi = 0.15, 0.65
    elif phase == "feature":
        lo, hi = 0.02, 0.25
    else:
        lo, hi = 0.02, 0.45
        opacity = rng.choice((1.0, 1.0, 0.75, 0.5))
    cx, cy = position if position is not None else (rng.uniform(0, 1), rng.uniform(0, 1))
    sx = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    sy = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    if opacity < 1.0 and min(sx, sy) < MIN_TRANSLUCENT_SIZE:
        opacity = 1.0
    return Layer(
        shape=rng.choice(shapes),
        cx=cx,
        cy=cy,
        sx=sx,
        sy=sy,
        theta=rng.uniform(0, 2 * math.pi),
        flip=rng.random() < 0.5,
        outline=outlines and rng.random() < 0.06,
        opacity=opacity,
    )


def _climb(
    canvas: Array,
    target: Array,
    layer: Layer,
    error: float,
    res: int,
    steps: int,
    rng: random.Random,
    config: SearchConfig,
    weight: Array,
) -> tuple[float, Layer]:
    for step in range(steps):
        amount = 1.0 - 0.7 * step / steps
        mutant = layer.mutated(rng, config.shapes, amount, config.outlines)
        mutant_error, _ = score(canvas, target, mutant, res, weight)
        if mutant_error < error:
            error, layer = mutant_error, mutant
    return error, layer


def search(
    target: Array,
    config: SearchConfig,
    weight: Array | None = None,
    progress: Progress | None = None,
) -> tuple[list[Layer], Array]:
    """Build a stack for `target`, a float array (res, res, 3) in [0, 255].

    `weight` (res, res, 1) says how much each pixel matters. Returns the layers,
    bottom first, and their render.
    """
    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)
    res, low = config.res, config.search_res
    if weight is None:
        weight = np.ones((res, res, 1), dtype=np.float32)
    weight_low = np.asarray(
        Image.fromarray(weight[..., 0]).resize((low, low), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )[..., None]
    target_low = downscale(target, low)
    soft = blur_target(target, res / 40)
    soft_low = downscale(soft, low)

    layers = [background(target)]
    mean = target.mean(axis=(0, 1))
    canvas = np.ones_like(target) * mean
    canvas_low = np.ones_like(target_low) * mean

    while len(layers) < config.layers:
        t = (len(layers) - 1) / max(config.layers - 1, 1)
        phase = phase_at(t)
        goal, goal_low = (soft, soft_low) if phase == "structure" else (target, target_low)

        # Most candidates are centered where error remains, so small features
        # attract shapes instead of being outvoted by large flat areas.
        chance = (weight_low * (canvas_low - goal_low) ** 2).sum(axis=-1).ravel() ** 1.5
        total = float(chance.sum())
        if total <= 0.0:
            break  # already an exact match
        chance /= total
        n_candidates = config.n_random * (2 if phase == "feature" else 1)
        n_guided = int(n_candidates * (0.8 if phase == "feature" else 0.7))
        picks = np_rng.choice(chance.size, size=n_guided, p=chance)

        scored = []
        for k in range(n_candidates):
            position = None
            if k < n_guided:
                py, px = divmod(int(picks[k]), low)
                position = ((px + rng.random()) / low, (py + rng.random()) / low)
            candidate = _random_layer(rng, config.shapes, t, position, config.outlines)
            error, color = score(canvas_low, goal_low, candidate, low, weight_low)
            if color is not None:
                scored.append((error, candidate))
        scored.sort(key=lambda pair: pair[0])

        finalists = [
            _climb(
                canvas_low,
                goal_low,
                candidate,
                error,
                low,
                config.climb_steps,
                rng,
                config,
                weight_low,
            )
            for error, candidate in scored[: config.n_climb]
        ]
        finalists.sort(key=lambda pair: pair[0])

        best_error, best, best_color = math.inf, None, None
        for _, candidate in finalists[: config.n_refine]:
            start, _ = score(canvas, goal, candidate, res, weight)
            _, candidate = _climb(
                canvas, goal, candidate, start, res, config.refine_steps, rng, config, weight
            )
            error, color = score(canvas, goal, candidate, res, weight)
            if error < best_error:
                best_error, best, best_color = error, candidate, color

        if best is None or best_color is None:
            break
        if best_error >= full_error(canvas, goal, weight) - 1e-3:
            break  # no shape improves the image any more

        best.color = as_color(best_color)
        canvas = composite(canvas, layer_alpha(best, res), best.color)
        canvas_low = composite(canvas_low, layer_alpha(best, low), best.color)
        layers.append(best)
        if progress:
            progress(len(layers), config.layers, canvas)

    layers = refine_stack(layers, target, config, rng, weight)
    layers = solve_colors(layers, target, res, weight)
    canvas = render_layers(layers, res)
    if progress:
        progress(len(layers), config.layers, canvas)
    return layers, canvas


def _score_in_stack(
    below: Array,
    above: Array,
    through: Array,
    target: Array,
    layer: Layer,
    res: int,
    weight: Array,
) -> tuple[float, Array]:
    """Error and best color for `layer` between fixed layers below and above it.

    The layers above reduce to: result = above + through * (what is beneath them).
    """
    alpha = layer_alpha(layer, res)
    visible = through * alpha
    covered = float((weight * visible * visible).sum())
    base = above + through * below * (1.0 - alpha)
    if covered < 1e-6:
        color = np.asarray(layer.color, dtype=np.float32)
    else:
        color = np.clip((weight * visible * (target - base)).sum(axis=(0, 1)) / covered, 0.0, 255.0)
    return full_error(base + visible * color, target, weight), color


def refine_stack(
    layers: list[Layer], target: Array, config: SearchConfig, rng: random.Random, weight: Array
) -> list[Layer]:
    """Hill-climb each layer again with the rest of the stack in place."""
    res = config.res
    layers = list(layers)
    for _ in range(config.refine_passes):
        n = len(layers)
        above_all: list[Array] = [np.empty(0)] * n
        through_all: list[Array] = [np.empty(0)] * n
        above: Array = np.zeros_like(target)
        through: Array = np.ones((res, res, 1), dtype=np.float32)
        for i in range(n - 1, -1, -1):
            above_all[i], through_all[i] = above, through
            alpha = layer_alpha(layers[i], res)
            above = np.asarray(layers[i].color, dtype=np.float32) * alpha * through + above
            through = through * (1.0 - alpha)

        below: Array = np.zeros_like(target)
        for i, best in enumerate(layers):
            context = (below, above_all[i], through_all[i], target)
            best_error, color = _score_in_stack(*context, best, res, weight)
            if i > 0:  # the background keeps its shape and only changes color
                for step in range(config.refine_pass_steps):
                    amount = 1.0 - 0.7 * step / config.refine_pass_steps
                    mutant = best.mutated(rng, config.shapes, amount, config.outlines)
                    error, mutant_color = _score_in_stack(*context, mutant, res, weight)
                    if error < best_error:
                        best_error, best, color = error, mutant, mutant_color
            best.color = as_color(color)
            layers[i] = best
            below = composite(below, layer_alpha(best, res), best.color)
    return layers


def solve_colors(layers: list[Layer], target: Array, res: int, weight: Array) -> list[Layer]:
    """Fit every layer's color at once, and drop layers that ended up hidden.

    With the geometry fixed the image is linear in the colors, so this is one
    least squares problem.
    """
    shares = []
    through: Array = np.ones((res, res), dtype=np.float32)
    for layer in reversed(layers):
        alpha = layer_alpha(layer, res)[..., 0]
        shares.append(alpha * through)
        through = through * (1.0 - alpha)
    shares.reverse()

    root = np.sqrt(weight[..., 0]).ravel()
    design = np.stack([share.ravel() * root for share in shares])
    gram = design @ design.T + 1e-3 * np.eye(len(layers))
    moments = design @ (target.reshape(-1, 3) * root[:, None])
    colors = np.clip(np.linalg.solve(gram, moments), 0.0, 255.0)

    kept: list[Layer] = []
    for layer, color, share in zip(layers, colors, shares, strict=True):
        if kept and float(share.sum()) < 2.0:
            continue
        layer.color = as_color(color)
        kept.append(layer)
    return kept
