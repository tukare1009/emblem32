"""Whole-stack passes for the torch engine: gradient polish, reordering, pruning."""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from .arrays import Array
from .layers import LUMINANCE, LUMINANCE_WEIGHT, MAX_SIZE, MIN_SIZE, Layer, as_color, layer_alpha
from .perceptual import DinoDistance
from .raster import crisp_alpha, flat_tensor, image_tensor, soft_alpha, to_params
from .shapes import SHAPE_IDS

MIN_PRUNE_SIZE = 0.08


def _sobel(device: torch.device) -> tuple[Tensor, Tensor]:
    kernel = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device)
    x = kernel.view(1, 1, 3, 3) / 4.0
    return x, x.transpose(2, 3)


def gradient_polish(
    layers: list[Layer],
    textures: Tensor,
    target: Array,
    weight: Array,
    res: int,
    generator: torch.Generator,
    iters: int = 400,
    perceptual: DinoDistance | None = None,
    perceptual_weight: float = 0.1,
) -> list[Layer]:
    """Move, scale, rotate and recolor all layers together with Adam.

    Shape, flip and opacity stay fixed, and so does the background's geometry. The
    loss is weighted color and luminance error, edge mismatch, two blurred copies of
    the color error and, if given, a DINOv2 feature distance.
    """
    if any(layer.outline for layer in layers):
        raise ValueError("gradient polish only handles filled shapes")
    device = textures.device
    n = len(layers)
    texture = textures[[SHAPE_IDS.index(layer.shape) for layer in layers]]
    mirror = torch.tensor([-1.0 if layer.flip else 1.0 for layer in layers], device=device)
    opacity = torch.tensor([layer.opacity for layer in layers], device=device).view(n, 1, 1, 1)
    center = torch.tensor(
        [[layer.cx, layer.cy] for layer in layers], device=device, requires_grad=True
    )
    log_size = torch.tensor(
        [[math.log(max(layer.sx, 1e-3)), math.log(max(layer.sy, 1e-3))] for layer in layers],
        device=device,
        requires_grad=True,
    )
    theta = torch.tensor([layer.theta for layer in layers], device=device, requires_grad=True)
    color = torch.tensor(
        [[c / 255.0 for c in layer.color] for layer in layers], device=device, requires_grad=True
    )

    goal = image_tensor(target, device)
    pixel_weight = torch.from_numpy(weight[..., 0].copy()).to(device).view(1, 1, res, res)
    to_luminance = torch.from_numpy(LUMINANCE).to(device).view(1, 3, 1, 1)
    sobel_x, sobel_y = _sobel(device)
    goal_lum = (goal * to_luminance).sum(1, keepdim=True)
    goal_dx = F.conv2d(goal_lum, sobel_x, padding=1)
    goal_dy = F.conv2d(goal_lum, sobel_y, padding=1)
    if perceptual is not None:
        perceptual.prepare(goal)

    optimizer = torch.optim.Adam(
        [
            {"params": [center, theta], "lr": 2.5e-3},
            {"params": [log_size], "lr": 2.5e-3},
            {"params": [color], "lr": 1.5e-2},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=2.5e-4)
    with torch.no_grad():
        largest = torch.maximum(log_size[:, 0].exp(), log_size[:, 1].exp())
        # Small shapes start with a wide edge so they can find a feature a few
        # pixels away; large ones start narrow or they wander.
        first_edge = (0.8 + 1.7 * ((0.30 - largest) / 0.28).clamp(0, 1)).view(n, 1, 1, 1)
        # A little position noise early on helps small layers leave local minima.
        jitter = (1.0 / res) * ((0.25 - largest) / 0.25).clamp(0, 1)
        jitter[0] = 0.0
        jitter = jitter.view(n, 1)

    for step in range(iters):
        done = step / max(iters - 1, 1)
        edge = first_edge * (0.35 / first_edge) ** done
        alpha = soft_alpha(texture, center, log_size.exp(), theta, mirror, edge, res) * opacity
        canvas = torch.zeros(1, 3, res, res, device=device)
        for i in range(n):
            a = alpha[i : i + 1]
            canvas = canvas * (1 - a) + color[i].clamp(0, 1).view(1, 3, 1, 1) * a
        difference = canvas - goal
        lum = (canvas * to_luminance).sum(1, keepdim=True)
        loss = (pixel_weight * difference.pow(2)).mean()
        loss = loss + LUMINANCE_WEIGHT * (pixel_weight * (lum - goal_lum).pow(2)).mean()
        loss = loss + 3.0 * (
            (F.conv2d(lum, sobel_x, padding=1) - goal_dx).pow(2).mean()
            + (F.conv2d(lum, sobel_y, padding=1) - goal_dy).pow(2).mean()
        )
        for pool in (4, 8):
            loss = loss + F.avg_pool2d(difference, pool).pow(2).mean()
        if perceptual is not None and step % 2 == 0:
            # Every other step at twice the weight: the same pull at half the cost.
            loss = loss + 2.0 * perceptual_weight * perceptual(canvas)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            if done < 0.4:
                noise = torch.randn(center.shape, generator=generator, device=device)
                center.add_(noise * jitter * (1.0 - done / 0.4))
            center.clamp_(-0.15, 1.15)
            log_size.clamp_(math.log(MIN_SIZE), math.log(MAX_SIZE))

    with torch.no_grad():
        for i, layer in enumerate(layers):
            if i > 0:
                layer.cx, layer.cy = float(center[i, 0]), float(center[i, 1])
                layer.sx, layer.sy = float(log_size[i, 0].exp()), float(log_size[i, 1].exp())
                layer.theta = float(theta[i]) % (2 * math.pi)
            layer.color = as_color((color[i].clamp(0, 1) * 255.0).cpu().numpy())
    return layers


def _stack_error(
    layers: list[Layer], textures: Tensor, target: Array, weight: Array, res: int
) -> Callable[[Sequence[int]], float]:
    """Render each layer once; the result scores any order or subset of them."""
    device = textures.device
    filled = [replace(layer, outline=False) for layer in layers]
    alphas = crisp_alpha(to_params(filled, device), textures, res)
    for i, layer in enumerate(layers):
        if layer.outline:  # the final refinement may add these; only the reference draws them
            alphas[i] = flat_tensor(layer_alpha(layer, res), device)[:, 0]
    colors = torch.tensor([list(layer.color) for layer in layers], device=device)
    goal, pixel_weight = flat_tensor(target, device), flat_tensor(weight, device)

    def error(order: Sequence[int]) -> float:
        canvas = torch.zeros_like(goal)
        for i in order:
            a = alphas[i][:, None]
            canvas = canvas * (1 - a) + colors[i] * a
        return float((pixel_weight * (canvas - goal) ** 2).sum())

    return error


@torch.no_grad()
def reorder(
    layers: list[Layer], textures: Tensor, target: Array, weight: Array, res: int, sweeps: int = 3
) -> list[Layer]:
    """Swap neighbors in the stack while that lowers the error. The background stays first."""
    error = _stack_error(layers, textures, target, weight, res)
    order = list(range(len(layers)))
    best = error(order)
    for _ in range(sweeps):
        improved = False
        for i in range(1, len(layers) - 1):
            swapped = order.copy()
            swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
            swapped_error = error(swapped)
            if swapped_error < best * (1 - 1e-4):
                order, best, improved = swapped, swapped_error, True
        if not improved:
            break
    return [layers[i] for i in order]


@torch.no_grad()
def prune(
    layers: list[Layer],
    textures: Tensor,
    target: Array,
    weight: Array,
    res: int,
    tolerance: float = 1e-4,
) -> list[Layer]:
    """Drop layers whose removal costs almost nothing, to free slots for detail.

    Small layers are never dropped: a glint in an eye has next to no pixel error and
    a large effect on likeness.
    """
    while len(layers) > 2:
        n = len(layers)
        error = _stack_error(layers, textures, target, weight, res)
        large = [i for i in range(1, n) if max(layers[i].sx, layers[i].sy) >= MIN_PRUNE_SIZE]
        without = [(error([j for j in range(n) if j != i]), i) for i in large]
        if not without:
            break
        cost, weakest = min(without)
        if cost > error(range(n)) * (1 + tolerance):
            break
        layers = layers[:weakest] + layers[weakest + 1 :]
    return layers
