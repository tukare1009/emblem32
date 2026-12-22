"""A batched, differentiable rasterizer for the editor's shapes, in PyTorch.

Each shape is stored once as a signed-distance texture. A batch of transforms is
then one `affine_grid` and one `grid_sample`, and the edge is drawn after sampling
with a width set in output pixels, so it is equally sharp at any size. The search
uses a one-pixel linear edge. The gradient passes use a sigmoid whose width can
start wide, so that a shape a few pixels from an edge still feels it.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch import Tensor

from .arrays import Array
from .layers import Layer
from .shapes import SHAPE_IDS, render_mask

TEXTURE_RES = 256
DISTANCE_RES = 768  # resolution of the distance transform
CLAMP = 1.0  # distances are clamped to this, in shape units (a shape spans [-1, 1])

# Columns of a parameter tensor: one row per candidate layer.
SHAPE, CX, CY, SX, SY, THETA, FLIP, OPACITY = range(8)


def build_textures(device: torch.device) -> Tensor:
    """(shapes, 3, res, res): CLAMP minus the distance, then the distance's unit gradient.

    Storing CLAMP minus distance makes `grid_sample`'s zero padding mean "far outside".
    The gradient lets `soft_alpha` turn texture distance into exact screen distance
    when a shape is stretched unevenly.
    """
    unit = 2.0 / DISTANCE_RES
    textures = []
    for shape in SHAPE_IDS:
        inside = render_mask(shape, 0.5, 0.5, 0.5, 0.5, 0.0, DISTANCE_RES) > 0.5
        distance = (distance_transform_edt(~inside) - distance_transform_edt(inside)) * unit
        gy, gx = np.gradient(distance)
        norm = np.hypot(gx, gy)
        norm[norm < 1e-8] = 1.0
        channels = [CLAMP - np.clip(distance, -CLAMP, CLAMP), gx / norm, gy / norm]
        textures.append(np.stack(channels).astype(np.float32))
    stack = F.interpolate(
        torch.from_numpy(np.stack(textures)),
        size=(TEXTURE_RES, TEXTURE_RES),
        mode="bilinear",
        align_corners=False,
    )
    length = stack[:, 1:].norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([stack[:, :1], stack[:, 1:] / length], dim=1).to(device)


def _transform(cx: Tensor, cy: Tensor, sx: Tensor, sy: Tensor, theta: Tensor) -> Tensor:
    """Canvas-to-texture matrices, (n, 2, 3). A negative sx mirrors the shape."""
    cos, sin = torch.cos(theta), torch.sin(theta)
    vx, vy = 0.5 - cx, 0.5 - cy
    row0 = torch.stack([cos / sx * 0.5, sin / sx * 0.5, (cos * vx + sin * vy) / sx], dim=1)
    row1 = torch.stack([-sin / sy * 0.5, cos / sy * 0.5, (-sin * vx + cos * vy) / sy], dim=1)
    return torch.stack([row0, row1], dim=1)


def _sample(textures: Tensor, matrix: Tensor, res: int) -> Tensor:
    grid = F.affine_grid(matrix, [matrix.shape[0], 1, res, res], align_corners=False)
    return F.grid_sample(textures, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def crisp_alpha(params: Tensor, textures: Tensor, res: int) -> Tensor:
    """Alpha masks (n, res * res) for parameter rows, with a one-pixel edge."""
    sx = params[:, SX] * torch.where(params[:, FLIP] > 0.5, -1.0, 1.0)
    matrix = _transform(params[:, CX], params[:, CY], sx, params[:, SY], params[:, THETA])
    sampled = _sample(textures[params[:, SHAPE].long(), :1], matrix, res)
    distance = CLAMP - sampled.reshape(params.shape[0], -1)
    # Texture units per output pixel, averaged over the two axes.
    pixel = ((0.5 / params[:, SX].abs() + 0.5 / params[:, SY].abs()) / res)[:, None]
    return (0.5 - distance / pixel).clamp(0.0, 1.0) * params[:, OPACITY : OPACITY + 1]


def soft_alpha(
    textures: Tensor,
    center: Tensor,
    size: Tensor,
    theta: Tensor,
    mirror: Tensor,
    edge: Tensor | float,
    res: int,
) -> Tensor:
    """Differentiable alpha masks (n, 1, res, res) with an edge `edge` pixels wide.

    `textures` holds one entry per layer, `center` and `size` are (n, 2) and
    `mirror` is -1 for a flipped layer.
    """
    n = theta.shape[0]
    sx, sy = size[:, 0] * mirror, size[:, 1]
    sampled = _sample(textures, _transform(center[:, 0], center[:, 1], sx, sy, theta), res)
    value, gx, gy = sampled[:, :1], sampled[:, 1:2], sampled[:, 2:3]
    # Distance change per output pixel: the length of the gradient pulled back
    # through the canvas-to-texture transform.
    cos, sin = torch.cos(theta).view(n, 1, 1, 1), torch.sin(theta).view(n, 1, 1, 1)
    inv_x, inv_y = (0.5 / sx).view(n, 1, 1, 1), (0.5 / sy).view(n, 1, 1, 1)
    ju = cos * inv_x * gx - sin * inv_y * gy
    jv = sin * inv_x * gx + cos * inv_y * gy
    # Clamp inside the root: its gradient at zero is infinite and would spread NaN.
    pixel = (ju * ju + jv * jv).clamp_min(1e-9).sqrt() * (2.0 / res)
    return torch.sigmoid((value - CLAMP) / (pixel * edge))


def to_params(layers: list[Layer], device: torch.device) -> Tensor:
    """Parameter rows. They have no column for outline mode, so such layers are refused."""
    if any(layer.outline for layer in layers):
        raise ValueError("the batched rasterizer only draws filled shapes")
    rows = [
        [
            SHAPE_IDS.index(layer.shape),
            layer.cx,
            layer.cy,
            layer.sx,
            layer.sy,
            layer.theta,
            float(layer.flip),
            layer.opacity,
        ]
        for layer in layers
    ]
    return torch.tensor(rows, device=device, dtype=torch.float32)


def to_layer(row: Array) -> Layer:
    return Layer(
        shape=SHAPE_IDS[int(row[SHAPE])],
        cx=float(row[CX]),
        cy=float(row[CY]),
        sx=float(row[SX]),
        sy=float(row[SY]),
        theta=float(row[THETA]) % (2 * np.pi),
        flip=bool(row[FLIP] > 0.5),
        opacity=float(row[OPACITY]),
    )


def image_tensor(image: Array, device: torch.device) -> Tensor:
    """(res, res, 3) in [0, 255] to (1, 3, res, res) in [0, 1]."""
    scaled = (image / 255.0).astype(np.float32)
    return torch.from_numpy(scaled).to(device).permute(2, 0, 1).unsqueeze(0)


def flat_tensor(image: Array, device: torch.device) -> Tensor:
    """(res, res, c) to (res * res, c)."""
    return torch.from_numpy(image.reshape(-1, image.shape[-1]).copy()).to(device)
