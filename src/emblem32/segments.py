"""Segment Anything masks as regions for the "structure" builder (needs transformers)."""

from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from .arrays import Array
from .regions import Region, fit_pixels

SAM_MODEL = "facebook/sam-vit-base"
MAX_REGIONS = 24
MIN_AREA = 0.002
SAME_IOU = 0.85


def sam_masks(image: Image.Image, device: torch.device, model: str = SAM_MODEL) -> list[Array]:
    from transformers import pipeline

    generator: Any = pipeline("mask-generation", model=model, device=device)
    return [np.asarray(m, dtype=bool) for m in generator(image, points_per_batch=64)["masks"]]


def _iou(a: Array, b: Array) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def mask_regions(masks: list[Array], res: int) -> list[Region]:
    """Distinct masks as regions at (res, res), largest first.

    The model often segments the parts of a subject and its surroundings but not the
    subject, so large areas that no mask covers become regions too.
    """
    sized = [(float(m.mean()), m) for m in masks]
    sized = sorted((s for s in sized if s[0] >= MIN_AREA), key=lambda s: -s[0])
    kept: list[tuple[float, Array]] = []
    for area, mask in sized:
        if len(kept) >= MAX_REGIONS:
            break
        if not any(_iou(mask, other) > SAME_IOU for _, other in kept):
            kept.append((area, mask))
    if kept:
        labels, count = ndimage.label(~np.logical_or.reduce([m for _, m in kept]))
        for i in range(1, count + 1):
            area = float((labels == i).mean())
            if area >= MIN_AREA * 4:
                kept.append((area, labels == i))
    kept = sorted(kept, key=lambda s: -s[0])[:MAX_REGIONS]

    regions = []
    for area, mask in kept:
        shrunk = Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (res, res), Image.Resampling.BILINEAR
        )
        small = (np.asarray(shrunk, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        pixels = [(int(y), int(x)) for y, x in zip(*np.nonzero(small), strict=True)]
        if len(pixels) >= 8:
            regions.append(Region(area, fit_pixels(pixels, res, area), small))
    return regions
