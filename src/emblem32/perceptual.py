"""Image distances from pretrained vision models (optional; needs transformers).

DINOv2 patch features compare the layout of parts. CLIP embeddings compare what an
image depicts. They often rank builds differently, which is why both are used.
Tensors are (1, 3, H, W) in [0, 1] on the model's device.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

DINO_MODEL = "facebook/dinov2-small"
CLIP_MODEL = "openai/clip-vit-base-patch32"
INPUT_SIZE = 224


class _Normalize:
    def __init__(
        self, mean: tuple[float, ...], std: tuple[float, ...], device: torch.device
    ) -> None:
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def __call__(self, image: Tensor) -> Tensor:
        size = (INPUT_SIZE, INPUT_SIZE)
        resized = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        return ((resized - self.mean) / self.std).float()


def _frozen(model: Any, device: torch.device) -> Any:
    return model.to(device).eval().requires_grad_(False)


def _square_map(values: Tensor, res: int) -> Tensor:
    side = int(values.numel() ** 0.5)
    grid = values[: side * side].view(1, 1, side, side).float()
    return F.interpolate(grid, size=(res, res), mode="bilinear", align_corners=False)[0, 0]


class DinoDistance:
    """Cosine distance between DINOv2 features of an image and a reference. Differentiable."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model = _frozen(model, device)
        self.normalize = _Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), device)
        self.reference: tuple[Tensor, Tensor] | None = None

    @classmethod
    def load(cls, device: torch.device, name: str = DINO_MODEL) -> DinoDistance:
        from transformers import Dinov2Model

        # Eager attention, because `saliency` reads the attention weights.
        return cls(Dinov2Model.from_pretrained(name, attn_implementation="eager"), device)

    def sibling(self) -> DinoDistance:
        """Share the model but keep a separate reference."""
        other = copy.copy(self)
        other.reference = None
        return other

    def _features(self, image: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.model(pixel_values=self.normalize(image)).last_hidden_state[0].float()
        return F.normalize(hidden[0], dim=-1), F.normalize(hidden[1:], dim=-1)

    @torch.no_grad()
    def prepare(self, reference: Tensor) -> None:
        self.reference = self._features(reference)

    def _prepared(self) -> tuple[Tensor, Tensor]:
        if self.reference is None:
            raise RuntimeError("call prepare() first")
        return self.reference

    def __call__(self, image: Tensor) -> Tensor:
        goal_summary, goal_patches = self._prepared()
        summary, patches = self._features(image)
        patch_distance = (1.0 - (patches * goal_patches).sum(-1)).mean()
        return patch_distance + 0.5 * (1.0 - (summary * goal_summary).sum())

    @torch.no_grad()
    def saliency(self, image: Tensor, res: int) -> Tensor:
        """Where the model looks: last-layer attention, (res, res) in [0, 1]."""
        output = self.model(pixel_values=self.normalize(image), output_attentions=True)
        attention = _square_map(output.attentions[-1][0, :, 0, 1:].mean(0), res)
        attention = attention - attention.min()
        return attention / attention.max().clamp_min(1e-8)

    @torch.no_grad()
    def patch_residual(self, image: Tensor, res: int) -> Tensor:
        """Distance to the reference per patch, scaled up to (res, res)."""
        _, patches = self._features(image)
        return _square_map(1.0 - (patches * self._prepared()[1]).sum(-1), res)


class ClipDistance:
    """Cosine distance between CLIP embeddings of an image and a reference."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model = _frozen(model, device)
        self.normalize = _Normalize(
            (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711), device
        )
        self.reference: Tensor | None = None

    @classmethod
    def load(cls, device: torch.device, name: str = CLIP_MODEL) -> ClipDistance:
        from transformers import CLIPVisionModelWithProjection

        model = CLIPVisionModelWithProjection.from_pretrained(name, attn_implementation="eager")
        return cls(model, device)

    @torch.no_grad()
    def _embed(self, image: Tensor) -> Tensor:
        embedding = self.model(pixel_values=self.normalize(image)).image_embeds[0].float()
        return F.normalize(embedding, dim=-1)

    def prepare(self, reference: Tensor) -> None:
        self.reference = self._embed(reference)

    def __call__(self, image: Tensor) -> Tensor:
        if self.reference is None:
            raise RuntimeError("call prepare() first")
        return 1.0 - (self._embed(image) * self.reference).sum()
