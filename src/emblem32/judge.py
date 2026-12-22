"""The optional pretrained models, bundled: what the pipeline asks of them."""

from collections.abc import Callable
from importlib.util import find_spec

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .arrays import Array, to_array
from .perceptual import ClipDistance, DinoDistance
from .raster import image_tensor
from .regions import Region
from .segments import mask_regions, sam_masks

Log = Callable[[str], None]


class Models:
    """DINOv2, and CLIP if wanted, measuring distance to one reference image."""

    def __init__(
        self,
        reference: Image.Image,
        device: torch.device,
        dino: DinoDistance,
        clip: ClipDistance | None,
        clip_weight: float,
    ) -> None:
        self.image, self.device = reference, device
        self.dino, self.clip, self.clip_weight = dino, clip, clip_weight
        tensor = self._tensor(to_array(reference))
        dino.prepare(tensor)
        if clip:
            clip.prepare(tensor)
        attention = dino.saliency(tensor, reference.width).cpu().numpy()
        # Eight-bit steps, which is what the polygon thresholds were tuned on.
        self.saliency: Array = (attention * 255).astype(np.uint8).astype(np.float32) / 255.0

    @classmethod
    def load(
        cls, reference: Image.Image, device: torch.device, clip_weight: float, log: Log
    ) -> "Models | None":
        """Load the models, downloading them on first use. None if that is not possible."""
        if find_spec("transformers") is None:
            log("transformers is not installed; building without pretrained models")
            return None
        try:
            dino = DinoDistance.load(device)
        except OSError as error:
            log(f"DINOv2 could not be loaded; building without pretrained models ({error})")
            return None
        clip = None
        if clip_weight > 0:
            try:
                clip = ClipDistance.load(device)
            except OSError as error:
                log(f"CLIP could not be loaded; judging with DINOv2 alone ({error})")
        return cls(reference, device, dino, clip, clip_weight)

    def _tensor(self, image: Array) -> Tensor:
        return image_tensor(image, self.device)

    @torch.no_grad()
    def scores(self, image: Array) -> tuple[float, ...]:
        """Distance to the reference for each model; lower is more alike."""
        tensor = self._tensor(image)
        dino = float(self.dino(tensor))
        return (dino, float(self.clip(tensor))) if self.clip else (dino,)

    def blend(self, scores: tuple[float, ...]) -> float:
        """One number. CLIP's distances vary about a third as much, hence its weight."""
        return scores[0] + (self.clip_weight * scores[1] if len(scores) > 1 else 0.0)

    def regions(self, res: int, log: Log) -> list[Region] | None:
        try:
            masks = sam_masks(self.image, self.device)
        except (OSError, ImportError) as error:  # transformers needs torchvision for SAM
            log(f"SAM could not be loaded; using color regions ({error})")
            return None
        regions = mask_regions(masks, res)
        log(f"SAM found {len(regions)} regions")
        return regions or None
