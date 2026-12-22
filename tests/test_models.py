"""The model code with tiny random networks, so nothing is downloaded."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
import transformers
from PIL import Image
from torch import Tensor

from emblem32 import judge
from emblem32.arrays import Array, to_array
from emblem32.judge import Models
from emblem32.layers import SearchConfig
from emblem32.perceptual import ClipDistance, DinoDistance
from emblem32.pipeline import Options, build
from emblem32.raster import image_tensor
from emblem32.segments import mask_regions
from emblem32.torch_search import TorchConfig, search

CPU = torch.device("cpu")
BUDGET = TorchConfig(
    pool=100,
    fitted=20,
    region_pool=60,
    region_fitted=40,
    spot_pool=100,
    survivors=6,
    spawn=2,
    rounds=2,
    polish_steps=4,
)
SMALL: dict[str, Any] = {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2}


def tiny_dino(*_: object) -> DinoDistance:
    torch.manual_seed(0)
    config = transformers.Dinov2Config(**SMALL, patch_size=56, image_size=224)
    config._attn_implementation = "eager"
    return DinoDistance(transformers.Dinov2Model(config), CPU)


def tiny_clip(*_: object) -> ClipDistance:
    torch.manual_seed(0)
    config = transformers.CLIPVisionConfig(
        **SMALL, intermediate_size=32, projection_dim=8, patch_size=56, image_size=224
    )
    return ClipDistance(transformers.CLIPVisionModelWithProjection(config), CPU)


def tensor(image: Image.Image) -> Tensor:
    return image_tensor(to_array(image), CPU)


@pytest.mark.parametrize("make", [tiny_dino, tiny_clip])
def test_distance_is_zero_to_itself_and_positive_otherwise(
    make: Callable[[], DinoDistance | ClipDistance], scene: Image.Image
) -> None:
    distance = make()
    with pytest.raises(RuntimeError, match="prepare"):
        distance(tensor(scene))
    distance.prepare(tensor(scene))
    assert float(distance(tensor(scene))) == pytest.approx(0.0, abs=1e-5)
    assert float(distance(tensor(scene.rotate(90)))) > 1e-5


def test_dino_maps_and_gradient(scene: Image.Image) -> None:
    dino = tiny_dino()
    dino.prepare(tensor(scene))
    saliency = dino.saliency(tensor(scene), 40)
    assert saliency.shape == (40, 40)
    assert (float(saliency.min()), float(saliency.max())) == pytest.approx((0.0, 1.0))
    assert float(dino.patch_residual(tensor(scene), 40).abs().max()) < 1e-5
    image = tensor(scene.rotate(90)).requires_grad_(True)
    torch.autograd.backward(dino(image))
    assert image.grad is not None and float(image.grad.abs().sum()) > 0


def test_a_sibling_keeps_its_own_reference(scene: Image.Image) -> None:
    dino = tiny_dino()
    dino.prepare(tensor(scene))
    dino.sibling().prepare(tensor(scene.rotate(90)))
    assert float(dino(tensor(scene))) == pytest.approx(0.0, abs=1e-5)


def test_search_with_a_model_is_repeatable(target: Array) -> None:
    config = SearchConfig(layers=4, res=48, refine_pass_steps=3)
    budget = replace(BUDGET, polish_steps=6)
    first, _ = search(target, config, budget, perceptual=tiny_dino())
    again, _ = search(target, config, budget, perceptual=tiny_dino())
    assert first == again
    without, _ = search(target, config, budget)
    assert first != without


def test_pipeline_judges_and_uses_regions(
    scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    disc = np.zeros((512, 512), dtype=bool)
    disc[90:340, 130:380] = True
    monkeypatch.setattr(DinoDistance, "load", tiny_dino)
    monkeypatch.setattr(ClipDistance, "load", tiny_clip)
    monkeypatch.setattr(judge, "sam_masks", lambda image, device: [disc])
    lines: list[str] = []
    result = build(
        scene,
        Options(
            engine="torch",
            device="cpu",
            best_of=2,
            simplify="polygons",
            simplify_candidates=2,
            search=SearchConfig(layers=4, res=32, refine_pass_steps=3),
            torch=BUDGET,
        ),
        log=lines.append,
    )
    assert 1 < len(result.layers) <= 4
    assert "SAM found 2 regions" in lines  # the disc and everything around it
    assert sum("redraws scored" in line for line in lines) == 2
    judged = [line for line in lines if "scores (lower is better)" in line]
    assert len(judged) == 2 and all(line.count(",") == 1 for line in judged)


def test_missing_models_fall_back(scene: Image.Image, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise OSError("offline")

    lines: list[str] = []
    monkeypatch.setattr(DinoDistance, "load", tiny_dino)
    monkeypatch.setattr(ClipDistance, "load", fail)
    monkeypatch.setattr(judge, "sam_masks", fail)
    models = Models.load(scene, CPU, 3.0, lines.append)
    assert models is not None and len(models.scores(to_array(scene))) == 1
    assert models.regions(32, lines.append) is None
    monkeypatch.setattr(DinoDistance, "load", fail)
    assert Models.load(scene, CPU, 3.0, lines.append) is None
    monkeypatch.setattr(judge, "find_spec", lambda name: None)
    assert Models.load(scene, CPU, 3.0, lines.append) is None
    assert len(lines) == 4


def test_mask_regions_merges_duplicates_and_adds_what_no_mask_covers() -> None:
    left = np.zeros((512, 512), dtype=bool)
    left[:, :200] = True
    nearly = left.copy()
    nearly[:, 198:200] = False
    speck = np.zeros((512, 512), dtype=bool)
    speck[:10, 500:510] = True
    regions = mask_regions([speck, nearly, left], 64)
    assert [round(r.area, 2) for r in regions] == [0.61, 0.39]
    assert regions[1].fit.cx == pytest.approx(100 / 512, abs=0.02)
    assert mask_regions([], 64) == []
