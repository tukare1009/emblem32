"""The torch engine on the CPU, checked against the reference rasterizer."""

import math
from dataclasses import astuple, replace

import numpy as np
import pytest
import torch
from torch import Tensor

from emblem32 import raster, torch_search
from emblem32.arrays import Array
from emblem32.cpu_search import solve_colors
from emblem32.focus import FeatureSpot
from emblem32.layers import Layer, SearchConfig, background, render_layers, score
from emblem32.polish import gradient_polish, prune, reorder
from emblem32.shapes import SHAPE_IDS, render_mask
from emblem32.torch_search import Scorer, TorchConfig, _Build, search

CPU = torch.device("cpu")
QUICK = SearchConfig(layers=6, res=48, refine_passes=1, refine_pass_steps=5)
BUDGET = TorchConfig(
    pool=300,
    fitted=50,
    region_pool=200,
    region_fitted=100,
    spot_pool=300,
    survivors=12,
    spawn=3,
    rounds=6,
    polish_steps=20,
)
ONES: Array = np.ones((48, 48, 1), dtype=np.float32)


@pytest.fixture(scope="module")
def textures() -> Tensor:
    return raster.build_textures(CPU)


def rmse(a: Array, b: Array) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def some_layers() -> list[Layer]:
    rng = np.random.default_rng(4)
    layers = []
    for shape in SHAPE_IDS:
        if shape == "scribble":  # strokes thinner than a texture pixel
            continue
        cx, cy = (float(v) for v in rng.uniform(0.35, 0.65, 2))
        sx, sy = (float(v) for v in rng.uniform(0.15, 0.35, 2))
        theta = float(rng.uniform(0, 2 * math.pi))
        layers.append(
            Layer(shape, cx, cy, sx, sy, theta, flip=bool(rng.random() < 0.5), opacity=0.75)
        )
    return layers


def test_batched_masks_match_the_reference_rasterizer(textures: Tensor) -> None:
    layers = some_layers()
    masks = raster.crisp_alpha(raster.to_params(layers, CPU), textures, 128).numpy()
    for layer, mask in zip(layers, masks, strict=True):
        reference = render_mask(
            layer.shape, layer.cx, layer.cy, layer.sx, layer.sy, layer.theta, 128, layer.flip
        )
        assert np.abs(mask.reshape(128, 128) - 0.75 * reference).mean() < 0.01, layer.shape


def test_soft_masks_match_too_and_have_finite_gradients(textures: Tensor) -> None:
    layers = some_layers()
    center = torch.tensor([[a.cx, a.cy] for a in layers], requires_grad=True)
    size = torch.tensor([[a.sx, a.sy] for a in layers], requires_grad=True)
    theta = torch.tensor([a.theta for a in layers], requires_grad=True)
    mirror = torch.tensor([-1.0 if a.flip else 1.0 for a in layers])
    index = [SHAPE_IDS.index(a.shape) for a in layers]
    masks = raster.soft_alpha(textures[index], center, size, theta, mirror, 0.35, 128)
    crisp = raster.crisp_alpha(raster.to_params(layers, CPU), textures, 128) / 0.75
    assert float((masks.detach().reshape(len(layers), -1) - crisp).abs().mean()) < 0.01
    torch.autograd.backward(masks.pow(2).sum())
    for tensor in (center, size, theta):
        assert tensor.grad is not None and bool(tensor.grad.isfinite().all())


def test_batched_scores_match_direct_scores(target: Array) -> None:
    weight = np.random.default_rng(1).uniform(1, 3, (48, 48, 1)).astype(np.float32)
    canvas = render_layers([background(target)], 48)
    scorer = Scorer(*(raster.flat_tensor(a, CPU) for a in (canvas, target, weight)))
    layers = some_layers()[:12]
    masks = np.stack(
        [
            render_mask(a.shape, a.cx, a.cy, a.sx, a.sy, a.theta, 48, a.flip) * a.opacity
            for a in layers
        ]
    )
    errors, colors = scorer(torch.from_numpy(masks.reshape(len(layers), -1)))
    for layer, error, color in zip(layers, errors, colors, strict=True):
        want_error, want_color = score(canvas, target, layer, 48, weight)
        assert want_color is not None
        assert float(error) == pytest.approx(want_error, rel=1e-3)
        np.testing.assert_allclose(color.numpy(), want_color, atol=0.05)


def test_layers_survive_the_trip_through_parameters() -> None:
    for layer in some_layers()[:5]:
        back = raster.to_layer(raster.to_params([layer], CPU)[0].numpy())
        assert (back.shape, back.flip, back.outline) == (layer.shape, layer.flip, False)
        assert astuple(back)[1:6] == pytest.approx(astuple(layer)[1:6], abs=1e-5)


@pytest.mark.parametrize("builder", ["greedy", "structure"])
def test_build_is_repeatable_and_improves(target: Array, builder: str) -> None:
    config = replace(QUICK, builder=builder)
    spots = [FeatureSpot(50, 42)]
    layers, canvas = search(target, config, BUDGET, device="cpu", spots=spots)
    torch.manual_seed(99)  # the build must not depend on torch's global state
    again, _ = search(target, config, BUDGET, device="cpu", spots=spots)
    assert [astuple(a) for a in layers] == [astuple(a) for a in again]
    assert 1 < len(layers) <= config.layers
    assert rmse(canvas, target) < 0.6 * rmse(render_layers([background(target)], 48), target)
    np.testing.assert_array_equal(canvas, render_layers(layers, 48))


def test_never_more_than_thirty_two_layers() -> None:
    blocks = np.random.default_rng(0).uniform(0, 255, (8, 8, 3)).astype(np.float32)
    target = blocks.repeat(6, axis=0).repeat(6, axis=1)
    config = replace(QUICK, layers=32, builder="structure")
    budget = replace(BUDGET, pool=100, survivors=6, spawn=2, rounds=2, polish_steps=4)
    layers, _ = search(target, config, budget, spots=[FeatureSpot(30, 30), FeatureSpot(60, 60)])
    assert 20 < len(layers) <= 32


@pytest.mark.parametrize("builder", ["greedy", "structure"])
def test_a_solid_image_needs_only_the_background(builder: str) -> None:
    solid = np.full((48, 48, 3), 120.0, dtype=np.float32)
    layers, canvas = search(
        solid, replace(QUICK, builder=builder), BUDGET, spots=[FeatureSpot(50, 50)]
    )
    assert len(layers) == 1
    assert rmse(canvas, solid) < 1.0


def test_gradient_polish_pulls_a_shape_into_place(textures: Tensor) -> None:
    truth = [
        Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(30.0, 60.0, 90.0)),
        Layer("full-circle", 0.5, 0.5, 0.15, 0.15, 0.0, color=(240.0, 200.0, 40.0)),
    ]
    goal = render_layers(truth, 96)
    moved = [truth[0], replace(truth[1], cx=0.58, cy=0.55)]
    generator = torch.Generator().manual_seed(0)
    weight = np.ones((96, 96, 1), dtype=np.float32)
    polished = gradient_polish(moved, textures, goal, weight, 96, generator, iters=150)
    assert math.hypot(polished[1].cx - 0.5, polished[1].cy - 0.5) < 0.01
    assert astuple(polished[0])[1:6] == (0.5, 0.5, 0.5, 0.5, 0.0)


def test_reorder_and_prune(textures: Tensor) -> None:
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(30.0, 60.0, 90.0))
    disc = Layer("full-circle", 0.5, 0.5, 0.3, 0.3, 0.0, color=(240.0, 200.0, 40.0))
    star = Layer("ninja-star", 0.5, 0.5, 0.2, 0.2, 0.0, color=(200.0, 20.0, 20.0))
    goal = render_layers([square, disc, star], 48)
    assert reorder([square, star, disc], textures, goal, ONES, 48) == [square, disc, star]
    buried = replace(disc, sx=0.1, sy=0.1)
    glint = replace(disc, sx=0.02, sy=0.02)
    stack = [square, buried, glint, disc, star]
    # The large hidden layer goes; the small one is protected.
    assert prune(stack, textures, goal, ONES, 48) == [square, glint, disc, star]
    assert len(solve_colors(stack, goal, 48, ONES)) == 3


def test_reorder_and_prune_draw_outlines_as_outlines(textures: Tensor) -> None:
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(30.0, 60.0, 90.0))
    disc = Layer("full-circle", 0.5, 0.5, 0.2, 0.2, 0.0, color=(240.0, 200.0, 40.0))
    ring = replace(disc, sx=0.35, sy=0.35, outline=True, color=(200.0, 20.0, 20.0))
    stack = [square, disc, ring]
    goal = render_layers(stack, 48)
    # Drawn as a filled disc, the ring would hide the disc and be moved beneath it.
    assert reorder(stack, textures, goal, ONES, 48) == stack
    assert prune(stack, textures, goal, ONES, 48) == stack


def test_filled_only_steps_refuse_outlines(textures: Tensor) -> None:
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0)
    stack = [square, replace(square, sx=0.2, outline=True)]
    with pytest.raises(ValueError, match="filled"):
        raster.to_params(stack, CPU)
    with pytest.raises(ValueError, match="filled"):
        gradient_polish(
            stack, textures, np.zeros((48, 48, 3), np.float32), ONES, 48, torch.Generator()
        )


def test_a_build_can_finish_with_outlines(monkeypatch: pytest.MonkeyPatch) -> None:
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(30.0, 60.0, 90.0))
    disc = Layer("full-circle", 0.5, 0.5, 0.2, 0.2, 0.0, color=(240.0, 200.0, 40.0))
    ring = replace(disc, sx=0.35, sy=0.35, outline=True, color=(200.0, 20.0, 20.0))
    goal = render_layers([square, disc, ring], 48)
    # Only the final refinement adds outlines, and rarely, so its result is supplied here.
    monkeypatch.setattr(torch_search, "refine_stack", lambda *_: [square, disc, ring])
    build = a_build(goal, layers=3)
    build.finish()
    assert [(a.sx, a.outline) for a in build.layers] == [(0.5, False), (0.2, False), (0.35, True)]
    assert rmse(build.canvas, goal) < 0.5


def a_build(goal: Array, layers: int) -> _Build:
    config = SearchConfig(layers=layers, res=goal.shape[0])
    weight = np.ones((config.res, config.res, 1), dtype=np.float32)
    return _Build(goal, weight, config, replace(BUDGET, micro_polish=False), CPU, None, None)


def eye() -> tuple[list[Layer], Array]:
    """A dark disc on a pale one, which a search that only adds on top cannot find."""
    pale = Layer("full-circle", 0.5, 0.5, 0.27, 0.27, 0.0, color=(240.0, 230.0, 210.0))
    dark = replace(pale, sx=0.2, sy=0.2, color=(20.0, 20.0, 30.0))
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(60.0, 110.0, 130.0))
    stack = [square, pale, dark]
    return stack, render_layers(stack, 64)


def test_a_dark_mark_gets_a_light_underlay_beneath_it() -> None:
    (_, pale, dark), goal = eye()
    build = a_build(goal, layers=3)  # exactly room for the pair
    assert build._commit_with_underlay(replace(dark), goal, 0.45)
    _, under, over = build.layers
    assert (under.sx, over.sx) == pytest.approx((pale.sx, dark.sx))
    assert sum(under.color) > sum(over.color) + 60.0
    assert over.color == pytest.approx(dark.color, abs=5.0)
    np.testing.assert_array_equal(build.canvas, render_layers(build.layers, 64))


def test_an_underlay_never_exceeds_the_layer_limit() -> None:
    (_, _, dark), goal = eye()
    build = a_build(goal, layers=2)
    build._commit_with_underlay(replace(dark), goal, 0.45)
    assert len(build.layers) <= 2


def test_micro_polish_is_kept_only_when_it_helps() -> None:
    (square, _, dark), _ = eye()
    goal = render_layers([square, dark], 64)
    build = a_build(goal, layers=3)
    build.budget = replace(BUDGET, micro_polish=True)
    build.canvas = render_layers([square], 64)
    near = replace(dark, cx=0.53, cy=0.48)
    polished = build._micro_polish(near, goal)
    before, after = (build._reference_score(a, goal)[0] for a in (near, polished))
    assert after < 0.7 * before
    # Nothing can improve on the layer the goal was drawn with.
    assert build._micro_polish(dark, goal) is dark


def test_gradient_polish_keeps_translucent_layers_translucent(textures: Tensor) -> None:
    square = Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(30.0, 60.0, 90.0))
    glass = Layer("full-circle", 0.5, 0.5, 0.3, 0.3, 0.0, opacity=0.5, color=(230.0, 190.0, 40.0))
    goal = render_layers([square, glass], 48)
    start = [replace(square), replace(glass)]
    polished = gradient_polish(
        start, textures, goal, ONES, 48, torch.Generator().manual_seed(0), iters=100
    )
    # If opacity were ignored, the color would move to the blend, about (130, 125, 65).
    assert polished[1].color == pytest.approx(glass.color, abs=12.0)
    assert polished[1].opacity == 0.5


@pytest.mark.parametrize("builder", ["greedy", "structure"])
def test_only_the_allowed_shapes_are_used(target: Array, builder: str) -> None:
    allowed = ["heart", "pyramid"]
    config = replace(QUICK, shapes=allowed, builder=builder, refine_pass_steps=20)
    layers, _ = search(target, config, BUDGET, spots=[FeatureSpot(50, 42)])
    assert len(layers) > 1
    assert {layer.shape for layer in layers[1:]} <= set(allowed)
