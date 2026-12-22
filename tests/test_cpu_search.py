import random
from dataclasses import astuple, replace

import numpy as np
import pytest

from emblem32.arrays import Array
from emblem32.cpu_search import _score_in_stack, refine_stack, search, solve_colors
from emblem32.layers import (
    MAX_LAYERS,
    MIN_TRANSLUCENT_SIZE,
    Layer,
    SearchConfig,
    background,
    composite,
    full_error,
    layer_alpha,
    phase_at,
    render_layers,
    score,
)
from emblem32.shapes import SHAPE_IDS

QUICK = SearchConfig(
    layers=6,
    res=48,
    search_res=24,
    n_random=60,
    n_climb=3,
    climb_steps=15,
    n_refine=2,
    refine_steps=10,
    refine_passes=1,
    refine_pass_steps=10,
)


def rmse(a: Array, b: Array) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def test_build_improves_on_a_flat_background_and_stays_in_bounds(target: Array) -> None:
    layers, canvas = search(target, QUICK)
    assert 1 < len(layers) <= QUICK.layers
    assert rmse(canvas, target) < 0.6 * rmse(render_layers([background(target)], 48), target)
    np.testing.assert_array_equal(canvas, render_layers(layers, 48))
    assert layers[0].shape == "square-full"
    for layer in layers:
        assert layer.shape in SHAPE_IDS
        assert not layer.outline
        assert min(layer.sx, layer.sy) > 0.0 and max(layer.sx, layer.sy) <= 0.95
        assert all(0.0 <= c <= 255.0 for c in layer.color)
        assert layer.opacity == 1.0 or min(layer.sx, layer.sy) >= MIN_TRANSLUCENT_SIZE


def test_same_seed_same_build(target: Array) -> None:
    first, _ = search(target, QUICK)
    again, _ = search(target, QUICK)
    other, _ = search(target, replace(QUICK, seed=1))
    assert [astuple(layer) for layer in first] == [astuple(layer) for layer in again]
    assert [astuple(layer) for layer in first] != [astuple(layer) for layer in other]


def test_never_more_than_thirty_two_layers() -> None:
    # Random blocks: always something left to improve.
    blocks = np.random.default_rng(0).uniform(0, 255, (8, 8, 3)).astype(np.float32)
    target = blocks.repeat(6, axis=0).repeat(6, axis=1)
    config = replace(
        QUICK, layers=MAX_LAYERS, n_random=40, climb_steps=10, refine_steps=2, refine_passes=0
    )
    layers, _ = search(target, config)
    assert 28 < len(layers) <= 32


@pytest.mark.parametrize("layers", [0, 33])
def test_layer_limit_is_enforced(layers: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 32"):
        SearchConfig(layers=layers)


def test_one_layer_is_the_background(target: Array) -> None:
    layers, _ = search(target, replace(QUICK, layers=1))
    assert [layer.shape for layer in layers] == ["square-full"]


def test_a_solid_image_needs_only_the_background() -> None:
    solid = np.full((48, 48, 3), 120.0, dtype=np.float32)
    layers, canvas = search(solid, QUICK)
    assert len(layers) == 1
    assert rmse(canvas, solid) < 0.1


def test_score_finds_the_best_color(target: Array) -> None:
    rng = np.random.default_rng(0)
    weight = rng.uniform(1, 4, (48, 48, 1)).astype(np.float32)
    canvas = render_layers([background(target)], 48)
    layer = Layer("heart", 0.5, 0.4, 0.3, 0.3, 0.2, opacity=0.75)
    error, color = score(canvas, target, layer, 48, weight)
    assert color is not None
    alpha = layer_alpha(layer, 48)
    assert error == pytest.approx(full_error(composite(canvas, alpha, color), target, weight))
    for channel in range(3):
        for step in (-2.0, 2.0):
            nudged = color.copy()
            nudged[channel] += step
            assert full_error(composite(canvas, alpha, nudged), target, weight) > error


def test_score_rejects_a_layer_that_covers_nothing(target: Array) -> None:
    weight = np.ones((48, 48, 1), dtype=np.float32)
    layer = Layer("heart", 5.0, 5.0, 0.1, 0.1, 0.0)
    assert score(target, target, layer, 48, weight) == (float("inf"), None)


def test_solve_colors_recovers_known_colors_and_drops_hidden_layers() -> None:
    stack = [
        Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(20.0, 40.0, 60.0)),
        Layer("heart", 0.5, 0.5, 0.1, 0.1, 0.0, color=(1.0, 2.0, 3.0)),
        Layer("full-circle", 0.5, 0.5, 0.3, 0.3, 0.0, color=(200.0, 150.0, 100.0)),
        Layer("pyramid", 0.3, 0.3, 0.2, 0.2, 0.5, opacity=0.5, color=(90.0, 10.0, 240.0)),
    ]
    goal = render_layers(stack, 64)
    blank = [replace(layer, color=(0.0, 0.0, 0.0)) for layer in stack]
    solved = solve_colors(blank, goal, 64, np.ones((64, 64, 1), dtype=np.float32))
    assert [layer.shape for layer in solved] == ["square-full", "full-circle", "pyramid"]
    for layer, truth in zip(solved, (stack[0], stack[2], stack[3]), strict=True):
        assert layer.color == pytest.approx(truth.color, abs=0.5)


def test_refining_never_makes_the_error_worse(target: Array) -> None:
    layers, canvas = search(target, replace(QUICK, refine_passes=0))
    weight = np.ones((48, 48, 1), dtype=np.float32)
    before = full_error(canvas, target, weight)
    refined = refine_stack(layers, target, QUICK, random.Random(0), weight)
    assert full_error(render_layers(refined, 48), target, weight) <= before * (1 + 1e-6)


def test_solve_colors_weights_pixels_once() -> None:
    # One color for two halves: the best is their weighted mean, 1 to 3 here.
    goal = np.zeros((32, 32, 3), dtype=np.float32)
    goal[:16] = 200.0
    weight = np.ones((32, 32, 1), dtype=np.float32)
    weight[:16] = 3.0
    (solved,) = solve_colors([background(goal)], goal, 32, weight)
    assert solved.color == pytest.approx((150.0, 150.0, 150.0), abs=0.1)


def translucent_stack() -> list[Layer]:
    return [
        Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(60.0, 90.0, 120.0)),
        Layer("full-circle", 0.4, 0.5, 0.35, 0.35, 0.0, color=(200.0, 150.0, 100.0)),
        Layer("square-full", 0.6, 0.5, 0.3, 0.3, 0.3, opacity=0.5, color=(90.0, 40.0, 220.0)),
        Layer("pyramid", 0.5, 0.6, 0.35, 0.3, 0.5, opacity=0.75, color=(30.0, 180.0, 60.0)),
    ]


def random_weight() -> Array:
    return np.random.default_rng(2).uniform(0.2, 5.0, (48, 48, 1)).astype(np.float32)


def test_score_in_stack_agrees_with_rendering_the_whole_stack(target: Array) -> None:
    stack, weight = translucent_stack(), random_weight()
    black = [replace(layer, color=(0.0, 0.0, 0.0)) for layer in stack]
    below = render_layers(stack[:1], 48)
    above = render_layers([black[0], *stack[2:]], 48)
    through = (1 - layer_alpha(stack[2], 48)) * (1 - layer_alpha(stack[3], 48))
    error, color = _score_in_stack(below, above, through, target, stack[1], 48, weight)

    def whole(rgb: Array) -> float:
        layer = replace(stack[1], color=(float(rgb[0]), float(rgb[1]), float(rgb[2])))
        return full_error(render_layers([stack[0], layer, *stack[2:]], 48), target, weight)

    assert error == pytest.approx(whole(color), rel=1e-4)
    for channel in range(3):
        for step in (-3.0, 3.0):
            nudged = color.copy()
            nudged[channel] += step
            assert whole(nudged) > error


def test_refining_a_perfect_stack_keeps_its_colors() -> None:
    # Each color is solved with the layers above in place, so any mistake in how
    # those are combined shows up as a wrong color.
    stack = translucent_stack()
    goal = render_layers(stack, 48)
    config = replace(QUICK, refine_pass_steps=0)
    copies = [replace(layer) for layer in stack]
    refined = refine_stack(copies, goal, config, random.Random(0), random_weight())
    for layer, truth in zip(refined, stack, strict=True):
        assert layer.color == pytest.approx(truth.color, abs=0.1)


def test_only_the_allowed_shapes_are_used(target: Array) -> None:
    allowed = ["heart", "pyramid"]
    layers, _ = search(target, replace(QUICK, shapes=allowed))
    assert {layer.shape for layer in layers[1:]} <= set(allowed)
    for bad in ([], ["treyarch"]):
        with pytest.raises(ValueError, match="shapes"):
            SearchConfig(shapes=bad)


@pytest.mark.parametrize("res", [15, 513, 100_000])
def test_resolution_is_limited(res: int) -> None:
    with pytest.raises(ValueError, match="between 16 and 512"):
        SearchConfig(res=res)


def test_mutations_stay_in_bounds() -> None:
    rng = random.Random(0)
    layer = Layer("heart", 0.5, 0.5, 0.2, 0.2, 0.0, opacity=0.5)
    seen_outline = False
    for _ in range(3000):
        layer = layer.mutated(rng, SHAPE_IDS, outlines=True)
        seen_outline |= layer.outline
        assert -0.1 <= layer.cx <= 1.1 and -0.1 <= layer.cy <= 1.1
        assert min(layer.sx, layer.sy) >= 0.012 and max(layer.sx, layer.sy) <= 0.95
        assert layer.opacity in (0.25, 0.5, 0.75, 1.0)
        assert layer.opacity == 1.0 or min(layer.sx, layer.sy) >= MIN_TRANSLUCENT_SIZE
    assert seen_outline


def test_phases_run_large_to_small() -> None:
    assert [phase_at(t) for t in (0.0, 0.19, 0.2, 0.74, 0.75, 1.0)] == [
        "structure",
        "structure",
        "feature",
        "feature",
        "polish",
        "polish",
    ]
