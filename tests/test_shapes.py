"""The rasterizer against geometry worked out by hand."""

import math

import numpy as np
import pytest

from emblem32.arrays import Array
from emblem32.shapes import SHAPE_IDS, SHAPES, parse_path, render_mask


def centroid(mask: Array) -> tuple[float, float]:
    ys, xs = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    total = mask.sum()
    return (
        float(((xs + 0.5) * mask).sum() / total) / mask.shape[1],
        float(((ys + 0.5) * mask).sum() / total) / mask.shape[0],
    )


def test_library_has_sixty_placeable_shapes_and_no_studio_mark() -> None:
    assert len(SHAPE_IDS) == 60 + 36  # tools, then letters and digits
    assert "treyarch" not in SHAPES


@pytest.mark.parametrize("shape", SHAPE_IDS)
def test_every_shape_fills_its_box_without_leaving_it(shape: str) -> None:
    mask = render_mask(shape, 0.5, 0.5, 0.3, 0.2, 0.0, 200)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    ys, xs = np.nonzero(mask > 0.5)
    # Thin tips can fall below half coverage, hence the wider lower bound.
    assert xs.min() + 1 >= 40 and xs.max() <= 160
    assert ys.min() + 1 >= 60 and ys.max() <= 140
    assert np.ptp(xs) > 108 and np.ptp(ys) > 66


def test_square_covers_exactly_its_box() -> None:
    mask = render_mask("square-full", 0.5, 0.5, 0.25, 0.125, 0.0, 128)
    assert mask.sum() / mask.size == pytest.approx(0.5 * 0.25, rel=0.03)
    assert mask[64, 64] == 1.0
    assert mask[64, 20] == 0.0


def test_circle_area() -> None:
    mask = render_mask("full-circle", 0.5, 0.5, 0.4, 0.4, 0.0, 256)
    assert mask.sum() / mask.size == pytest.approx(math.pi * 0.4**2, rel=0.02)


def test_ring_has_a_hole() -> None:
    mask = render_mask("circle-02", 0.5, 0.5, 0.45, 0.45, 0.0, 128)
    assert mask[64, 64] == 0.0
    assert mask[64, 11] > 0.9


def test_moving_moves_the_mask() -> None:
    here = render_mask("heart", 0.25, 0.25, 0.1, 0.1, 0.4, 128)
    there = render_mask("heart", 0.75, 0.5, 0.1, 0.1, 0.4, 128)
    np.testing.assert_array_equal(np.roll(here, (32, 64), axis=(0, 1)), there)


def test_flip_mirrors_left_to_right() -> None:
    plain = render_mask("half-circle", 0.5, 0.5, 0.3, 0.3, 0.0, 128)
    flipped = render_mask("half-circle", 0.5, 0.5, 0.3, 0.3, 0.0, 128, flip=True)
    assert np.abs(plain[:, ::-1] - flipped).mean() < 0.01
    assert np.abs(plain - flipped).mean() > 0.05


def test_rotation_is_clockwise_and_applied_after_the_flip() -> None:
    # An upright cone has its mass low. A quarter turn clockwise puts that on the left.
    upright = centroid(render_mask("cone", 0.5, 0.5, 0.3, 0.3, 0.0, 128))
    turned = centroid(render_mask("cone", 0.5, 0.5, 0.3, 0.3, math.pi / 2, 128))
    assert upright[1] > 0.52
    assert turned[0] < 0.48
    # Flipped then turned: the flip swaps left and right, the turn sends right to down.
    lean = centroid(render_mask("half-star", 0.5, 0.5, 0.3, 0.3, 0.0, 128))[0] - 0.5
    both = centroid(render_mask("half-star", 0.5, 0.5, 0.3, 0.3, math.pi / 2, 128, flip=True))
    assert both[1] - 0.5 == pytest.approx(-lean, abs=0.01)


def test_a_full_turn_changes_nothing() -> None:
    a = render_mask("axe", 0.4, 0.6, 0.2, 0.3, 0.7, 96)
    b = render_mask("axe", 0.4, 0.6, 0.2, 0.3, 0.7 + 2 * math.pi, 96)
    np.testing.assert_allclose(a, b, atol=0.02)


def test_outline_draws_only_the_border() -> None:
    solid = render_mask("full-circle", 0.5, 0.5, 0.4, 0.4, 0.0, 128)
    border = render_mask("full-circle", 0.5, 0.5, 0.4, 0.4, 0.0, 128, outline=True)
    assert border[64, 64] == 0.0
    assert 0 < border.sum() < 0.2 * solid.sum()


def test_off_canvas_shapes_are_empty() -> None:
    assert render_mask("heart", 3.0, 3.0, 0.1, 0.1, 0.0, 32).sum() == 0.0


def test_parse_path_reads_subpaths_and_drops_degenerate_ones() -> None:
    assert parse_path("M0 0L4 0L4 -2.5ZM1 1L2 2ZM5 5L6 5L6 6") == [
        [(0.0, 0.0), (4.0, 0.0), (4.0, -2.5)],
        [(5.0, 5.0), (6.0, 5.0), (6.0, 6.0)],
    ]
