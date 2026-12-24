"""One part drawn again, the rest held still."""

from dataclasses import replace

import numpy as np
import pytest

from emblem32.flat.build import Spot
from emblem32.flat.compose import CENTER, PAIR
from emblem32.flat.draw import render
from emblem32.flat.redraw import _paint, _repainted, _stacked, redraw
from emblem32.flat.sheet import SIZE, Sheet
from emblem32.layers import Layer

BLUE, ORANGE, BROWN = (40.0, 70.0, 95.0), (245.0, 125.0, 0.0), (65.0, 40.0, 15.0)


def layer(shape: str, x: float, y: float, w: float, h: float, color: tuple[float, ...]) -> Layer:
    r, g, b = color
    return Layer(
        shape=shape, cx=x, cy=y, sx=w, sy=h, theta=0.0, flip=False, outline=False,
        opacity=1.0, color=(r, g, b),
    )  # fmt: skip


def scene() -> tuple[list[Layer], Sheet]:
    """A disc with two eyes, whose plan also has a mouth."""
    layers = [
        layer("square-full", 0.5, 0.5, 0.52, 0.52, BLUE),
        layer("full-circle", 0.5, 0.5, 0.4, 0.4, ORANGE),
        layer("full-circle", 0.35, 0.4, 0.06, 0.06, BROWN),
        layer("full-circle", 0.65, 0.4, 0.06, 0.06, BROWN),
    ]
    mouth = layer("square-full", 0.5, 0.7, 0.14, 0.05, BROWN)
    palette = np.array([BLUE, ORANGE, BROWN])
    pixels = render([*layers, mouth], SIZE, 1)
    gap = ((pixels[:, :, None].astype(float) - palette[None, None]) ** 2).sum(-1)
    return layers, Sheet(gap.argmin(-1).astype(np.uint8), palette, pixels, axis=0.5)


def test_a_missing_part_is_drawn_and_the_rest_stays() -> None:
    layers, sheet = scene()
    news: list[float] = []
    out = redraw(
        layers, sheet, Spot(0.5, 0.7, 0.2), rounds=3, moves=40, res=128,
        on_step=lambda done, _: news.append(done),
    )  # fmt: skip
    before, after, plan = render(layers, SIZE, 1), render(out, SIZE, 1), sheet.picture(SIZE)
    y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / SIZE
    away = np.hypot(x - 0.5, y - 0.7)
    wrong = [(np.abs(p.astype(int) - plan).max(-1) > 8)[away < 0.2].mean() for p in (before, after)]
    assert wrong[1] < 0.4 * wrong[0]
    assert (before != after).any(-1)[away > 0.23].mean() < 0.02
    assert len(out) <= 32
    assert news == sorted(news) and news[-1] == 1


def test_colors_changed_by_hand_are_kept() -> None:
    layers, sheet = scene()
    green = (20.0, 160.0, 60.0)
    layers[1] = replace(layers[1], color=green)
    out = redraw(layers, sheet, Spot(0.5, 0.7, 0.2), rounds=2, moves=30, res=128)
    used = {v.color for v in out}
    assert green in used
    assert ORANGE not in used


def test_a_large_area_in_another_color_was_changed_by_hand_a_small_one_was_lost() -> None:
    plan = np.zeros((20, 20), np.uint8)
    plan[:, 10:] = 1
    plan[0, 0] = 2
    now = np.zeros((20, 20), np.uint8)
    out = _repainted(plan, now, {0}, 3)
    assert (out[:, 10:] == 0).all()
    assert out[0, 0] == 2


def test_the_light_in_an_eye_stays_as_it_is() -> None:
    layers, sheet = scene()
    glint = layer("full-circle", 0.36, 0.39, 0.005, 0.005, (255.0, 255.0, 255.0))
    shine = layer("full-circle", 0.5, 0.2, 0.03, 0.02, (250.0, 200.0, 150.0))
    touch = np.array([0.5, 0.2, 0.03, 0.02, 0.0, 0.0]), np.array(shine.color)
    sheet = replace(sheet, touches=(touch,))
    spot = Spot(0.35, 0.4, 0.1)
    out = redraw([*layers, shine, glint], sheet, spot, most=8, rounds=2, moves=20, res=128)
    assert out[-2:] == [shine, glint]
    assert len(out) <= 8


def test_twins_are_held_as_one_pair() -> None:
    layers, sheet = scene()
    _, colors = _paint(layers, sheet)
    stack = _stacked(layers, colors, sheet)
    assert stack.mode[1:] == [CENTER, PAIR]
    assert len(_stacked(layers, colors, replace(sheet, axis=None)).mode) == 4


def test_an_emblem_without_a_ground_is_refused() -> None:
    layers, sheet = scene()
    with pytest.raises(ValueError, match="bottom layer"):
        redraw(layers[1:], sheet, Spot(0.5, 0.7))
