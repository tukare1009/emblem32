import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from emblem32.export import from_rows, step_cards, template_text, to_rows, write_build
from emblem32.layers import MAX_LAYERS, Layer, render_layers

STACK = [
    Layer("square-full", 0.5, 0.5, 0.5, 0.5, 0.0, color=(31.4, 92.0, 102.0)),
    Layer("heart", 0.254, 0.4, 0.125, 0.2, math.pi / 2, flip=True, color=(255.0, 0.0, 9.6)),
    Layer("cone", 0.7, 0.6, 0.2, 0.15, 6.2829, outline=True, opacity=0.5, color=(1.0, 2.0, 3.0)),
]


def test_rows_use_editor_units() -> None:
    assert to_rows(STACK)[1] == {
        "layer": 2,
        "shape": "Heart",
        "shape_id": "heart",
        "center_x_pct": 25.4,
        "center_y_pct": 40.0,
        "width_pct": 25.0,
        "height_pct": 40.0,
        "rotation_deg": 90.0,
        "flipped": True,
        "outline_only": False,
        "opacity_pct": 100,
        "color_hex": "#ff000a",
    }


def test_rotation_never_reads_360() -> None:
    assert to_rows(STACK)[2]["rotation_deg"] == 0.0


def test_text_lists_every_layer_in_order_with_its_flags() -> None:
    lines = [line for line in template_text(to_rows(STACK)).splitlines() if line[:6] == "Layer "]
    assert [line.split(":")[0] for line in lines] == ["Layer  1", "Layer  2", "Layer  3"]
    assert "[FLIP]" in lines[1]
    assert "[OUTLINE, opacity 50%]" in lines[2]
    assert "[" not in lines[0]


def test_template_reproduces_the_emblem(tmp_path: Path) -> None:
    write_build(STACK, [Image.new("RGB", (512, 512))], tmp_path)
    rows = json.loads((tmp_path / "template.json").read_text(encoding="utf-8"))
    rebuilt = render_layers(from_rows(rows), 512)
    emblem = np.asarray(Image.open(tmp_path / "emblem.png"), dtype=np.float32)
    # The template rounds to 0.1%, which moves edges by up to half a pixel.
    assert np.abs(rebuilt - emblem).mean() < 0.6


def test_every_field_survives_the_template() -> None:
    # A lopsided shape, because flipping a heart changes nothing.
    layer = Layer("half-star", 0.25, 0.4, 0.125, 0.2, math.pi / 2, True, True, 0.25, (1, 2, 3))
    (back,) = from_rows(to_rows([layer]))
    assert (back.shape, back.flip, back.outline) == ("half-star", True, True)
    assert back.color == layer.color
    numbers = [(a.cx, a.cy, a.sx, a.sy, a.theta, a.opacity) for a in (layer, back)]
    assert numbers[1] == pytest.approx(numbers[0])
    lopsided = replace(layer, outline=False, opacity=1.0, color=(255, 255, 255))
    rebuilt = render_layers(from_rows(to_rows([lopsided])), 64)
    assert np.abs(rebuilt - render_layers([lopsided], 64)).max() < 1.0
    assert np.abs(rebuilt - render_layers([replace(lopsided, flip=False)], 64)).max() > 200.0


@pytest.mark.parametrize("count", [0, MAX_LAYERS + 1])
def test_a_stack_the_game_cannot_hold_is_refused(tmp_path: Path, count: int) -> None:
    with pytest.raises(ValueError, match="1 to 32 layers"):
        write_build(STACK[:1] * count, [Image.new("RGB", (512, 512))], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_guide_has_one_card_per_layer_and_ends_on_the_emblem(tmp_path: Path) -> None:
    write_build(STACK, [Image.new("RGB", (512, 512))], tmp_path)
    cards = step_cards(STACK, to_rows(STACK))
    assert len(cards) == 3
    last = np.asarray(cards[-1].crop((272, 8, 528, 264)), dtype=np.float32)
    want = render_layers(STACK, 256)
    assert np.abs(last[2:-2, 2:-2] - want[2:-2, 2:-2]).max() <= 1.0  # inside the frame
    assert Image.open(tmp_path / "guide.png").height == 3 * cards[0].height


def test_a_shorter_build_leaves_no_stale_steps(tmp_path: Path) -> None:
    panel = [Image.new("RGB", (512, 512))]
    write_build(STACK, panel, tmp_path)
    (tmp_path / "steps" / "step_notes.png").touch()
    write_build(STACK[:2], panel, tmp_path)
    left = sorted(p.name for p in (tmp_path / "steps").iterdir())
    assert left == ["step_01.png", "step_02.png", "step_notes.png"]


@pytest.mark.parametrize("theta", [-0.3, 7.0])
def test_any_angle_is_written_between_0_and_360(theta: float) -> None:
    row = to_rows([Layer("heart", 0.5, 0.5, 0.1, 0.1, theta)])[0]
    assert 0.0 <= row["rotation_deg"] < 360.0
