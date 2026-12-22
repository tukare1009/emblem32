"""Loading, cropping, flattening and attention."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from emblem32 import focus
from emblem32.arrays import Array
from emblem32.focus import FeatureSpot, attention_map, face_spots, zoom_to_face
from emblem32.simplify import (
    is_flat,
    load_image,
    normalize,
    redraw_as_polygons,
    reduce_palette,
    square,
)


def color_count(image: Image.Image) -> int:
    return len(np.unique(np.asarray(image).reshape(-1, 3), axis=0))


@pytest.mark.parametrize("mode", ["RGB", "L", "P", "CMYK", "RGBA", "I;16"])
def test_any_mode_loads_as_rgb(tmp_path: Path, mode: str) -> None:
    path = tmp_path / ("x.tif" if mode == "CMYK" else "x.png")
    Image.new(mode, (30, 20)).save(path)
    image = load_image(path)
    assert (image.mode, image.size) == ("RGB", (30, 20))


def test_transparency_becomes_white(tmp_path: Path) -> None:
    image = Image.new("RGBA", (10, 10), (200, 0, 0, 0))
    image.putpixel((5, 5), (10, 20, 30, 255))
    image.save(tmp_path / "a.png")
    loaded = load_image(tmp_path / "a.png")
    assert loaded.getpixel((0, 0)) == (255, 255, 255)
    assert loaded.getpixel((5, 5)) == (10, 20, 30)


def test_exif_rotation_is_applied(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # stored on its side
    Image.new("RGB", (40, 20)).save(tmp_path / "a.jpg", exif=exif)
    assert load_image(tmp_path / "a.jpg").size == (20, 40)


def test_an_enormous_image_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Image.new("RGB", (40, 40)).save(tmp_path / "a.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(OSError, match="too many pixels"):
        load_image(tmp_path / "a.png")


def test_a_file_that_is_not_an_image_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_text("not an image", encoding="utf-8")
    with pytest.raises(OSError):
        load_image(tmp_path / "a.png")


def test_wide_images_keep_the_middle_and_tall_ones_the_top() -> None:
    wide = Image.new("RGB", (300, 100), "black")
    wide.paste("white", (100, 0, 200, 100))
    assert np.asarray(square(wide)).min() == 255
    tall = Image.new("RGB", (100, 300), "black")
    tall.paste("white", (0, 9, 100, 109))
    assert np.asarray(square(tall)).min() == 255
    assert square(tall).size == (512, 512)


def noisy(scene: Image.Image) -> Image.Image:
    noise = np.random.default_rng(0).normal(0, 12, (512, 512, 1))
    return Image.fromarray(np.clip(np.asarray(scene) + noise, 0, 255).astype(np.uint8))


def test_flat_art_is_told_from_textured_images(scene: Image.Image) -> None:
    assert is_flat(scene)
    assert not is_flat(noisy(scene))


def test_palette_is_reduced(scene: Image.Image) -> None:
    assert color_count(reduce_palette(noisy(scene), 6)) <= 6
    assert color_count(reduce_palette(Image.new("RGB", (512, 512), "#123456"), 16)) == 1


@pytest.mark.parametrize("with_saliency", [False, True])
def test_polygons_are_flat_close_and_repeatable(scene: Image.Image, with_saliency: bool) -> None:
    saliency: Array | None = None
    if with_saliency:
        saliency = np.zeros((512, 512), dtype=np.float32)
        saliency[90:340, 130:380] = 1.0
    photo = noisy(scene)
    first = redraw_as_polygons(photo, 6, seed=3, saliency=saliency)
    again = redraw_as_polygons(photo, 6, seed=3, saliency=saliency)
    assert first.tobytes() == again.tobytes()
    assert color_count(first) <= 6
    difference = np.asarray(first, dtype=float) - np.asarray(scene, dtype=float)
    assert np.abs(difference).mean() < 20


def test_large_seeds_work_and_small_ones_are_unchanged(scene: Image.Image) -> None:
    photo = noisy(scene)
    small = redraw_as_polygons(photo, 6, seed=3)
    assert redraw_as_polygons(photo, 6, seed=3 + 2**31).tobytes() == small.tobytes()
    assert color_count(redraw_as_polygons(photo, 6, seed=(2**32 - 1) * 997 + 3)) <= 6


def test_attention_is_one_on_flat_areas_and_higher_on_edges_and_spots(target: Array) -> None:
    weight = attention_map(target, 3.5, [])
    assert weight.shape == (48, 48, 1)
    assert weight[2, 2, 0] == pytest.approx(1.0, abs=0.05)
    assert weight.max() == pytest.approx(4.5)
    spotted = attention_map(target, 0.0, [FeatureSpot(25, 75, 5, 8)])
    y, x = divmod(int(spotted.argmax()), 48)
    assert (x + 0.5) / 48 == pytest.approx(0.25, abs=0.02)
    assert (y + 0.5) / 48 == pytest.approx(0.75, abs=0.02)
    assert spotted.max() == pytest.approx(9.0, rel=0.1)


def test_spots_parse() -> None:
    assert FeatureSpot.parse("53,27") == FeatureSpot(53, 27, 6.0, 8.0)
    assert FeatureSpot.parse("53,27,4,2.5") == FeatureSpot(53, 27, 4, 2.5)
    for bad in ("53", "a,b", "1,2,3,4,5", "1,2,0", "nan,3", "50,50,6,-20", "50,50,inf", "-1,5"):
        with pytest.raises(ValueError):
            FeatureSpot.parse(bad)


def test_an_image_without_a_face_is_left_alone(scene: Image.Image) -> None:
    assert face_spots(scene) == []
    same, zoom = zoom_to_face(scene)
    assert same is scene and zoom == 1.0


def test_a_small_face_is_zoomed_to_and_marked(
    scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No picture of a person is kept in this repository, so the detection is faked.
    monkeypatch.setattr(focus, "_find_face", lambda gray: (200, 200, 100, 100))
    marked = scene.copy()
    ImageDraw.Draw(marked).rectangle((200, 200, 299, 299), fill="red")
    zoomed, zoom = zoom_to_face(marked)
    assert zoom == pytest.approx(512 / 238)
    assert zoomed.size == (512, 512)
    assert zoomed.getpixel((256, 200)) == (255, 0, 0)
    left, right, mouth = face_spots(scene)
    assert left.x < mouth.x < right.x and left.y == right.y < mouth.y


def test_a_face_that_fills_the_frame_is_not_cropped(
    scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(focus, "_find_face", lambda gray: (100, 100, 300, 300))
    assert zoom_to_face(scene) == (scene, 1.0)


def test_sixteen_bit_grays_keep_their_range() -> None:
    ramp = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
    got = np.asarray(normalize(Image.fromarray(ramp)))[..., 0]
    assert got[0, 0] == 0 and got[-1, -1] == 255
    assert got[32, 0] == 128
    plain = Image.fromarray(np.full((8, 8), 200, np.int32))  # 32-bit, but only 8 in use
    assert np.asarray(normalize(plain)).max() == 200
