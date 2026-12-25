"""A photograph's subject drawn by its parts. The finder itself is stood in for."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from emblem32.flat import parts
from emblem32.flat.build import Settings, make_sheet
from emblem32.flat.color import distance, oklab
from emblem32.flat.parts import find_parts, parts_of, parts_sheet
from emblem32.flat.sheet import Arr

SIDE = 512
Y, X = np.mgrid[:SIDE, :SIDE]


@pytest.fixture(autouse=True)
def nothing_remembered() -> Iterator[None]:
    parts._kept.clear()
    yield
    parts._kept.clear()


def disc(x: float, y: float, r: float) -> Arr:
    out: Arr = np.hypot(X - x * SIDE, Y - y * SIDE) < r * SIDE
    return out


def animal() -> tuple[Arr, Arr, list[Arr]]:
    """A brown body, a head hardly lighter than it, and an eye with a dark middle."""
    body, head, eye = disc(0.42, 0.6, 0.27), disc(0.68, 0.32, 0.15), disc(0.7, 0.3, 0.035)
    image = np.full((SIDE, SIDE, 3), (150, 190, 220), np.uint8)
    image[body], image[head] = (120, 80, 50), (128, 86, 55)
    image[eye], image[disc(0.7, 0.3, 0.014)] = (230, 200, 60), (15, 15, 15)
    return image, body | head, [head, eye]


def at(sheet: Any, x: float, y: float) -> Arr:
    size = len(sheet.labels)
    out: Arr = oklab(sheet.palette)[sheet.labels[int(y * size), int(x * size)]]
    return out


def test_parts_that_touch_can_be_told_apart() -> None:
    image, subject, masks = animal()
    sheet = parts_sheet(image, subject, masks)
    head, body, ground = at(sheet, 0.6, 0.25), at(sheet, 0.35, 0.7), at(sheet, 0.05, 0.05)
    assert float(distance(head, body)) > 0.08
    assert float(distance(ground, body)) > 0.08
    assert at(sheet, 0.7, 0.3)[0] < 0.25  # the eye's dark middle
    assert at(sheet, 0.723, 0.3)[0] > at(sheet, 0.7, 0.3)[0] + 0.2
    assert sheet.ground is not None and sheet.ground[2, 2]


def test_a_subject_without_parts_is_still_drawn() -> None:
    image, subject, _ = animal()
    sheet = parts_sheet(image, subject, [])
    assert float(distance(at(sheet, 0.35, 0.7), at(sheet, 0.05, 0.05))) > 0.08


def test_colors_are_no_more_than_asked() -> None:
    image, subject, masks = animal()
    for most in (2, 3):
        assert len(parts_sheet(image, subject, masks, most=most).palette) <= most + 1


def test_several_long_dark_lines_become_stripes() -> None:
    image = np.full((SIDE, SIDE, 3), (235, 235, 235), np.uint8)
    subject = disc(0.5, 0.5, 0.38)
    image[subject] = (205, 120, 50)
    for k in range(6):
        image[(np.abs(X - (0.27 + 0.09 * k) * SIDE) < 5) & (np.abs(Y - 0.5 * SIDE) < 70)] = 20
    sheet = parts_sheet(image, subject, [])
    dark = [at(sheet, 0.27 + 0.09 * k, 0.5)[0] < at(sheet, 0.315, 0.5)[0] - 0.15 for k in range(6)]
    assert sum(dark) >= 5


class Encoder:
    def run(self, _: None, given: dict[str, Arr]) -> list[Arr]:
        assert given["input_image"].shape == (1024, 1024, 3)
        return [np.zeros((1, 256, 64, 64), np.float32)]


class Decoder:
    """Sure of one disc, unsure of a second, and shaky about a third."""

    asked = 0

    def run(self, _: None, given: dict[str, Arr]) -> list[Any]:
        Decoder.asked += 1
        y, x = np.mgrid[:256, :256]
        sharp = np.where(np.hypot(x - 90, y - 90) < 30, 8.0, -8.0)
        other = np.where(np.hypot(x - 170, y - 170) < 30, 8.0, -8.0)
        shaky = (40 - np.hypot(x - 128, y - 128)) / 20
        masks = np.stack([sharp, sharp, other, shaky])[None]
        return [None, np.array([[0.99, 0.95, 0.5, 0.95]]), masks]


@pytest.fixture
def finder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(parts, "can_run", lambda: True)
    monkeypatch.setattr(parts, "model_path", lambda sha, name: tmp_path / name)
    monkeypatch.setattr(parts, "_sessions", lambda *_: (Encoder(), Decoder()))


@pytest.mark.usefixtures("finder")
def test_only_masks_the_finder_is_sure_of_are_kept_once() -> None:
    image, _, _ = animal()
    subject = np.ones((SIDE, SIDE), bool)
    found = find_parts(image, subject, points=4)
    assert len(found) == 1
    y, x = np.nonzero(found[0])
    assert abs(x.mean() / SIDE - 90 / 256) < 0.01 and abs(y.mean() / SIDE - 90 / 256) < 0.01

    Decoder.asked = 0
    parts_of(image, subject)
    once = Decoder.asked
    parts_of(image, subject)
    assert once > 0 and Decoder.asked == once
    assert find_parts(image, np.zeros((SIDE, SIDE), bool)) == []


@pytest.mark.usefixtures("finder")
def test_only_a_photo_is_drawn_by_its_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    image, subject, masks = animal()
    monkeypatch.setattr("emblem32.flat.build.find_subject", lambda *_: subject)
    monkeypatch.setattr("emblem32.flat.build.parts_of", lambda *_: masks)
    light, _ = make_sheet(image, Settings(kind="photo"))
    by_parts, kind = make_sheet(image, Settings(kind="photo", parts=True))
    assert kind == "photo" and (light.labels != by_parts.labels).any()
    drawn = [make_sheet(image, Settings(kind="drawing", parts=p))[0].labels for p in (False, True)]
    assert (drawn[0] == drawn[1]).all()


def test_what_is_missing_is_named(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    image, subject, _ = animal()
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path))
    monkeypatch.setattr(parts, "can_run", lambda: False)
    with pytest.raises(ValueError, match="onnxruntime"):
        find_parts(image, subject)
    monkeypatch.setattr(parts, "can_run", lambda: True)
    with pytest.raises(ValueError, match="45 MB"):
        find_parts(image, subject)


def test_the_part_finder_is_checked_and_fetched_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path))
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        return b"model"

    monkeypatch.setattr(parts, "download", fake)
    with pytest.raises(ValueError, match="not the file"):
        parts.fetch_parts()
    assert not parts.has_files()
    sha = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setattr(parts, "_FILES", {"one.onnx": sha, "two.onnx": sha})
    asked.clear()
    parts.fetch_parts()
    parts.fetch_parts()
    assert parts.has_files() and [u.rsplit("/", 1)[1] for u in asked] == ["one.onnx", "two.onnx"]
