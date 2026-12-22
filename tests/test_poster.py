"""The art style: a face as light and shadow. No network runs here and nobody is shown."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from test_face import someone

from emblem32.flat import Settings, build, draw_emblem, poster
from emblem32.flat.draw import render
from emblem32.flat.face import EYES, IRISES, LIPS, OTHER, Face, has_mustache
from emblem32.flat.poster import best_poster, likeness, poster_sheet, reading, value
from emblem32.flat.sheet import SIZE, Arr, Sheet, regions_of
from emblem32.kinds import PALETTES

ART = Settings(style="art", effort="quick")
Person = tuple[Arr, Face, Arr]


def lit(smile: float = 0.0) -> Person:
    """The drawn person of the other tests, with light from one side."""
    image, face, parts = someone(smile)
    light = np.linspace(1.15, 0.45, image.shape[1])[None, :, None]
    return np.clip(image * light, 0, 255).astype(np.uint8), face, parts


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> Person:
    """The same person, as the networks would report them, in any picture."""
    person = lit()
    monkeypatch.setattr(build, "face_models", lambda: Path("models"))
    monkeypatch.setattr(build, "find_face", lambda *_: person[1])
    monkeypatch.setattr(build, "name_parts", lambda *_: person[2])
    monkeypatch.setattr(build, "has_mustache", lambda *_: False)
    monkeypatch.setattr(poster, "look_again", lambda *_: (12.0, person[1].points))
    return person


def with_glasses(person: Person) -> Person:
    image, face, parts = person
    frame = np.zeros((256, 256), np.uint8)
    for k in (0, 1):
        x, y = (int(v) for v in face.points[IRISES[k][0]] * 256)
        cv2.rectangle(frame, (x - 15, y - 11), (x + 15, y + 11), 1, 3)
    parts = np.where(frame > 0, 0, parts)
    parts[OTHER] = frame
    big = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    return np.where(big[..., None], np.uint8(20), image), face, parts


def tone_at(sheet_picture: Arr, point: Arr) -> int:
    x, y = (int(v * len(sheet_picture)) for v in point)
    return int(sheet_picture[y, x].astype(int).sum())


@pytest.mark.parametrize("palette", list(PALETTES))
def test_a_poster_has_only_its_own_colors(palette: str) -> None:
    sheet = poster_sheet(*lit(), palette)
    colors = {f"#{r:02x}{g:02x}{b:02x}" for r, g, b in sheet.palette}
    assert colors <= set(PALETTES[palette])
    assert len(colors) >= 4
    assert f"#{bytes(sheet.palette[sheet.labels[0, 0]]).hex()}" == PALETTES[palette][-1]


def test_the_features_are_in_the_light_and_shadow() -> None:
    _, face, _ = person = lit()
    picture = poster_sheet(*person).picture(SIZE)
    for k in (0, 1):
        eye = face.points[EYES[k]]
        iris, corner = face.points[IRISES[k][0]], [eye[:, 0].min() + 0.008, eye[:, 1].mean()]
        assert tone_at(picture, iris) < tone_at(picture, np.array(corner))
    shut = tone_at(picture, face.points[LIPS].mean(0))
    smiling = lit(0.02)
    laugh = poster_sheet(*smiling).picture(SIZE)
    assert shut < 200 < 600 < tone_at(laugh, smiling[1].points[LIPS].mean(0))


def test_a_mustache_is_drawn_only_if_asked_for() -> None:
    person = lit()
    without, with_one = (poster_sheet(*person, mustache=m).labels for m in (False, True))
    changed = np.argwhere(without != with_one) / SIZE
    assert 0.002 < len(changed) / SIZE**2 < 0.05
    assert changed[:, 0].min() > 0.5 and changed[:, 0].max() < 0.7  # nose to chin


def with_mustache(person: Person) -> Person:
    """Points that the detector needs, and hair on the upper lip."""
    image, face, parts = person
    points = face.points.copy()
    points[[61, 291, 40, 270, 0]] = [
        [0.43, 0.6],
        [0.57, 0.6],
        [0.46, 0.58],
        [0.54, 0.58],
        [0.5, 0.575],
    ]
    points[[205, 50, 101, 36]] = [[0.38, 0.58], [0.34, 0.52], [0.4, 0.49], [0.43, 0.54]]
    points[[425, 280, 330, 266]] = [[0.62, 0.58], [0.66, 0.52], [0.6, 0.49], [0.57, 0.54]]
    noise = np.random.default_rng(0).integers(0, 60, (512, 512, 1))
    y, x = np.mgrid[:512, :512] / 512
    lip = (abs(y - 0.558) < 0.018) & (abs(x - 0.5) < 0.07)
    return np.where(lip[..., None], noise, image).astype(np.uint8), Face(points, 18.0, 0.0), parts


def test_a_mustache_is_found_and_can_be_overruled(
    seen: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build, "has_mustache", has_mustache)
    image, face, _ = with_mustache(someone())
    monkeypatch.setattr("emblem32.flat.face.name_parts", lambda *_: np.full((6, 512, 512), 0.02))
    assert has_mustache(image, face, Path("models"))
    assert not has_mustache(someone()[0], face, Path("models"))
    monkeypatch.setattr(build, "find_face", lambda *_: face)
    told = []

    def heard(*asked: Any) -> Sheet:
        told.append(asked[5])
        return best_poster(*asked)

    monkeypatch.setattr(build, "best_poster", heard)
    for wish in (None, False, True):
        draw_emblem(image, replace(ART, mustache=wish))
    assert told == [True, False, True]


@pytest.mark.parametrize("wish", [None, True, False])
def test_a_look_tells_what_was_found(seen: Person, wish: bool | None) -> None:
    look = build.look_at(seen[0], replace(ART, mustache=wish))
    assert (look.kind, look.face, look.glasses, look.mustache) == (
        "face",
        seen[1],
        False,
        bool(wish),
    )
    clean = build.look_at(seen[0], Settings(kind="face"))
    assert clean.face is seen[1] and len(clean.sheet.palette) > 5


def test_glasses_are_two_whole_rings_on_top(seen: Person, monkeypatch: pytest.MonkeyPatch) -> None:
    assert poster_sheet(*seen).marks == ()
    image, face, parts = with_glasses(seen)
    rings = poster_sheet(image, face, parts).marks
    assert len(rings) == 2
    for (_, pose, _), k in zip(rings, (0, 1), strict=True):
        assert np.abs(pose[:2] - face.points[IRISES[k][0]]).max() < 0.03
    monkeypatch.setattr(build, "name_parts", lambda *_: parts)
    top = draw_emblem(image, ART).layers[-2:]
    assert [v.shape for v in top] == ["circle-02"] * 2
    assert [(v.cx, v.cy) for v in top] == [(p[0], p[1]) for _, p, _ in rings]


def test_the_simplest_of_the_good_drafts_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    person = lit()
    monkeypatch.setattr(poster, "value", lambda *_: 0.0)
    need = {}
    real = poster.poster_sheet

    def counted(*args: object) -> Sheet:
        out = real(*args)  # type: ignore[arg-type]
        need[id(out)] = len(np.unique(regions_of(out.labels)))
        return out

    monkeypatch.setattr(poster, "poster_sheet", counted)
    best = best_poster(*person, Path("models"), "ember", False, 1)
    assert need[id(best)] <= np.median(list(need.values()))


def test_an_emblem_in_the_art_style(seen: Person) -> None:
    steps: list[float] = []
    emblem = draw_emblem(seen[0], replace(ART, palette="moss"), lambda done, _: steps.append(done))
    assert emblem.kind == "face"
    assert 20 <= len(emblem.layers) <= 32
    assert {f"#{r:02x}{g:02x}{b:02x}" for r, g, b in emblem.colors} <= set(PALETTES["moss"])
    assert steps == sorted(steps) and steps[-1] == pytest.approx(1)
    drawn, aim = render(emblem.layers, SIZE), emblem.sheet.picture(SIZE)
    assert (np.abs(drawn.astype(int) - aim).max(-1) > 40).mean() < 0.12
    again = draw_emblem(seen[0], replace(ART, palette="moss"))
    assert again.layers == emblem.layers


def test_few_layers_are_enough_for_a_poster(seen: Person) -> None:
    assert len(draw_emblem(seen[0], replace(ART, layers=8)).layers) <= 8


def test_the_judge_knows_a_face_from_its_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    image, face, _ = lit()
    models = Path("models")
    monkeypatch.setattr(poster, "look_again", lambda *_: (12.0, face.points))
    assert reading(image, face, models) == pytest.approx(12)
    monkeypatch.setattr(poster, "look_again", lambda *_: (12.0, face.points + 0.02))
    assert reading(image, face, models) < 10
    monkeypatch.setattr(poster, "look_again", lambda *_: (0.0, face.points))
    assert reading(image, face, models) == pytest.approx(0)
    assert likeness(image, image, face) == pytest.approx(1)
    assert likeness(255 - image, image, face) < 0
    assert abs(likeness(np.full_like(image, 90), image, face)) < 0.1
    assert value(image, image, face, models) == pytest.approx(25)


def test_the_art_style_needs_a_face(seen: Person, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "find_face", lambda *_: None)
    with pytest.raises(ValueError, match="no face"):
        draw_emblem(seen[0], ART)
    for wrong in ({"kind": "scene"}, {"box": (0.1, 0.1, 0.9, 0.9)}, {"palette": "x"}):
        with pytest.raises(ValueError):
            replace(ART, **wrong)
    with pytest.raises(ValueError):
        Settings(style="x")
