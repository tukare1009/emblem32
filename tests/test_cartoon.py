"""The cartoon style: a face in whole, plain parts. No network runs here and nobody is shown."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from test_face import someone
from test_poster import with_glasses

from emblem32.flat import Settings, build, draw_emblem
from emblem32.flat.cartoon import cartoon_sheet
from emblem32.flat.color import oklab
from emblem32.flat.draw import render
from emblem32.flat.face import BROWS, CLOTHES, GROUND, HAIR, OTHER, SKIN, Face
from emblem32.flat.outline import coverage
from emblem32.flat.sheet import SIZE, Arr, Sheet

Person = tuple[Arr, Face, Arr]


def person(smile: float = 0.0) -> Person:
    """The drawn person of the other tests, with the middle of the face filled in."""
    image, face, parts = someone(smile)
    points = face.points.copy()
    for i, y in ((168, 0.42), (195, 0.46), (4, 0.51), (18, 0.65), (199, 0.68)):
        points[i] = 0.5, y
    points[[205, 425, 151]] = [[0.4, 0.55], [0.6, 0.55], [0.5, 0.25]]
    return image, Face(points, 18.0, 0.0), parts


def painted(who: Person, where: Arr, color: str) -> Person:
    """The same person with something painted over the picture. `where` is 512 wide."""
    paint = np.array(list(bytes.fromhex(color[1:])), np.uint8)
    image = np.where(where[..., None], paint, who[0])
    return image, who[1], who[2]


def grid() -> tuple[Arr, Arr]:
    y, x = (np.mgrid[:512, :512] + 0.5) / 512
    return x, y


def color_at(sheet: Sheet, x: float, y: float) -> Arr:
    picture = sheet.palette[sheet.labels].astype(np.uint8)
    out: Arr = oklab(picture)[int(y * SIZE), int(x * SIZE)]
    return out


def near(a: Arr, b: Arr) -> bool:
    return bool(np.linalg.norm(a - b) < 0.05)


def test_a_face_is_whole_and_has_one_shade() -> None:
    sheet = cartoon_sheet(*person())
    left, right = color_at(sheet, 0.36, 0.52), color_at(sheet, 0.66, 0.52)
    assert abs(left[0] - right[0]) > 0.05  # one side is in the shade
    assert near(color_at(sheet, 0.5, 0.25), max(left, right, key=lambda c: c[0]))
    assert sheet.ground is not None and sheet.ground[5, 5] and not sheet.ground[SIZE // 2].all()


@pytest.mark.parametrize("smile", [0.0, 0.02])
def test_every_feature_is_there(smile: float) -> None:
    sheet = cartoon_sheet(*person(smile))
    middles = np.array([pose[:2] for _, pose, _ in sheet.marks])
    for x, y in ((0.41, 0.42), (0.59, 0.42), (0.41, 0.365), (0.59, 0.365), (0.5, 0.6)):
        assert np.hypot(*(middles - [x, y]).T).min() < 0.03
    mouth = color_at(sheet, 0.5, 0.6)
    assert mouth[0] > 0.85 if smile else mouth[0] < 0.5


def test_an_open_mouth_without_teeth_is_dark_with_a_band() -> None:
    who = person(0.02)
    x, y = grid()
    sheet = cartoon_sheet(
        *painted(who, np.hypot((x - 0.5) / 0.056, (y - 0.6) / 0.025) < 1, "#301010")
    )
    assert color_at(sheet, 0.5, 0.612)[0] < 0.4


def test_glasses_are_two_equal_rims_and_a_bridge() -> None:
    plain, worn = cartoon_sheet(*person()), cartoon_sheet(*with_glasses(person()))
    dark = [pose for _, pose, color in worn.marks if worn.palette[color].max() < 60]
    left, right = sorted((p for p in dark if p[2:4].min() > 0.03), key=lambda p: p[0])
    assert np.allclose(sorted(left[2:4]), sorted(right[2:4]))
    assert abs(left[0] - 0.41) < 0.02 and abs(right[0] - 0.59) < 0.02
    assert any(abs(p[0] - 0.5) < 0.02 and p[1] < 0.45 for p in dark)
    assert len(worn.marks) == len(plain.marks) + 3  # five more shapes, and no lids


def test_something_in_front_of_one_eye_is_no_pair_of_glasses() -> None:
    image, face, parts = with_glasses(person())
    parts[5][:, 128:] = 0
    assert len(cartoon_sheet(image, face, parts).marks) == len(cartoon_sheet(*person()).marks)


def test_a_beard_is_drawn_and_a_shadow_is_not() -> None:
    who = person()
    x, y = grid()
    inside = np.hypot((x - 0.5) / 0.2, (y - 0.45) / 0.27) < 1
    beard = inside & (y > 0.54) & ~(np.hypot((x - 0.5) / 0.07, (y - 0.6) / 0.025) < 1)
    bare, grown = cartoon_sheet(*who), cartoon_sheet(*painted(who, beard, "#4a3020"))
    assert color_at(grown, 0.42, 0.66)[0] < color_at(bare, 0.42, 0.66)[0] - 0.2
    dim = cartoon_sheet(*painted(who, inside & (y > 0.64), "#b98060"))
    assert near(color_at(dim, 0.45, 0.66), color_at(bare, 0.45, 0.66))


def test_a_rough_upper_lip_is_a_mustache() -> None:
    who = person()
    x, y = grid()
    lip = (abs(x - 0.5) < 0.07) & (y > 0.532) & (y < 0.575)
    rough = np.random.default_rng(0).random((512, 512)) < 0.75
    grown = cartoon_sheet(*painted(who, lip & rough, "#2a1a10"))
    assert color_at(grown, 0.5, 0.56)[0] < color_at(cartoon_sheet(*who), 0.5, 0.56)[0] - 0.1


def test_a_bald_head_is_one_round_shape() -> None:
    image, face, parts = person()
    parts = parts.copy()
    parts[GROUND] += parts[HAIR]
    parts[HAIR] = 0
    sheet = cartoon_sheet(image, face, parts)
    shape, pose, _ = sheet.marks[0]
    top = coverage(shape, pose, SIZE)[int(0.27 * SIZE)] > 0
    assert 0.2 < top.mean() < 0.45


def test_high_hair_without_a_direction_gets_curls() -> None:
    image, face, parts = moved(person(), 0.7, (0.0, 0.1))
    x, y = grid()
    hair = (np.hypot((x - 0.5) / 0.27, (y - 0.42) / 0.3) < 1) & (parts_at(parts, SKIN) < 0.5)
    spots = cv2.GaussianBlur(np.random.default_rng(1).random((512, 512)), (0, 0), 3)
    lumps = np.where(spots > np.median(spots), 90, 25).astype(np.uint8)
    image = np.where(hair[..., None], lumps[..., None], image)
    small = cv2.resize(hair.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0.5
    parts = np.where(small, 0, parts)
    parts[HAIR] = np.maximum(parts[HAIR], small)
    marks = cartoon_sheet(image, face, parts).marks
    assert len({(shape, *np.round(pose[2:4], 5)) for shape, pose, _ in marks[:8]}) == 1


def parts_at(parts: Arr, part: int) -> Arr:
    out: Arr = cv2.resize(parts[part], (512, 512), interpolation=cv2.INTER_LINEAR)
    return out


def test_a_shirt_and_a_tie_and_shoulders_taken_for_the_ground() -> None:
    image, face, parts = person()
    x, y = grid()
    dressed = image.copy()
    dressed[y > 0.86 - 0.1 * (1 - abs(x - 0.5) * 2)] = (25, 30, 45)
    dressed[(abs(x - 0.5) < 0.12) & (y > 0.8)] = (245, 245, 245)
    dressed[(abs(x - 0.5) < 0.03) & (y > 0.84)] = (190, 20, 30)
    parts = parts.copy()
    small = np.mgrid[:256, :256][1] / 256
    aside = (abs(small - 0.5) > 0.16) & (parts[CLOTHES] > 0)
    parts[GROUND][aside], parts[CLOTHES][aside] = 1, 0
    sheet = cartoon_sheet(dressed, face, parts)
    coat, shirt, tie = (color_at(sheet, x, 0.96) for x in (0.12, 0.41, 0.5))
    assert coat[0] < 0.4 and shirt[0] > 0.8 and tie[1] > 0.1


def brows(sheet: Sheet, y: float) -> list[Arr]:
    """The poses of the two marks nearest to where the brows are."""
    out = []
    for x in (0.41, 0.59):
        out.append(min((p for _, p, _ in sheet.marks), key=lambda p: np.hypot(p[0] - x, p[1] - y)))
    return out


def test_brows_stay_as_they_are_unless_they_scowl() -> None:
    image, face, parts = person()
    sheets = []
    for down in (-0.015, 0.02):
        points = face.points.copy()
        for group in BROWS:
            points[group] += [0, down]
        sheets.append(cartoon_sheet(image, Face(points, 18.0, 0.0), parts))
    calm, angry = brows(sheets[0], 0.35), brows(sheets[1], 0.385)
    assert all(abs(p[1] - 0.35) < 0.011 for p in calm)
    assert all(p[1] > 0.385 for p in angry)  # lower than where they really are
    thick = [min(p[2:4]) for p in (*calm, *angry)]
    assert min(thick[2:]) > max(thick[:2])  # and drawn as bars


def test_a_small_face_keeps_both_pupils() -> None:
    sheet = cartoon_sheet(*moved(person(), 0.4, (0.0, 0.0)))
    pupils = [pose for _, pose, color in sheet.marks if sheet.palette[color].max() < 30]
    near_eyes = [p for p in pupils if abs(p[1] - 0.468) < 0.02 and max(p[2:4]) < 0.02]
    assert all(any(abs(p[0] - x) < 0.011 for p in near_eyes) for x in (0.464, 0.536))


def test_a_hat_is_worn_and_no_bald_head_drawn() -> None:
    image, face, parts = person()
    x, y = grid()
    hat = (abs(x - 0.5) < 0.27) & (y > 0.05) & (y < 0.3)
    small = cv2.resize(hat.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    parts = np.where(small, 0, parts)
    parts[OTHER][small] = 1
    parts[GROUND] += parts[HAIR]
    parts[HAIR] = 0
    sheet = cartoon_sheet(*painted((image, face, parts), hat, "#c03030"))
    assert color_at(sheet, 0.5, 0.15)[1] > 0.1 and color_at(sheet, 0.3, 0.2)[1] > 0.1


def test_lights_lie_on_bare_skin_and_can_be_set_by_hand() -> None:
    who = person()
    x, y = grid()
    inside = np.hypot((x - 0.5) / 0.2, (y - 0.45) / 0.27) < 1
    beard = inside & (y > 0.54) & ~(np.hypot((x - 0.5) / 0.07, (y - 0.6) / 0.025) < 1)
    bare, grown = cartoon_sheet(*who), cartoon_sheet(*painted(who, beard, "#4a3020"))
    assert any(abs(pose[1] - 0.68) < 0.02 for pose, _ in bare.touches)
    assert not any(pose[1] > 0.62 for pose, _ in grown.touches)
    for sheet in (bare, cartoon_sheet(*moved(who, 1.0, (0.4, 0.0)))):
        for pose, _ in sheet.touches:
            assert 0 < pose[0] < 1 and 0 < pose[1] < 1 and pose[2:4].min() >= 0.005
            assert np.allclose(pose[:2] * 100, np.round(pose[:2] * 100))
            assert np.allclose(pose[2:4] * 200, np.round(pose[2:4] * 200))


@pytest.mark.parametrize(("layers", "colors"), [(4, 0), (8, 0), (32, 4)])
def test_the_limits_hold_for_the_plan(layers: int, colors: int) -> None:
    sheet = cartoon_sheet(*person(0.02), layers, colors)
    assert len(sheet.marks) <= layers * 3 // 4
    if colors:
        assert len(sheet.palette) <= colors and not sheet.touches


def moved(who: Person, scale: float, move: tuple[float, float]) -> Person:
    """The same person smaller, or partly out of the picture."""
    image, face, parts = who
    to = np.array([[scale, 0, 0], [0, scale, 0]], float)
    to[:, 2] = (0.5 - 0.5 * scale + np.array(move)) * 256
    there = np.stack([cv2.warpAffine(p, to, (256, 256)) for p in parts])
    there[GROUND][there.sum(0) == 0] = 1
    way = cv2.BORDER_REPLICATE
    picture = cv2.warpAffine(image, to * [1, 1, 2], (512, 512), borderMode=way)
    return picture, Face((face.points - 0.5) * scale + 0.5 + move, 18.0, 0.0), there


def test_a_face_half_out_of_the_picture_is_drawn() -> None:
    for scale, move in ((0.4, (0.0, 0.0)), (1.0, (0.0, 0.45)), (1.0, (0.4, 0.0))):
        assert len(cartoon_sheet(*moved(person(0.02), scale, move)).palette) > 2


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> Person:
    who = person(0.02)
    monkeypatch.setattr(build, "face_models", lambda: Path("models"))
    monkeypatch.setattr(build, "find_face", lambda *_: who[1])
    monkeypatch.setattr(build, "name_parts", lambda *_: who[2])
    return who


def test_an_emblem_in_the_cartoon_style_uses_every_layer(seen: Person) -> None:
    settings = Settings(style="cartoon", effort="quick")
    emblem = draw_emblem(seen[0], settings)
    again = draw_emblem(seen[0], settings)
    assert emblem.kind == "face" and len(emblem.layers) == 32
    assert emblem.layers == again.layers
    plan = emblem.sheet.picture(256).astype(int)
    apart = np.abs(render(emblem.layers, 256, 2).astype(int) - plan).max(-1)
    assert (apart > 60).mean() < 0.06
    few = draw_emblem(seen[0], Settings(style="cartoon", effort="quick", layers=12, colors=5))
    assert len(few.layers) <= 12 and len(few.colors) <= 5


def test_the_cartoon_style_is_for_faces_only(seen: Person, monkeypatch: pytest.MonkeyPatch) -> None:
    for wrong in ({"kind": "scene"}, {"box": (0.1, 0.1, 0.9, 0.8)}):
        with pytest.raises(ValueError, match="faces only"):
            Settings(style="cartoon", **wrong)
    monkeypatch.setattr(build, "find_face", lambda *_: None)
    with pytest.raises(ValueError, match="no face"):
        draw_emblem(seen[0], Settings(style="cartoon"))
