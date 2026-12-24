"""Faces: found by networks, drawn part by part. No network runs here and nobody is shown."""

import hashlib
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from emblem32.flat import Settings, build, draw_emblem, subject
from emblem32.flat import face as faces
from emblem32.flat.build import make_sheet
from emblem32.flat.draw import render
from emblem32.flat.face import (
    BODY,
    BROWS,
    CLOTHES,
    EYES,
    GROUND,
    HAIR,
    IRISES,
    LIPS,
    MOUTH,
    OTHER,
    OVAL,
    SKIN,
    Face,
    is_human,
)
from emblem32.flat.marks import fit
from emblem32.flat.outline import coverage
from emblem32.flat.portrait import portrait_sheet
from emblem32.flat.sheet import SIZE, Arr
from emblem32.shapes import SHAPE_IDS


def ring(count: int, x: float, y: float, wide: float, high: float, start: float) -> Arr:
    """Points around an ellipse, clockwise on the canvas from an angle in quarter turns."""
    turn = (np.arange(count) / count * 4 + start) * np.pi / 2
    return np.stack([x + wide * np.cos(turn), y + high * np.sin(turn)], -1)


def someone(smile: float = 0.0) -> tuple[Arr, Face, Arr]:
    """(picture, face, parts) of a drawn person who does not exist."""
    points = np.full((478, 2), 0.5)
    points[OVAL] = ring(len(OVAL), 0.5, 0.45, 0.2, 0.27, 3)
    for k, x in enumerate((0.41, 0.59)):
        points[EYES[k]] = ring(16, x, 0.42, 0.04, 0.018, 2)
        points[IRISES[k][0]] = x, 0.42
        points[IRISES[k][1:]] = ring(4, x, 0.42, 0.015, 0.015, 0)
        points[BROWS[k]] = ring(10, x, 0.365, 0.05, 0.012, 2)
    points[LIPS] = ring(20, 0.5, 0.6, 0.07, 0.025 + smile, 2)
    points[MOUTH] = ring(20, 0.5, 0.6, 0.055, 0.004 + smile, 2)
    points[[98, 97, 2, 326, 327]] = [[x, 0.53] for x in (0.47, 0.485, 0.5, 0.515, 0.53)]
    points[[64, 294]] = [[0.465, 0.52], [0.535, 0.52]]

    n = 512
    image = Image.new("RGB", (n, n), "#35507a")
    kinds = Image.new("L", (n, n), GROUND)
    for box, color, kind in (
        ((0.27, 0.1, 0.73, 0.6), "#3a2418", HAIR),
        ((0.2, 0.8, 0.8, 1.3), "#7a2030", CLOTHES),
        ((0.42, 0.6, 0.58, 0.86), "#b98060", BODY),
        ((0.3, 0.18, 0.7, 0.72), "#d8a07c", SKIN),
    ):
        spot = tuple(v * n for v in box)
        ImageDraw.Draw(image).ellipse(spot, fill=color)
        ImageDraw.Draw(kinds).ellipse(spot, fill=kind)
    pen = ImageDraw.Draw(image)
    for part, color in (
        *((b, "#3a2418") for b in BROWS),
        *((e, "#f4f0ea") for e in EYES),
        *((i[1:], "#2a1a10") for i in IRISES),
        (LIPS, "#b04a50"),
        (MOUTH, "#f8f4f0" if smile else "#301010"),
    ):
        pen.polygon([tuple(p * n) for p in points[part]], fill=color)
    small = np.asarray(kinds.resize((256, 256), Image.Resampling.NEAREST))
    parts = np.stack([(small == k).astype(np.float32) for k in range(6)])
    return np.asarray(image), Face(points, 18.0, 0.0), parts


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> tuple[Arr, Face, Arr]:
    """The same person, as the networks would report them."""
    image, face, parts = someone()
    monkeypatch.setattr(build, "face_models", lambda: Path("models"))
    monkeypatch.setattr(build, "find_face", lambda *_: face)
    monkeypatch.setattr(build, "name_parts", lambda *_: parts)
    monkeypatch.setattr(build, "looks_drawn", lambda _: False)
    return image, face, parts


@pytest.mark.parametrize("smile", [0.0, 0.02])
def test_both_eyes_are_the_same_shape_and_size(smile: float) -> None:
    sheet = portrait_sheet(*someone(smile))
    white, ball = sheet.marks[1:3], sheet.marks[3:5]
    for pair in (white, ball):
        assert pair[0][0] == pair[1][0]  # one shape
        assert pair[0][2] == pair[1][2]  # one color
        assert np.abs(pair[0][1][2:4] - pair[1][1][2:4]).max() < 0.012
    assert SHAPE_IDS[ball[0][0]] == "full-circle"
    light = sheet.palette[:, :].astype(int).sum(1)
    assert light[white[0][2]] > 600 > 200 > light[ball[0][2]]
    x = [pose[0] for _, pose, _ in ball]
    assert abs((x[0] + x[1]) / 2 - 0.5) < 0.02 and abs(x[1] - x[0]) > 0.15


def test_the_features_are_in_the_finished_emblem(seen: tuple[Arr, Face, Arr]) -> None:
    emblem = draw_emblem(seen[0], Settings(effort="quick"))
    assert emblem.kind == "face"
    assert len(emblem.layers) <= 32
    # All of them, and nothing lies over them: there the emblem looks as the sheet does.
    marks = make_sheet(seen[0], Settings())[0].marks
    assert len(marks) == 11
    drawn = render(emblem.layers, SIZE).astype(int)
    aim = emblem.sheet.palette[emblem.sheet.labels].astype(int)
    labels, near = emblem.sheet.labels, np.ones((5, 5), np.uint8)
    solid = cv2.erode(labels, near) == cv2.dilate(labels, near)  # away from any edge
    for shape, pose, _ in marks:
        spot = (coverage(shape, pose, SIZE) > 0) & solid
        if not spot.any():
            continue  # all edge, as the lids are
        assert (np.abs(drawn[spot] - aim[spot]).max(-1) > 30).mean() < 0.02


@pytest.mark.parametrize(("layers", "colors"), [(17, 0), (8, 0), (4, 0), (32, 5)])
def test_limits_hold_for_faces_too(seen: tuple[Arr, Face, Arr], layers: int, colors: int) -> None:
    asked = Settings(effort="quick", layers=layers, colors=colors)
    sheet = make_sheet(seen[0], asked)[0]
    assert len(sheet.marks) <= layers // 2
    if colors:
        assert len(sheet.palette) <= colors
    emblem = draw_emblem(seen[0], asked)
    assert len(emblem.layers) <= layers
    # The pupils are the last thing to go.
    assert sum(v.shape == "full-circle" and v.sx < 0.06 for v in emblem.layers) >= 2


def test_a_mark_is_covered_by_one_shape_that_can_be_set_by_hand() -> None:
    goal = coverage(SHAPE_IDS.index("half-circle"), np.array([0.3, 0.4, 0.1, 0.05, 0.3, 0]), SIZE)
    shape, poses, agree = fit([goal > 0])
    assert agree > 0.85
    again = coverage(shape, poses[0], SIZE) > 0
    assert (again & (goal > 0)).sum() / (again | (goal > 0)).sum() > 0.8
    assert np.allclose(poses[0][:2] * 100, np.round(poses[0][:2] * 100))


def test_glasses_are_drawn_around_the_eyes() -> None:
    image, face, parts = someone()
    frame = np.zeros((256, 256), np.uint8)
    for k in (0, 1):
        x, y = (face.points[IRISES[k][0]] * 256).astype(int)
        cv2.rectangle(frame, (int(x) - 15, int(y) - 11), (int(x) + 15, int(y) + 11), 1, 3)
    parts = np.where(frame > 0, 0, parts)
    parts[OTHER] = frame
    big = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    image = np.where(big[..., None], np.uint8(20), image)
    assert (
        len(portrait_sheet(image, face, parts).marks) >= len(portrait_sheet(*someone()).marks) + 4
    )


def test_a_carved_face_is_not_a_person() -> None:
    _, face, parts = someone()
    assert is_human(face, parts)
    alone = parts.copy()
    alone[GROUND] += alone[[HAIR, BODY, CLOTHES]].sum(0)
    alone[[HAIR, BODY, CLOTHES]] = 0
    assert not is_human(face, alone)  # a mask on a wall
    stone = parts.copy()
    stone[[SKIN, OTHER]] = stone[[OTHER, SKIN]]
    assert not is_human(face, stone)
    assert not is_human(face._replace(points=0.5 + 0.2 * (face.points - 0.5)), parts)  # far off


def test_what_was_chosen_beats_what_was_found(seen: tuple[Arr, Face, Arr]) -> None:
    image = seen[0]
    assert make_sheet(image, Settings())[1] == "face"
    assert make_sheet(image, Settings(kind="photo"))[1] != "face"
    assert make_sheet(image, Settings(kind="scene"))[1] == "scene"
    assert make_sheet(image, Settings(box=(0.2, 0.1, 0.8, 0.9)))[1] != "face"


def test_a_face_that_is_not_there_is_an_error_only_if_asked_for(
    seen: tuple[Arr, Face, Arr], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build, "find_face", lambda *_: None)
    assert make_sheet(seen[0], Settings())[1] != "face"
    with pytest.raises(ValueError, match="no face"):
        make_sheet(seen[0], Settings(kind="face"))
    monkeypatch.setattr(build, "face_models", lambda: None)
    assert make_sheet(seen[0], Settings())[1] != "face"
    with pytest.raises(ValueError, match="fetch"):
        make_sheet(seen[0], Settings(kind="face"))
    monkeypatch.setattr(build, "can_run", lambda: False)
    with pytest.raises(ValueError, match="cannot run"):
        make_sheet(seen[0], Settings(kind="face"))


@pytest.mark.parametrize("style", ["clean", "cartoon", "art"])
def test_a_face_without_skin_is_refused_in_words(
    seen: tuple[Arr, Face, Arr], monkeypatch: pytest.MonkeyPatch, style: str
) -> None:
    dark = np.zeros_like(seen[2])
    dark[HAIR] = 1
    monkeypatch.setattr(build, "name_parts", lambda *_: dark)
    with pytest.raises(ValueError, match="too little"):
        draw_emblem(seen[0], Settings(kind="face", style=style, effort="quick", mustache=False))


def test_a_face_far_away_or_half_out_of_the_picture_is_drawn() -> None:
    image, face, parts = someone(0.02)
    for scale, down in ((0.25, 0.0), (1.0, 0.45)):
        size = round(256 * scale)
        points = (face.points - 0.5) * scale + [0.5, 0.5 + down]
        small = np.zeros((6, 256, 256), np.float32)
        small[GROUND] = 1
        top = round(128 - size / 2 + 256 * down)
        left, rows = 128 - size // 2, min(size, 256 - top)
        for k in range(6):
            part = cv2.resize(parts[k], (size, size), interpolation=cv2.INTER_AREA)
            small[k, top : top + rows, left : left + size] = part[:rows]
        assert len(portrait_sheet(image, Face(points, 18.0, 0.0), small, 32).palette) > 1


def test_the_face_models_are_checked_before_they_are_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(faces, "find_spec", lambda _: True)
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as z:
        for name in (faces.DETECTOR, faces.MESH):
            z.writestr(name, name)
    monkeypatch.setattr(
        faces, "download", lambda url: bundle.getvalue() if url.endswith("task") else b"parts"
    )
    with pytest.raises(ValueError, match="not the file"):
        faces.fetch_face_models()
    good = getattr(faces, "download")  # noqa: B009
    monkeypatch.setattr(faces, "download", lambda url: b"<html>not here</html>")
    with pytest.raises(ValueError, match="not the file"):
        faces.fetch_face_models()
    monkeypatch.setattr(faces, "download", good)
    assert faces.face_models() is None
    right = {n: hashlib.sha256(n.encode()).hexdigest() for n in (faces.DETECTOR, faces.MESH)}
    right[faces.PARTS] = hashlib.sha256(b"parts").hexdigest()
    monkeypatch.setattr(faces, "_SHA256", right)
    faces.fetch_face_models()
    assert faces.face_models() == subject.cache_dir()
    monkeypatch.setattr(faces, "download", lambda _: pytest.fail("once is enough"))
    faces.fetch_face_models()


def test_a_face_is_found_from_what_the_networks_say(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = someone()[1].points

    def run(model: Path, image: Arr) -> list[Arr]:
        if model.name == faces.PARTS:
            out = np.zeros((1, 256, 256, 6), np.float32)
            out[..., SKIN] = 9
            return [out[0]]
        if model.name == faces.DETECTOR:
            boxes, scores = np.zeros((896, 16), np.float32), np.full((896, 1), -9, np.float32)
            spots = np.array([[0.41, 0.42], [0.59, 0.42], [0.5, 0.52], [0.5, 0.6], [0.3, 0.45]])
            spots = np.vstack([spots, [0.7, 0.45]])
            boxes[100, 4:] = ((spots - faces._anchors()[100]) * 128).ravel()
            scores[100] = 4
            return [boxes, scores]
        # The crop is centered on the face; a face in the middle of it is the answer.
        mesh = np.zeros((478, 3), np.float32)
        mesh[:, :2] = 128 + (truth - [0.5, 0.45]) * 256 / 0.8
        return [mesh, np.array([[15.0]], np.float32)]

    monkeypatch.setattr(faces, "_run", run)
    image = np.zeros((512, 512, 3), np.uint8)
    face = faces.find_face(image, Path("models"))
    assert face is not None and face.sure == 15 and abs(face.turn) < 0.05
    assert np.abs(face.points[OVAL].mean(0) - [0.5, 0.45]).max() < 0.1
    parts = faces.name_parts(image, Path("models") / faces.PARTS)
    assert parts.shape == (6, 512, 512) and parts[SKIN].min() > 0.9
