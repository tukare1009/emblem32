"""The flat composer: from a picture to a few opaque shapes."""

import math
import ssl
import subprocess
import urllib.error
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from emblem32 import cli
from emblem32.flat import Settings, Spot, budget, build, draw_emblem, mirror, search, subject
from emblem32.flat.budget import thin_out
from emblem32.flat.color import oklab
from emblem32.flat.compose import PAIR, POOL, Chains, Look, Problem, Stack, improve, settle
from emblem32.flat.dots import with_dots
from emblem32.flat.draw import render, svg
from emblem32.flat.guide import cells, page, steps, text
from emblem32.flat.outline import coverage, walk
from emblem32.flat.rows import with_rows
from emblem32.flat.sheet import SIZE, Arr, Sheet, drawn_sheet, fill, find_eyes, regions_of
from emblem32.flat.smooth import DISC, nicks, smooth, spared
from emblem32.layers import MAX_LAYERS, Layer
from emblem32.shapes import SHAPE_IDS

QUICK = Settings(effort="quick")


@pytest.fixture(autouse=True)
def no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never use a model that happens to be on this computer."""
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path / "cache"))


def face(size: int = 512, wink: bool = False) -> Image.Image:
    """A flat owl-like face, the same on both sides unless it winks."""
    image = Image.new("RGB", (size * 2, size * 2), "#20405c")
    draw = ImageDraw.Draw(image)
    s = size * 2 / 100
    draw.ellipse((20 * s, 15 * s, 80 * s, 88 * s), fill="#c8742e")
    for x in (37, 63):
        shut = wink and x == 63
        tall = 1.5 if shut else 9
        draw.ellipse(((x - 9) * s, (42 - tall) * s, (x + 9) * s, (42 + tall) * s), fill="#f4e8cf")
        if not shut:
            draw.ellipse(((x - 4) * s, 38 * s, (x + 4) * s, 46 * s), fill="#1a1420")
    draw.polygon([(44 * s, 55 * s), (56 * s, 55 * s), (50 * s, 68 * s)], fill="#f0c040")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def photographed(image: Image.Image, seed: int = 1) -> Image.Image:
    """The same thing as a camera might see it: shaded, grainy and slightly soft."""
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(1.5)), np.float32)
    y, x = np.mgrid[: pixels.shape[0], : pixels.shape[1]] / pixels.shape[0]
    light = 1.15 - 0.5 * np.hypot(x - 0.4, y - 0.35)
    grain = np.random.default_rng(seed).normal(0, 7, pixels.shape)
    return Image.fromarray(np.clip(pixels * light[..., None] + grain, 0, 255).astype(np.uint8))


def unlike(a: Arr, b: Arr) -> float:
    """The share of pixels where two pictures clearly differ."""
    return float((np.abs(a.astype(int) - b.astype(int)).max(-1) > 40).mean())


# Drawings


def test_a_drawing_becomes_a_clean_emblem() -> None:
    emblem = draw_emblem(face(), QUICK)
    assert emblem.kind == "drawing"
    assert 5 <= len(emblem.layers) <= MAX_LAYERS
    assert len(emblem.colors) <= 6
    assert all(v.opacity == 1 and not v.outline for v in emblem.layers)
    assert emblem.layers[0].shape == "square-full"
    assert unlike(render(emblem.layers), np.asarray(face())) < 0.03


def assert_even(layers: list[Layer]) -> None:
    """Every layer has a partner across the middle, or sits there, give or take a tenth of a cell.

    By the layers, not the pixels, because the game's own circle is not quite even.
    """
    places = [(v.shape, v.color, round(v.cx, 4), round(v.cy, 4), v.sx, v.sy) for v in layers]
    for shape, color, x, *rest in places:
        assert abs(x - 0.5) < 0.0101 or (shape, color, round(1 - x, 4), *rest) in places


def test_the_two_halves_of_a_face_match() -> None:
    layers = draw_emblem(face(), QUICK).layers
    assert_even(layers)
    assert sum(abs(v.cx - 0.5) > 0.05 for v in layers) >= 4
    wink = draw_emblem(face(wink=True), QUICK).layers
    with pytest.raises(AssertionError):
        assert_even(wink)


def test_a_wink_is_kept() -> None:
    picture = render(draw_emblem(face(wink=True), QUICK).layers, 256)
    left, right = picture[107, 95], picture[107, 161]
    assert left.sum() < 200 < right.sum()


def test_halves_can_be_left_as_they_are() -> None:
    assert draw_emblem(face(), replace(QUICK, mirror=False)).sheet.axis is None


def test_the_same_seed_gives_the_same_layers() -> None:
    small = replace(QUICK, layers=12)
    first, second = (draw_emblem(face(), small).layers for _ in range(2))
    assert first == second
    assert len(first) <= 12


def test_progress_is_told_from_start_to_end() -> None:
    told: list[tuple[float, int]] = []
    draw_emblem(face(), QUICK, lambda done, layers: told.append((done, len(layers))))
    shares = [done for done, _ in told]
    assert shares == sorted(shares) and shares[-1] == 1.0
    assert all(count >= 1 for _, count in told)


@pytest.mark.parametrize("shift", [-0.12, 0.12])
def test_a_mark_moves_with_a_face_that_is_brought_to_the_middle(shift: float) -> None:
    size = 512
    moved = face().transform(
        (size, size), Image.Transform.AFFINE, (1, 0, -shift * size, 0, 1, 0), fillcolor="#20405c"
    )
    asked = Settings(
        kind="photo",
        mirror=True,
        spots=(Spot(0.37 + shift, 0.42, 0.04),),
        box=(max(0.0, 0.18 + shift), 0.13, min(1.0, 0.82 + shift), 0.9),
    )
    sheet, _ = build.make_sheet(np.asarray(photographed(moved)), asked)
    assert sheet.focus is not None and sheet.axis == 0.5
    pupil = np.zeros(sheet.labels.shape, bool)
    pupil[int(0.42 * SIZE), int(0.37 * SIZE)] = pupil[int(0.42 * SIZE), int(0.63 * SIZE)] = True
    assert (sheet.focus[pupil] > 2.5).all()


@pytest.mark.parametrize("kind", ["drawing", "photo"])
def test_a_small_marked_dot_survives_from_picture_to_emblem(kind: str) -> None:
    image = Image.new("RGB", (512, 512), "#20405c")
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 60, 412, 460), fill="#c8742e")
    draw.ellipse((174, 214, 186, 226), fill="#f4e8cf")  # one side only
    picture = np.asarray(photographed(image) if kind == "photo" else image)
    asked = replace(QUICK, kind=kind, mirror=None if kind == "drawing" else False)
    asked = replace(asked, spots=(Spot(0.352, 0.43, 0.04),))
    here = (slice(215, 226), slice(175, 186))
    emblem = draw_emblem(picture, asked)
    for drawn in (emblem.sheet.picture(512), render(emblem.layers)):
        light = drawn.astype(int).sum(-1)
        assert light[here].max() > light[190:250, 200:240].max() + 100


@pytest.mark.parametrize("kind", ["drawing", "photo"])
@pytest.mark.parametrize("colors", [2, 3, 5])
def test_the_color_limit_holds(kind: str, colors: int) -> None:
    image = face()
    ImageDraw.Draw(image).arc((190, 330, 322, 400), 20, 160, fill="#1a1420", width=5)
    picture = np.asarray(photographed(image) if kind == "photo" else image)
    box = (0.18, 0.13, 0.82, 0.9) if kind == "photo" else None
    sheet, _ = build.make_sheet(picture, Settings(kind=kind, colors=colors, box=box))
    assert 2 <= len(sheet.palette) <= colors


def test_a_fine_pattern_does_not_take_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weighing thousands of pieces against each other did."""
    weighed, real = [], budget.layers_needed

    def counted(mask: Arr) -> float:
        weighed.append(1)
        return real(mask)

    monkeypatch.setattr(budget, "layers_needed", counted)
    y, x = np.mgrid[:512, :512] // 8
    checks = np.where(((x + y) % 2 == 0)[..., None], (240, 220, 180), (40, 60, 90))
    build.make_sheet(checks.astype(np.uint8), Settings(kind="drawing"))
    assert len(weighed) < 2000


def test_a_marked_place_weighs_more() -> None:
    sheet, _ = build.make_sheet(np.asarray(face()), replace(QUICK, spots=(Spot(0.37, 0.42),)))
    assert sheet.focus is not None
    size = len(sheet.focus)
    assert sheet.focus[int(0.42 * size), int(0.37 * size)] > 2 * sheet.focus[0, 0]


@pytest.mark.parametrize(
    "wrong",
    [
        {"layers": 2},
        {"layers": 40},
        {"detail": 2},
        {"kind": "x"},
        {"effort": "x"},
        {"seed": -1},
        {"box": (0.4, 0.4, 0.45, 0.45)},
        {"box": (0, 0, 1, 1)},
        {"box": (0.6, 0.1, 0.4, 0.9)},
    ],
)
def test_settings_that_make_no_sense_are_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must"):
        Settings(**wrong)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["drawing", "scene"])
def test_a_subject_box_needs_a_photograph(kind: str) -> None:
    with pytest.raises(ValueError, match="means nothing"):
        Settings(kind=kind, box=(0.1, 0.1, 0.9, 0.9))


def test_ink_lines_and_shading_are_kept_apart() -> None:
    """A soft gradient is one part, or a few bands; a thin dark line stays a line."""
    y, x = np.mgrid[:512, :512] / 512
    disc = np.hypot(x - 0.5, y - 0.5) < 0.38
    pixels = np.full((512, 512, 3), (240.0, 235, 220))
    pixels[disc] = np.stack([250 - 170 * y, 130 - 80 * y, 60 + 0 * y], -1)[disc]
    image = Image.fromarray(pixels.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 60, 452, 452), outline="#101018", width=6)
    draw.line((150, 330, 256, 380, 362, 330), fill="#101018", width=7, joint="curve")
    emblem = draw_emblem(image, replace(QUICK, kind="scene"))
    assert emblem.kind == "scene"
    assert 3 <= len(emblem.colors) <= 8
    assert unlike(emblem.sheet.picture(512), np.asarray(image)) < 0.2


# The search: compiled scores against the plain definition


@pytest.fixture(scope="module")
def problem() -> Problem:
    sheet = drawn_sheet(np.asarray(face()))
    return Problem(replace(sheet, axis=None), Look(edge=0, turn=0), 96)


def some_stack(problem: Problem, seed: int) -> Stack:
    rng = np.random.default_rng(seed)
    ground = Chains.start(problem, 1).stack(0)
    for _ in range(6):
        ground.shape.append(int(rng.choice(problem.task.pool)))
        size = rng.uniform(0.05, 0.4, 2)
        ground.pose.append(np.array([*rng.uniform(0.2, 0.8, 2), *size, rng.uniform(0, 6), 0.0]))
        ground.color.append(int(rng.integers(len(problem.sheet.palette))))
        ground.mode.append(0)
    return ground


@pytest.mark.parametrize("seed", range(6))
def test_the_outline_walk_finds_what_counting_pixels_finds(problem: Problem, seed: int) -> None:
    task, res = problem.task, problem.res
    stack = some_stack(problem, seed)
    n, k = len(stack.shape), len(problem.sheet.palette)
    colors = np.array(stack.color)
    cov = np.stack([coverage(s, p, res) for s, p in zip(stack.shape, stack.pose, strict=True)])
    at = 4  # the new layer goes in here, beneath the later ones
    below, vis = np.zeros((res, res), np.int64), np.zeros((res, res))
    prefix, edge, seen = (
        np.zeros((k, res, res + 1)),
        np.zeros((k, res, res)),
        np.zeros((k, res, res)),
    )
    search.maps(n, at, colors, cov, below, vis, prefix, edge, seen, task)

    new = some_stack(problem, seed + 50)
    for shape, pose, color in zip(new.shape[1:], new.pose[1:], new.color[1:], strict=True):
        shown = np.full((res, res), colors[0])
        for i in range(1, at):
            shown[cov[i] > 0] = colors[i]
        where = coverage(shape, pose, res) > 0
        for i in range(at, n):
            where &= cov[i] == 0
        wrong = np.take_along_axis(task.wrong, shown[None], 0)[0]
        expected = (wrong - task.wrong[color])[where].sum()
        got = walk(prefix[color], edge[color], seen[color], shape, pose, task)
        assert got == pytest.approx(expected, abs=1e-6)


def test_every_shape_covers_what_it_is_drawn_as() -> None:
    for number in POOL:
        shape = SHAPE_IDS[number]
        pose = np.array([0.52, 0.47, 0.35, 0.28, 0.6, 1.0])
        layer = Layer(shape, 0.52, 0.47, 0.35, 0.28, 0.6, True, False, 1.0, (255.0, 255.0, 255.0))
        drawn = render([layer], 192)[..., 0] > 127
        covered = coverage(number, pose, 192) > 0
        assert (drawn & covered).sum() > 0.93 * (drawn | covered).sum(), shape


def test_more_searching_never_loses_the_best_so_far() -> None:
    problem = Problem(drawn_sheet(np.asarray(face())), Look(), 64)
    chains, costs = Chains.start(problem, 4), []
    improve(
        problem,
        chains,
        seed=3,
        rounds=4,
        moves=40,
        on_round=lambda _, c: costs.append(c.cost.min()),
    )
    assert costs == sorted(costs, reverse=True) and costs[-1] < costs[0]
    stack = chains.best()
    tidy = settle(problem, stack)
    assert len(tidy.shape) == len(stack.shape)
    for pose in tidy.pose[1:]:
        # Half sizes to a twentieth of a cell, so that sizes are tenths of one.
        assert pose[2] * 200 == pytest.approx(round(pose[2] * 200), abs=1e-6)
        assert math.degrees(pose[4]) == pytest.approx(round(math.degrees(pose[4])), abs=1e-6)


def sharpness(picture: Arr, spare: Arr | None = None) -> float:
    spare = np.zeros(picture.shape) if spare is None else spare
    return float(nicks(picture.astype(np.int64), spare, DISC, np.zeros(picture.shape)))


def test_a_stop_during_the_last_touch_is_heard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    asked = False

    def last(problem: Problem, stack: Stack, *args: object, **more: object) -> Stack:
        nonlocal asked
        assert seen[-1] < 1  # still at work, and says so
        asked = True
        return stack

    def on_step(done: float, layers: list[Layer]) -> None:
        seen.append(done)
        if asked:
            raise InterruptedError

    monkeypatch.setattr(build, "smooth", last)
    with pytest.raises(InterruptedError):
        draw_emblem(face(64), Settings(effort="warm"), on_step)
    assert seen == sorted(seen) and seen[-1] == 1


def test_a_nick_counts_unless_the_drawing_has_it() -> None:
    plain = np.zeros((64, 64), np.int64)
    plain[:, 32:] = 1
    assert sharpness(plain) == 0
    nicked = plain.copy()
    nicked[30:33, 32:35] = 0
    assert sharpness(nicked) > 0.5
    assert sharpness(nicked, spared(nicked)) == 0


def test_the_last_touch_joins_two_shapes_that_missed() -> None:
    image = Image.new("RGB", (512, 512), "#20405c")
    ImageDraw.Draw(image).rectangle((128, 180, 384, 332), fill="#f4e8cf")
    problem = Problem(drawn_sheet(np.asarray(image), 2), Look(), 128)
    square = SHAPE_IDS.index("square-full")
    start = Chains.start(problem, 1).best()
    ink = 1 - start.color[0]
    left, right = ([x, y, 0.13, 0.15, 0.0, 0.0] for x, y in ((0.38, 0.49), (0.62, 0.52)))
    stack = Stack(
        [*start.shape, square, square],
        [*start.pose, np.array(left), np.array(right)],
        [*start.color, ink, ink],
        [0, 0, 0],
    )

    def seen(s: Stack) -> float:
        out = np.zeros((128, 128), np.int64)
        for shape, pose in zip(s.shape[1:], s.pose[1:], strict=True):
            out[coverage(shape, pose, 128) > 0] = 1
        return sharpness(out, spared(problem.labels))

    better = smooth(problem, stack, moves=600)
    assert seen(better) < 0.5 * seen(stack)
    assert better.shape == stack.shape and better.color == stack.color
    again = smooth(problem, stack, moves=600)
    assert all((a == b).all() for a, b in zip(better.pose, again.pose, strict=True))
    for pose in better.pose[1:]:
        assert pose[2] * 200 == pytest.approx(round(pose[2] * 200), abs=1e-6)
        assert math.degrees(pose[4]) == pytest.approx(round(math.degrees(pose[4])), abs=1e-6)


def test_a_mirrored_pair_is_two_layers() -> None:
    pose = np.array([0.3, 0.5, 0.1, 0.2, 0.4, 0.0])
    pair = Stack([3], [pose], [1], [PAIR]).expand(0.5)
    assert len(pair.shape) == 2
    a, b = (coverage(3, p, 200) for p in pair.pose)
    assert (a != b[:, ::-1]).mean() < 0.01


def test_a_pose_is_given_the_easiest_way() -> None:
    circle, square = SHAPE_IDS.index("full-circle"), SHAPE_IDS.index("square-full")
    turned = build.simplest(circle, np.array([0.5, 0.5, 0.2, 0.2, 1.0, 1.0]))
    assert turned[4] == 0 and turned[5] == 0
    upright = build.simplest(square, np.array([0.5, 0.5, 0.1, 0.3, math.radians(90), 0.0]))
    assert upright[2:5] == pytest.approx([0.3, 0.1, 0])


def test_layers_nobody_can_see_are_dropped() -> None:
    def disc(size: float, color: tuple[float, float, float]) -> Layer:
        return Layer("full-circle", 0.5, 0.5, size, size, 0, False, False, 1.0, color)

    layers = [disc(0.9, (0, 0, 0)), disc(0.2, (200, 0, 0)), disc(0.3, (0, 200, 0))]
    assert build.without_idle(layers) == [layers[0], layers[2]]


# Photographs


def test_a_photograph_is_cut_out_and_flattened() -> None:
    picture = photographed(face(wink=True))
    emblem = draw_emblem(picture, replace(QUICK, mirror=False))
    assert emblem.kind == "photo"
    assert len(emblem.colors) <= 6
    drawn = render(emblem.layers, 512)
    subject_there = np.asarray(face())[..., 0] > 150
    # The subject keeps its outline against the ground.
    ground = np.abs(drawn.astype(int) - drawn[4, 4]).max(-1) < 10
    assert (~ground & subject_there).sum() > 0.85 * subject_there.sum()
    assert ground[:60].mean() > 0.95


def test_a_photographed_face_comes_out_even() -> None:
    emblem = draw_emblem(photographed(face()), replace(QUICK, mirror=True))
    assert emblem.sheet.axis is not None
    assert_even(emblem.layers)
    picture = render(emblem.layers, 256)
    assert unlike(picture, picture[:, ::-1]) < 0.02


def test_a_turned_face_is_brought_to_the_front() -> None:
    light = np.asarray(photographed(face()).convert("L"), np.float32) / 255
    inside = np.asarray(face())[..., 0] > 100
    turn = cv2.getRotationMatrix2D((256, 256), 8, 1)
    tilted = cv2.warpAffine(light, turn, (512, 512))
    mask = cv2.warpAffine(inside.astype(np.uint8), turn, (512, 512)) > 0
    moves = mirror.face_front(tilted, mask)
    assert moves is not None
    front = cv2.remap(tilted, moves, None, cv2.INTER_LINEAR)  # type: ignore[call-overload]
    before, after = (np.abs(v - v[:, ::-1])[100:400, 120:392].mean() for v in (tilted, front))
    assert after < before / 2


def test_something_lopsided_is_not_made_even() -> None:
    image = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(image).polygon([(90, 400), (420, 400), (420, 90), (330, 330)], fill=200)
    light = np.asarray(image, np.float32) / 255
    assert mirror.face_front(light, light > 0.5) is None


def test_what_was_marked_by_hand_is_never_given_up() -> None:
    labels = np.zeros((SIZE, SIZE), np.uint8)
    labels[60:320, 60:320] = 1
    labels[180:190, 120:130] = labels[180:190, 250:260] = 2  # two pale specks
    colors = np.array([[0.2, 0, 0], [0.7, 0, 0], [0.74, 0, 0]])
    marked = np.zeros(labels.shape, bool)
    marked[170:200, 110:140] = True
    out, _ = thin_out(
        labels, colors, 1, focus=np.ones(labels.shape), ground=labels == 0, keep=marked
    )
    assert out[185, 125] == 2
    assert out[185, 255] == 1


def test_eyes_are_found_as_a_pair() -> None:
    light = np.asarray(face().convert("L"), np.float32) / 255
    focus = find_eyes(light, np.asarray(face())[..., 0] > 100)
    y, x = np.unravel_index(int(focus[:, :256].argmax()), (512, 256))
    assert abs(x - 0.37 * 512) < 40 and abs(y - 0.42 * 512) < 45
    assert focus == pytest.approx(focus[:, ::-1])


def test_a_small_box_is_still_a_photograph() -> None:
    settings = Settings(box=(0.6, 0.6, 0.68, 0.68))
    _, kind = build.make_sheet(np.asarray(photographed(face())), settings)
    assert kind == "photo"


def test_a_box_says_where_the_subject_is() -> None:
    image = Image.new("RGB", (512, 512), "#305030")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 180, 200, 340), fill="#d8c090")
    draw.ellipse((300, 160, 480, 340), fill="#d8c090")
    pixels = np.asarray(photographed(image))
    mask = subject.find_subject(pixels, (0.02, 0.3, 0.45, 0.72))
    assert mask is not None
    assert mask[260, 120] and not mask[250, 390]


class FakeNetwork:
    """Stands in for the subject finder: sure of a disc in the middle."""

    def setInput(self, blob: Arr) -> None:  # noqa: N802
        self.size = blob.shape[-1]

    def getUnconnectedOutLayersNames(self) -> list[str]:  # noqa: N802
        return ["out"]

    def forward(self, name: str) -> Arr:
        y, x = np.mgrid[: self.size, : self.size] / self.size
        sure: Arr = np.clip(2 - 6 * np.hypot(x - 0.5, y - 0.5), 0, 1)
        return sure[None, None]


def test_the_subject_finder_is_used_when_it_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject, "_network", lambda path: FakeNetwork())
    path = subject.cache_dir() / "u2netp.onnx"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    monkeypatch.setattr(subject, "model_path", lambda: path)
    mask = subject.find_subject(np.asarray(photographed(face())))
    assert mask is not None
    assert mask[256, 256] and not mask[20, 20]


def fruit(*extra: Callable[[ImageDraw.ImageDraw], None]) -> tuple[Arr, Arr]:
    """A picture of a fruit with things around it, and the fruit cut out a little small."""
    image = Image.new("RGB", (320, 320), "#5a6a7c")
    draw = ImageDraw.Draw(image)
    draw.ellipse((90, 120, 230, 280), fill="#c8c040")
    for add in extra:
        add(draw)
    cut = np.zeros((320, 320), np.uint8)
    cv2.ellipse(cut, (160, 200), (66, 76), 0, 0, 360, 1, -1)
    return np.asarray(image), cut


def leaf(draw: ImageDraw.ImageDraw) -> None:
    draw.line((160, 122, 168, 96), fill="#402818", width=6)
    draw.polygon([(166, 98), (196, 76), (236, 84), (204, 106)], fill="#4a8030")


def test_a_stem_and_a_leaf_belong_to_the_fruit(monkeypatch: pytest.MonkeyPatch) -> None:
    picture, cut = fruit(leaf)
    found = subject._attached(picture, cut, np.zeros((320, 320)))
    assert found[90, 200] and found[108, 164] and found[121, 160]  # leaf, stem, where it meets
    assert not found[200, 92]  # the rest of the fruit's own edge

    class SeesTheFruit(FakeNetwork):
        def forward(self, name: str) -> Arr:
            sure: Arr = cut[None, None].astype(np.float32)
            return sure

    monkeypatch.setattr(subject, "_network", lambda path: SeesTheFruit())
    monkeypatch.setattr(subject, "model_path", lambda: Path("weights"))
    whole = subject.find_subject(picture)
    assert whole is not None and whole[90, 200] and whole[200, 160] and not whole[35, 40]


@pytest.mark.parametrize(
    "box",
    [
        pytest.param((246, 180, 286, 215), id="near but not touching"),
        pytest.param((100, 274, 220, 292), id="joined along a wide side"),
        pytest.param((222, 196, 319, 206), id="runs off the picture"),
        pytest.param((222, 198, 236, 203), id="a mere burr"),
    ],
)
def test_what_does_not_hang_on_by_a_neck_is_left_out(box: tuple[int, int, int, int]) -> None:
    picture, cut = fruit(lambda draw: draw.rectangle(box, fill="#c03030"))
    assert not subject._attached(picture, cut, np.zeros((320, 320))).any()


def test_a_part_the_network_is_sure_of_may_have_the_color_of_the_ground() -> None:
    picture, cut = fruit()
    sure = np.zeros((320, 320), np.float32)
    sure[196:206, 222:262] = 1
    assert subject._attached(picture, cut, sure)[200, 250]


def test_a_download_is_checked_before_it_is_kept(tmp_path: Path) -> None:
    import hashlib

    source = tmp_path / "model.onnx"
    source.write_bytes(b"weights")
    with pytest.raises(ValueError, match="not the file"):
        subject.fetch_model(source.as_uri())
    assert subject.model_path() is None
    right = hashlib.sha256(b"weights").hexdigest()
    kept = subject.fetch_model(source.as_uri(), right)
    assert subject.model_path(right) == kept
    assert kept.read_bytes() == b"weights"
    source.unlink()
    assert subject.fetch_model(source.as_uri(), right) == kept  # once is enough
    kept.write_bytes(b"damaged!")
    assert subject.model_path(right) is None


def test_a_certificate_python_does_not_know_is_checked_by_curl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(url: str, timeout: float) -> None:
        raise urllib.error.URLError(reason)

    asked: list[list[str]] = []

    def curl(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, b"weights")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr("shutil.which", lambda _: "curl")
    monkeypatch.setattr("subprocess.run", curl)
    reason: Exception = ssl.SSLCertVerificationError("unknown issuer")
    assert subject.download("https://example.com/model") == b"weights"
    assert not {"-k", "--insecure"} & set(asked[0])
    reason = TimeoutError("too slow")
    with pytest.raises(urllib.error.URLError):
        subject.download("https://example.com/model")
    assert len(asked) == 1


# Small tools


def test_fill_takes_the_nearest_value() -> None:
    values = np.array([[1, 0, 0, 0, 2]])
    assert fill(np.repeat(values, 3, 0), np.repeat(values, 3, 0) > 0)[1].tolist()[::4] == [1, 2]


def test_regions_are_numbered_apart() -> None:
    labels = np.array([[0, 1, 0], [0, 1, 0]])
    assert len(np.unique(regions_of(labels))) == 3


# The guide


@pytest.fixture
def layers() -> list[Layer]:
    red, blue = (200.0, 30.0, 40.0), (20.0, 60.0, 200.0)

    def one(shape: str, x: float, y: float, w: float, h: float, turn: float, c: object) -> Layer:
        return Layer(shape, x, y, w, h, math.radians(turn), False, False, 1.0, c)  # type: ignore[arg-type]

    return [
        one("square-full", 0.5, 0.5, 0.52, 0.52, 0, blue),
        one("full-circle", 0.3, 0.25, 0.1, 0.1, 0, red),
        one("full-circle", 0.7, 0.25, 0.1, 0.1, 0, red),
        one("full-circle", 0.5, 0.75, 0.2, 0.05, 350, blue),
    ]


def test_steps_say_what_to_set(layers: list[Layer]) -> None:
    ground, left, right, last = steps(layers)
    assert ground.width > 10
    assert (left.x, left.y, right.x) == (-2.0, 2.5, 2.0)
    assert (left.color, right.color, last.color) == ("B", "B", "A")
    assert left.copy == 0
    assert (right.copy, right.copy_color) == (2, True)
    assert (last.copy, last.copy_color) == (3, False)
    assert last.turn == -10
    assert last.free and not left.free
    assert left.right - left.left == pytest.approx(left.width, abs=0.05)


def test_only_a_plain_square_is_said_to_fill_the_canvas() -> None:
    plain = Layer("square-full", 0.5, 0.5, 0.51, 0.51, 0.0, False, False, 1.0, (1, 2, 3))
    huge = replace(plain, shape="half-heart", cx=0.65, sx=0.54, sy=1.15, theta=1.3)
    turned = replace(plain, sx=0.9, sy=0.9, theta=0.5)
    off = replace(plain, cx=0.9, sx=0.7)
    assert [s.whole for s in steps([plain, huge, turned, off])] == [True, False, False, False]
    written = text([plain, huge])
    assert written.count("fill the whole square") == 1
    assert "10.8 wide, 23.0 high" in written and "74\N{DEGREE SIGN} clockwise" in written


def test_two_matching_sides_read_the_same() -> None:
    assert cells(-1.25) == cells(1.25) == "1.3"
    assert cells(-0.04) == "0.0"


def test_the_written_guide_is_complete(layers: list[Layer]) -> None:
    written = text(layers)
    assert written.count("\nLAYER ") == 4
    assert "fill the whole square" in written
    assert "copy layer 3 and recolor it" in written
    assert "10° counterclockwise" in written


def test_the_guide_page_stands_alone_and_escapes_the_name(layers: list[Layer]) -> None:
    written = page(layers, "<b>me</b>")
    assert "<b>me" not in written and "&lt;b&gt;me" in written
    assert written.count("<section>") == 4
    assert "src=" not in written and "http" not in written


def test_the_drawing_file_holds_every_layer(layers: list[Layer]) -> None:
    assert svg(layers).count("<path") == 4


# The command line


def test_the_command_line_writes_everything(tmp_path: Path) -> None:
    face().save(tmp_path / "owl.png")
    assert cli.main([str(tmp_path / "owl.png"), "--effort", "quick", "--layers", "16"]) == 0
    out = tmp_path / "owl_emblem"
    assert {p.name for p in out.iterdir()} == {
        "emblem.png",
        "emblem.svg",
        "guide.html",
        "guide.txt",
        "layers.json",
        "sheet.png",
    }


def test_the_command_line_explains_mistakes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([str(tmp_path / "none.png")]) == 1
    face().save(tmp_path / "owl.png")
    for wrong in (["--layers", "2"], ["--subject", "1,2"], ["--subject", "60,10,20,90"]):
        with pytest.raises(SystemExit):
            cli.main([str(tmp_path / "owl.png"), *wrong])
    assert "not a box" in capsys.readouterr().err


# Small round details


def night(*stars: tuple[float, float, float], color: str = "#ffffff") -> Image.Image:
    """A moon over a dark sky with stars: x, y and radius in canvas widths."""
    big = SIZE * 8
    image = Image.new("RGB", (big, big), "#16213e")
    draw = ImageDraw.Draw(image)
    discs = [(0.5, 0.6, 0.25, "#c8c2b4"), *((x, y, r, color) for x, y, r in stars)]
    for x, y, r, fill_ in discs:
        draw.ellipse([v * big for v in (x - r, y - r, x + r, y + r)], fill=fill_)
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def night_plan(image: Image.Image) -> Sheet:
    """The same picture as a plan too coarse for its stars."""
    y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / SIZE
    moon = (np.hypot(x - 0.5, y - 0.6) < 0.25).astype(np.uint8)
    return Sheet(moon, np.array([[22.0, 33, 62], [200, 194, 180]]), np.asarray(image))


def test_stars_come_back_as_one_circle_each() -> None:
    plan = night_plan(night((0.2, 0.2, 0.012), (0.81, 0.11, 0.02)))
    sheet = with_dots(plan, 32)
    assert sorted((p[0], p[1]) for _, p, _ in sheet.marks) == [(0.2, 0.2), (0.81, 0.11)]
    assert all(SHAPE_IDS[shape] == "full-circle" and p[2] == p[3] for shape, p, _ in sheet.marks)
    assert np.allclose(sheet.palette[sheet.marks[0][2]], 255, atol=8)
    assert sheet.picture(SIZE)[round(0.11 * SIZE), round(0.81 * SIZE)].min() > 240
    assert (sheet.without_marks().labels == plan.labels).all()


def test_nothing_is_added_where_nothing_is_missing() -> None:
    plan = night_plan(night())
    assert with_dots(plan, 32) is plan


def test_a_faint_spot_and_a_long_one_are_not_details() -> None:
    assert not with_dots(night_plan(night((0.2, 0.2, 0.015), color="#1a2644")), 32).marks
    image = night()
    ImageDraw.Draw(image).rectangle((40, 40, 70, 46), fill="white")
    assert not with_dots(night_plan(image), 32).marks


def test_the_most_visible_details_come_first_and_take_a_quarter_of_the_layers() -> None:
    sizes = [0.012 + 0.0025 * i for i in range(10)]
    plan = night_plan(night(*((0.07 + 0.09 * i, 0.05 + 0.025 * i, r) for i, r in enumerate(sizes))))
    for layers, most in ((32, 8), (12, 3)):
        marks = with_dots(plan, layers).marks
        assert len(marks) == most
        assert min(p[0] for _, p, _ in marks) > 0.07 + 0.09 * (10 - most) - 0.02


def test_a_pair_comes_whole_or_not_at_all() -> None:
    plan = night_plan(night((0.3, 0.2, 0.015), (0.7, 0.2, 0.015)))
    assert len(with_dots(plan, 8).marks) == 2
    assert not with_dots(plan, 4).marks


def test_two_that_mirror_each_other_do_so_exactly() -> None:
    for x in (0.302, 0.304, 0.306, 0.308):
        plan = night_plan(night((x, 0.2, 0.015), (1 - x, 0.2, 0.015)))
        a, b = (p for _, p, _ in with_dots(replace(plan, axis=0.5), 32).marks)
        assert a[0] + b[0] == pytest.approx(1)
        assert (a[1:4] == b[1:4]).all()


def test_matching_halves_get_matching_details() -> None:
    plan = replace(night_plan(night((0.3, 0.2, 0.015), (0.5, 0.1, 0.02))), axis=0.5)
    assert [p[0] for _, p, _ in with_dots(plan, 32).marks] == [0.5, 0.3]
    marks = with_dots(plan, 32, match=True).marks
    assert sorted(round(p[0], 6) for _, p, _ in marks) == [0.3, 0.5, 0.7]


def test_the_number_of_colors_is_kept() -> None:
    red = night_plan(night((0.2, 0.2, 0.015), color="#e03030"))
    assert not with_dots(red, 32, colors=2).marks
    assert len(with_dots(red, 32, colors=3).palette) == 3
    near = with_dots(night_plan(night((0.2, 0.2, 0.015), color="#d0cabc")), 32, colors=2)
    assert len(near.marks) == 1 and len(near.palette) == 2
    # The nearest of two colors is the sky itself, and there it would not be seen.
    assert not with_dots(night_plan(night((0.2, 0.2, 0.015), color="#2a3a60")), 32, colors=2).marks


def test_a_glint_lies_on_top_of_its_pupil() -> None:
    image = night((0.2, 0.2, 0.03))
    ImageDraw.Draw(image).ellipse([v * SIZE for v in (0.2, 0.18, 0.22, 0.2)], fill="#a01010")
    sheet = with_dots(night_plan(image), 32)
    assert len(sheet.marks) == 2
    assert sheet.picture(SIZE)[round(0.19 * SIZE), round(0.21 * SIZE), 1] < 60


def test_a_detail_beside_an_edge_the_plan_has_moved_is_found() -> None:
    plan = night_plan(night((0.5, 0.39, 0.02), color="#5a2020"))
    y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / SIZE
    moved = plan.with_labels((np.hypot(x - 0.5, y - 0.6) < 0.228).astype(np.uint8))
    found = [(p[0], p[1]) for _, p, _ in with_dots(moved, 32).marks]
    assert len(found) == 1 and abs(found[0][1] - 0.39) < 0.011


def test_the_emblem_has_the_details_unless_it_is_to_be_bold() -> None:
    image = night((0.2, 0.2, 0.012), (0.81, 0.11, 0.012)).resize((512, 512))
    settings = replace(QUICK, kind="drawing", layers=12)
    made = draw_emblem(image, settings)
    assert len(made.sheet.marks) == 2 and len(made.layers) <= 12
    assert oklab(render(made.layers, SIZE))[round(0.2 * SIZE), round(0.2 * SIZE), 0] > 0.9
    assert not build.make_sheet(np.asarray(image), replace(settings, detail=0.1))[0].marks


def board(*things: tuple[str, float, float, float, float], ink: str = "#f4f1de") -> Sheet:
    """Things on a plain ground, as a plan: kind, middle, half width and half height."""
    big = SIZE * 8
    image = Image.new("RGB", (big, big), "#264653")
    draw = ImageDraw.Draw(image)
    for kind, x, y, w, h in things:
        box = [v * big for v in (x - w, y - h, x + w, y + h)]
        if kind == "bar":
            draw.rectangle(box, fill=ink)
        elif kind == "dot":
            draw.ellipse(box, fill=ink)
        elif kind == "wedge":
            draw.polygon([(box[0], box[1]), (box[2], box[1]), (x * big, box[3])], fill=ink)
        else:  # a bar that leans to the "left" or the "right"
            lean = 0.03 * big * (1 if kind == "right" else -1)
            low = [(box[2] - lean, box[3]), (box[0] - lean, box[3])]
            draw.polygon([(box[0] + lean, box[1]), (box[2] + lean, box[1]), *low], fill=ink)
    source = np.asarray(image.resize((SIZE, SIZE), Image.Resampling.LANCZOS))
    labels = (source[..., 0] > 140).astype(np.uint8)
    return Sheet(labels, np.array([[38.0, 70, 83], [244, 241, 222]]), source)


def test_nine_of_a_kind_get_one_shape_and_stand_in_line() -> None:
    jitter = iter((0.003, -0.002, 0.0, 0.002, -0.003, 0.001, 0.0, 0.003, -0.001))
    spots = [(x, y) for y in (0.3, 0.45, 0.6) for x in (0.35, 0.5, 0.65)]
    sheet = with_rows(board(*(("wedge", x + next(jitter), y, 0.03, 0.025) for x, y in spots)), 32)
    assert len(sheet.marks) == 9
    assert len({(shape, *pose[2:], color) for shape, pose, color in sheet.marks}) == 1
    assert len({p[0] for _, p, _ in sheet.marks}) == len({p[1] for _, p, _ in sheet.marks}) == 3
    assert not sheet.without_marks().labels.any()


def test_small_long_things_are_bars_and_small_round_ones_are_dots() -> None:
    row = (0.3, 0.4, 0.5, 0.6)
    bars = with_rows(board(*(("bar", x, 0.5, 0.007, 0.06) for x in row)), 32).marks
    assert {SHAPE_IDS[shape] for shape, _, _ in bars} == {"square-full"} and len(bars) == 4
    dots = with_rows(board(*(("dot", x, 0.5, 0.017, 0.017) for x in row)), 32).marks
    assert {SHAPE_IDS[shape] for shape, _, _ in dots} == {"full-circle"} and len(dots) == 4


def test_even_steps_are_exactly_even_about_the_axis() -> None:
    row = (0.352, 0.424, 0.5, 0.578, 0.648)
    plan = replace(board(*(("bar", x, 0.5, 0.02, 0.04) for x in row)), axis=0.5)
    x = sorted(p[0] for _, p, _ in with_rows(plan, 32).marks)
    assert np.allclose(np.diff(x), x[1] - x[0]) and x[0] + x[-1] == pytest.approx(1)


def test_things_the_plan_has_melted_together_are_found_in_the_picture() -> None:
    whole = board(*(("bar", x, 0.5, 0.025, 0.04) for x in (0.4, 0.465, 0.53, 0.595)))
    labels = whole.labels.copy()
    row = labels.any(1)
    labels[row, labels.any(0).argmax() : SIZE - labels.any(0)[::-1].argmax()] = 1
    sheet = with_rows(replace(whole, labels=labels), 32)
    assert len(sheet.marks) == 4
    assert not sheet.without_marks().labels.any()


def test_a_group_is_left_alone_unless_it_is_three_alike_and_fits() -> None:
    row = [("bar", x, 0.5, 0.02, 0.04) for x in (0.3, 0.4, 0.5, 0.6)]
    assert not with_rows(board(*row[:2]), 32).marks
    assert not with_rows(board(*row), 8).marks
    mixed = [row[0], ("dot", 0.4, 0.5, 0.012, 0.012), ("wedge", 0.55, 0.5, 0.035, 0.03)]
    assert not with_rows(board(*mixed), 32).marks


def test_rows_and_details_leave_half_the_layers_for_the_rest() -> None:
    row = [("bar", 0.1 + 0.075 * i, 0.5, 0.02, 0.04) for i in range(12)]
    stars = [("dot", 0.1 + 0.15 * i, 0.1 + 0.03 * i, 0.007 + 0.0012 * i, 0.0) for i in range(6)]
    full = board(*row, *((k, x, y, r, r) for k, x, y, r, _ in stars))
    labels = full.labels.copy()
    labels[: SIZE // 3] = 0
    plan = with_rows(replace(full, labels=labels), 32)
    assert len(plan.marks) == 12
    assert len(with_dots(plan, 32).marks) <= 16


def test_nothing_is_moved_far_to_stand_in_line() -> None:
    row = [0.0875 + 0.075 * i for i in range(12)]
    marks = with_rows(board(*(("bar", x, 0.5, 0.02, 0.04) for x in row)), 32).marks
    assert np.allclose(sorted(p[0] for _, p, _ in marks), row, atol=0.013)
    slope = [0.4 + 0.009 * i for i in range(12)]
    things = [("bar", x, y, 0.02, 0.04) for x, y in zip(row, slope, strict=True)]
    marks = with_rows(board(*things), 32).marks
    assert np.allclose(sorted(p[1] for _, p, _ in marks), slope, atol=0.013)


def test_things_that_lean_both_ways_come_on_both_sides_or_not_at_all() -> None:
    def pair(n: int) -> Sheet:
        left = [("left", 0.08 + 0.055 * i, 0.5, 0.012, 0.05) for i in range(n)]
        right = [("right", 1 - x, y, w, h) for _, x, y, w, h in left]
        return replace(board(*left, *right), axis=0.5)

    for match in (False, True):
        sheet = with_rows(pair(4), 32, match=match)
        assert len(sheet.marks) == 8
        labels = sheet.picture(SIZE)[..., 0] > 140
        assert (labels != labels[:, ::-1]).mean() < 0.001
        assert not with_rows(pair(7), 32, match=match).marks


def test_matching_halves_match_even_if_the_picture_does_not() -> None:
    plan = board(*(("bar", x, 0.5, 0.02, 0.04) for x in (0.15, 0.25, 0.35, 0.65)))
    plan = replace(plan, axis=0.5)
    assert len(with_rows(plan, 32).marks) == 4
    x = sorted(p[0] for _, p, _ in with_rows(plan, 32, match=True).marks)
    assert np.allclose(x, [0.15, 0.25, 0.35, 0.65, 0.75, 0.85])


def test_a_row_does_not_hide_what_lies_on_it() -> None:
    row = (0.2, 0.4, 0.6, 0.8)
    tiles = board(*(("bar", x, 0.5, 0.04, 0.04) for x in row))
    pips = board(*(("bar", x, 0.5, 0.013, 0.013) for x in row)).labels > 0
    source = tiles.source.copy()
    source[pips] = (180, 30, 30)
    labels = np.where(pips, 2, tiles.labels).astype(np.uint8)
    plan = Sheet(labels, np.vstack([tiles.palette, [180.0, 30, 30]]), source)
    sheet = with_rows(plan, 32)
    assert len(sheet.marks) == 4 and (sheet.labels[pips] == 2).mean() > 0.8


def test_the_plan_of_a_picture_has_its_rows() -> None:
    row = board(*(("bar", x, 0.5, 0.02, 0.05) for x in (0.2, 0.4, 0.6, 0.8))).source
    image = cv2.resize(row, (512, 512), interpolation=cv2.INTER_CUBIC)
    settings = replace(QUICK, kind="drawing")
    assert len(build.make_sheet(image, settings)[0].marks) == 4
    assert not build.make_sheet(image, replace(settings, detail=0.1))[0].marks
