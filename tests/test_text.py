"""Writing in a picture, set in the editor's letters. The networks are stood in for."""

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from emblem32.app import jobs
from emblem32.flat import text
from emblem32.flat.build import Settings, Spot, draw_emblem, look_at, make_sheet
from emblem32.flat.color import oklab
from emblem32.flat.guide import steps
from emblem32.flat.outline import POOL
from emblem32.flat.redraw import redraw
from emblem32.flat.sheet import Arr
from emblem32.flat.text import find_writing, with_writing, without_writing, written
from emblem32.layers import Layer, SearchConfig
from emblem32.shapes import LETTER_IDS, SHAPE_IDS, TOOL_IDS, render_mask

SIDE, HIGH = 512, 0.12
BLUE, WHITE = (30, 60, 140), (245, 245, 245)
PLACES = {"letter-a": 0.37, "letter-b": 0.5, "seven": 0.63}


def picture() -> Arr:
    """A blue disc on grey that says AB7."""
    y, x = np.mgrid[:SIDE, :SIDE] / SIDE
    out = np.full((SIDE, SIDE, 3), (180, 180, 180), np.uint8)
    out[np.hypot(x - 0.5, y - 0.5) < 0.4] = BLUE
    for shape, at in PLACES.items():
        out[render_mask(shape, at, 0.5, 0.05, HIGH / 2, 0, SIDE) > 0.5] = WHITE
    return out


class Finder:
    """Sees one line, turned as OpenCV gives it: from the lower left, clockwise."""

    line = ((0.27, 0.58), (0.27, 0.42), (0.73, 0.42), (0.73, 0.58))

    def detect(self, picture: Arr) -> tuple[list[Arr], list[float]]:
        return [np.array(self.line) * len(picture)], [0.9]


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    says: dict[str, Any] = {"text": "ab7", "sure": 0.999}
    monkeypatch.setattr(text, "model_path", lambda sha, name: tmp_path / name)
    monkeypatch.setattr(text, "_networks", lambda *_: (Finder(), None))
    monkeypatch.setattr(
        text,
        "_read",
        lambda *_: (says["text"], says["sure"], [0.17, 0.5, 0.83][: len(says["text"])]),
    )
    return says


def test_the_search_never_uses_a_letter() -> None:
    assert len(TOOL_IDS) == 60 and len(LETTER_IDS) == 36
    assert SHAPE_IDS[:60] == TOOL_IDS  # so that nothing older is renumbered
    assert not set(POOL) & {SHAPE_IDS.index(s) for s in LETTER_IDS}
    assert not set(SearchConfig().shapes) & set(LETTER_IDS)


def test_a_word_is_set_where_it_was_written(reader: dict[str, Any]) -> None:
    (line,) = find_writing(picture(), 16)
    assert line.says == "ab7"
    for pose, at in zip(line.poses, PLACES.values(), strict=True):
        assert abs(pose[0] - at) < 0.02 and abs(pose[1] - 0.5) < 0.01
        assert abs(2 * pose[3] - HIGH) < 0.01 and pose[4] == 0
    ends = [(p[0] - p[2], p[0] + p[2]) for p in line.poses]
    gaps = [b[0] - a[1] for a, b in zip(ends, ends[1:], strict=False)]
    assert min(gaps) > 0.005 and abs(gaps[0] - gaps[1]) < 0.002


def test_what_is_not_surely_a_word_is_left_alone(reader: dict[str, Any]) -> None:
    image = picture()
    reader["sure"] = 0.97
    assert find_writing(image, 16) == []
    reader["sure"] = 0.999
    assert find_writing(image, 2) == []  # no room for three
    reader["text"] = "i"
    assert find_writing(image, 16) == []


def test_outlined_letters_keep_their_own_color(reader: dict[str, Any]) -> None:
    image = np.full((SIDE, SIDE, 3), (190, 30, 30), np.uint8)
    letters = np.zeros((SIDE, SIDE), np.uint8)
    for shape, at in PLACES.items():
        letters[render_mask(shape, at, 0.5, 0.045, HIGH / 2, 0, SIDE) > 0.5] = 1
    image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = (10, 10, 10)
    image[letters > 0] = WHITE
    (line,) = find_writing(image, 16)
    assert line.color[0] > 0.9
    clean = without_writing(image, [line])
    assert np.abs(clean.astype(int) - (190, 30, 30)).max() < 40


def test_ink_unlike_the_letters_read_is_left_alone(
    reader: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text, "_likeness", lambda *_: 0.2)
    assert find_writing(picture(), 16) == []


def test_writing_keeps_to_the_colors_asked_for(reader: dict[str, Any]) -> None:
    sheet, _ = make_sheet(picture(), Settings(colors=2, kind="drawing"))
    assert written(sheet) == "AB7" and len(np.unique(sheet.labels)) == 2


def test_words_on_one_line_are_told_apart() -> None:
    sheet, _ = make_sheet(picture(), Settings(letters=False, kind="drawing"))
    x = dict(zip("goteam", (0.1, 0.18, 0.36, 0.44, 0.52, 0.6), strict=True))
    first = tuple(np.array([v, 0.4, 0.03, 0.05, 0, 0]) for v in x.values())
    second = tuple(np.array([v, 0.6, 0.03, 0.05, 0, 0]) for v in (0.1, 0.18))
    none, blank = np.array([0.95, 0, 0]), np.zeros((4, 4), bool)
    lines = [text.Line("goteam", first, none, blank), text.Line("66", second, none, blank)]
    assert written(with_writing(sheet, lines)) == "GO TEAM 66"


def test_the_guide_sends_nobody_to_the_tools_for_a_letter() -> None:
    letter, square = (
        steps([Layer(s, 0.5, 0.5, 0.1, 0.1, 0)])[0] for s in ("letter-t", "square-full")
    )
    assert letter.place.startswith("Type") and square.place == "Tools, row 11, place 1"


def test_a_part_with_a_covered_letter_is_not_redrawn(reader: dict[str, Any]) -> None:
    layers = draw_emblem(picture(), Settings(effort="warm")).layers
    layers.append(Layer("full-circle", 0.37, 0.5, 0.1, 0.1, 0))
    with pytest.raises(ValueError, match="under another shape"):
        redraw(layers, look_at(picture(), Settings()).sheet, Spot(0.5, 0.5, 0.2))


def test_writing_drawn_with_other_shapes_is_redrawn_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[bool] = []

    def look(_: Arr, settings: Settings) -> Any:
        asked.append(settings.letters)
        return SimpleNamespace(sheet=None)

    monkeypatch.setattr(jobs, "look_at", look)
    monkeypatch.setattr(jobs, "redraw", lambda layers, *_, **__: layers)
    for shape in ("full-circle", "letter-a"):
        part: Any = SimpleNamespace(
            layers=[Layer(shape, 0.5, 0.5, 0.1, 0.1, 0)], kind="drawing", number=1, seed=0
        )
        part.spot = Spot(0.5, 0.5, 0.2)
        job: Any = SimpleNamespace(picture=picture(), settings=Settings())
        jobs._part(job, part, lambda *_: None)
    assert asked == [False, True]


def test_one_character_counts_beside_a_word() -> None:
    def line(says: str, x: float, y: float, tall: float) -> text.Line:
        poses = tuple(np.array([x + 0.1 * i, y, 0.04, tall, 0, 0]) for i in range(len(says)))
        return text.Line(says, poses, np.zeros(3), np.zeros((4, 4), bool))

    word = line("team", 0.2, 0.5, 0.06)
    assert text._in_line(line("7", 0.68, 0.51, 0.06), word)
    assert text._in_line(line("7", 0.08, 0.5, 0.07), word)
    assert not text._in_line(line("7", 0.68, 0.6, 0.06), word)
    assert not text._in_line(line("7", 0.68, 0.5, 0.1), word)
    assert not text._in_line(line("7", 0.95, 0.5, 0.06), word)


def test_the_picture_beneath_is_mended(reader: dict[str, Any]) -> None:
    clean = without_writing(picture(), find_writing(picture(), 16))
    middle = clean[int(0.42 * SIDE) : int(0.58 * SIDE), int(0.27 * SIDE) : int(0.73 * SIDE)]
    assert np.abs(middle.astype(int) - BLUE).max() < 40


def test_an_emblem_says_what_the_picture_says(reader: dict[str, Any]) -> None:
    settings = Settings(effort="warm")
    seen = look_at(picture(), settings)
    assert seen.writing == "AB7"
    layers = draw_emblem(picture(), settings).layers
    assert [v.shape for v in layers if v.shape in LETTER_IDS] == list(PLACES)
    assert len(layers) <= 32
    plain = make_sheet(picture(), Settings(letters=False))[0]
    assert written(plain) == ""

    again = redraw(layers, seen.sheet, Spot(0.5, 0.5, 0.2), rounds=1, moves=10, res=128)
    assert [v for v in again if v.shape in LETTER_IDS] == [
        v for v in layers if v.shape in LETTER_IDS
    ]


def test_letters_can_be_seen_on_any_ground(reader: dict[str, Any]) -> None:
    (line,) = find_writing(picture(), 16)
    clean = without_writing(picture(), [line])
    sheet, _ = make_sheet(clean, Settings(letters=False, kind="drawing"))
    ground = sheet.labels[int(0.75 * len(sheet.labels)), len(sheet.labels) // 2]

    same = replace(line, color=oklab(sheet.palette)[ground])
    out = with_writing(sheet, [same])
    light = oklab(out.palette)[:, 0]
    assert abs(light[out.marks[-1][2]] - light[ground]) > 0.2


def test_letters_that_touch_are_cut_where_they_were_read() -> None:
    ink = np.zeros((96, 300), bool)
    ink[10:86, 10:290] = True
    boxes = text._characters(ink, [0.2, 0.5, 0.8])
    assert boxes is not None and [b[0] for b in boxes] == [10, 105, 195]
    assert text._characters(np.zeros((96, 300), bool), [0.5]) is None


def test_two_words_stay_two() -> None:
    old = [(0, 40), (50, 90), (190, 230), (240, 280)]
    placed = text._set(old, [40.0] * 4, 96)
    assert placed is not None
    ends = [(m - w / 2, m + w / 2) for m, w in placed]
    assert ends[2][0] - ends[1][1] > 60
    assert text._set([(0, 10), (12, 22)], [40.0, 40.0], 96) is None


def test_the_reader_says_where_each_character_is() -> None:
    class Net:
        def setInput(self, blob: Arr) -> None:
            assert blob.shape == (1, 1, 32, 100)

        def forward(self) -> Arr:
            score = np.zeros((26, 1, 37), np.float32)
            score[:, 0, 0] = 20
            for t in (4, 5, 12, 20):
                score[t, 0, 0], score[t, 0, 11] = 0, 20  # an a, the first over two steps
            return score

    net: Any = Net()
    says, sure, places = text._read(net, np.zeros((96, 300, 3), np.uint8))
    assert says == "aaa" and sure > 0.99
    assert np.allclose(places, [5 / 26, 12.5 / 26, 20.5 / 26])


def test_the_reader_is_checked_and_fetched_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path))
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        return b"model"

    monkeypatch.setattr(text, "download", fake)
    assert find_writing(picture(), 16) == []  # without it, nothing is read
    with pytest.raises(ValueError, match="not the file"):
        text.fetch_reader()
    sha = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setattr(text, "_FILES", {"a.onnx": ("x/", sha), "b.onnx": ("y/", sha)})
    asked.clear()
    text.fetch_reader()
    text.fetch_reader()
    assert text.has_reader() and len(asked) == 2


def test_the_ink_stops_at_the_edge_of_a_sign() -> None:
    line = np.full((96, 300, 3), (190, 20, 20), np.uint8)
    line[:, :12] = (221, 221, 221)
    cv2.rectangle(line, (12, 20), (60, 76), (255, 255, 255), -1)
    cv2.rectangle(line, (120, 20), (260, 76), (255, 255, 255), -1)
    ((ink, _),) = text._inks(line, 2)
    assert not ink[:, :10].any() and ink[40, 40] and ink[40, 200]
