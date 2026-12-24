"""The whole path from an image file to a guide, and the command line."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from emblem32 import cli, cpu_search, focus
from emblem32.arrays import Array
from emblem32.layers import Layer, SearchConfig, background
from emblem32.pipeline import Options, build, choose_attempt, pixel_score
from emblem32.regions import color_regions, residual_regions
from emblem32.shapes import SHAPE_IDS

EXAMPLES = Path(__file__).parent.parent / "examples"
QUICK = [
    "--engine",
    "cpu",
    "--res",
    "32",
    "--layers",
    "5",
    "--candidates",
    "40",
    "--refine-passes",
    "0",
]


@pytest.fixture
def picture(tmp_path: Path, scene: Image.Image) -> Path:
    path = tmp_path / "scene.png"
    scene.save(path)
    return path


def test_command_line_writes_a_complete_build(picture: Path, tmp_path: Path) -> None:
    assert cli.main([str(picture), *QUICK]) == 0
    out = tmp_path / "scene_emblem"
    rows = json.loads((out / "template.json").read_text(encoding="utf-8"))
    assert 1 < len(rows) <= 5
    assert [row["layer"] for row in rows] == list(range(1, len(rows) + 1))
    assert {row["shape_id"] for row in rows} <= set(SHAPE_IDS)
    assert len(list((out / "steps").iterdir())) == len(rows)
    assert Image.open(out / "emblem.png").size == (512, 512)
    assert Image.open(out / "comparison.png").size == (512 * 3 + 16, 512)
    text = (out / "template.txt").read_text(encoding="utf-8")
    assert text.count("\nLayer ") == len(rows)


def test_same_seed_gives_the_same_files(picture: Path, tmp_path: Path) -> None:
    for name in ("a", "b"):
        assert cli.main([str(picture), "-o", str(tmp_path / name), *QUICK]) == 0
    for name in ("template.json", "emblem.png", "guide.png"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_best_of_keeps_every_attempt_and_any_can_be_rebuilt(picture: Path, tmp_path: Path) -> None:
    assert cli.main([str(picture), "-o", str(tmp_path / "a"), "--best-of", "2", *QUICK]) == 0
    kept = sorted(p.name for p in (tmp_path / "a" / "attempts").iterdir())
    assert kept == ["attempt_1_seed0.png", "attempt_2_seed1.png"]
    assert cli.main([str(picture), "-o", str(tmp_path / "b"), "--seed", "1", *QUICK]) == 0
    second = (tmp_path / "a" / "attempts" / kept[1]).read_bytes()
    assert second == (tmp_path / "b" / "emblem.png").read_bytes()


def test_a_torch_attempt_can_be_rebuilt(picture: Path, tmp_path: Path) -> None:
    flags = ["--engine", "torch", "--device", "cpu", "--no-models", "--res", "32"]
    flags += ["--layers", "4", "--pool", "60", "--survivors", "4", "--rounds", "2"]
    flags += ["--refine-steps", "3"]
    assert cli.main([str(picture), "-o", str(tmp_path / "a"), "--best-of", "2", *flags]) == 0
    alone = ["--seed", "1", "--builder", "greedy"]
    assert cli.main([str(picture), "-o", str(tmp_path / "b"), *alone, *flags]) == 0
    second = (tmp_path / "a" / "attempts" / "attempt_2_seed1_greedy.png").read_bytes()
    assert second == (tmp_path / "b" / "emblem.png").read_bytes()


@pytest.mark.parametrize("engine", ["flat", "cpu"])
@pytest.mark.parametrize(
    "flags",
    [
        ["--layers", "33"],
        ["--layers", "0"],
        ["--best-of", "0"],
        ["--focus", "50"],
        ["--colors", "1"],
        ["--res", "x"],
        ["--res", "100000"],
        ["--seed", "-1"],
        ["--seed", "4294967296"],
        ["--edge-weight", "-5"],
        ["--edge-weight", "nan"],
        ["--edge-weight", "inf"],
        ["--focus", "nan,3"],
        ["--focus", "50,50,6,-20"],
    ],
)
def test_bad_arguments_are_refused(
    picture: Path, engine: str, flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([str(picture), "--engine", engine, *flags])
    assert error.value.code == 2
    assert "emblem32: error:" in capsys.readouterr().err


def test_a_missing_file_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([str(tmp_path / "none.png")]) == 1
    assert "none.png" in capsys.readouterr().err
    assert not (tmp_path / "none_emblem").exists()


def test_a_folder_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for folder in (str(tmp_path), "."):
        assert cli.main([folder]) == 1
        assert "is a folder" in capsys.readouterr().err


def test_an_enormous_image_is_reported(
    picture: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert cli.main([str(picture)]) == 1
    assert "too many pixels" in capsys.readouterr().err


def test_an_option_the_engine_would_ignore_is_refused(
    picture: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for flags in (["--res", "64"], ["--engine", "cpu", "--detail", "0.2"]):
        with pytest.raises(SystemExit):
            cli.main([str(picture), *flags])
        assert "only works with" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ["--style", "art", "--detail", "1"],
        ["--style", "art", "--colors", "5"],
        ["--style", "cartoon", "--halves", "match"],
        ["--style", "cartoon", "--mustache"],
        ["--palette", "moss"],
        ["--mustache"],
        ["--no-mustache"],
    ],
)
def test_an_option_of_the_other_style_is_refused(
    flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["picture.png", *flags])
    assert "means nothing to the" in capsys.readouterr().err


def test_running_out_of_memory_is_reported(
    picture: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_: object) -> None:
        raise MemoryError

    monkeypatch.setattr(cpu_search, "search", fail)
    assert cli.main([str(picture), "--engine", "cpu"]) == 1
    assert "not enough memory" in capsys.readouterr().err


def test_large_seeds_build(tmp_path: Path) -> None:
    pear = str(EXAMPLES / "images" / "pear.png")
    for seed in ("3000000", "4294967295"):
        assert cli.main([pear, "-o", str(tmp_path / "out"), "--seed", seed, *QUICK]) == 0


def test_output_names_print_whatever_the_encoding(picture: Path, tmp_path: Path) -> None:
    out = tmp_path / "\u72d0"
    done = subprocess.run(
        [sys.executable, "-m", "emblem32", str(picture), "-o", str(out), *QUICK],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
    )
    assert done.returncode == 0, done.stderr
    assert b"\\u72d0" in done.stdout
    assert (out / "emblem.png").exists()


Seen = tuple[Array, Array]


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[Seen]:
    """Replace the search, and collect the (target, weight) pairs it is given."""
    seen: list[Seen] = []

    def fake(
        target: Array, config: SearchConfig, weight: Array, progress: object
    ) -> tuple[list[Layer], Array]:
        seen.append((target, weight))
        return [background(target)], target

    monkeypatch.setattr(cpu_search, "search", fake)
    return seen


def test_edge_weight_and_focus_reach_the_search(picture: Path, searched: list[Seen]) -> None:
    for flags in (
        ["--edge-weight", "0"],
        ["--edge-weight", "2"],
        ["--edge-weight", "0", "--focus", "25,75,5,8"],
    ):
        assert cli.main([str(picture), "--engine", "cpu", "--res", "48", *flags]) == 0
    flat, edges, spot = (weight[..., 0] for _, weight in searched)
    assert (flat == 1.0).all()
    assert edges.max() == pytest.approx(3.0)
    y, x = divmod(int(spot.argmax()), 48)
    assert ((x + 0.5) / 48, (y + 0.5) / 48) == pytest.approx((0.25, 0.75), abs=0.02)
    assert spot.max() == pytest.approx(9.0, rel=0.1)


def test_a_small_face_is_what_gets_built(
    scene: Image.Image, searched: list[Seen], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(focus, "_find_face", lambda gray: (300, 300, 80, 80))
    search = SearchConfig(res=64)
    zoomed, zoom = focus.zoom_to_face(scene)
    result = build(scene, Options(colors=0, search=search))
    assert zoom > 2
    assert result.reference.tobytes() == zoomed.tobytes()
    small = np.asarray(zoomed.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32)
    np.testing.assert_array_equal(searched[0][0], small)
    assert searched[0][1].max() > 5.0  # the eyes and mouth stand out
    ignored = build(scene, Options(colors=0, search=search, find_faces=False))
    assert ignored.reference.tobytes() == scene.tobytes()


def test_the_number_of_colors_is_honored(searched: list[Seen]) -> None:
    flat = Image.open(EXAMPLES / "images" / "lighthouse.png")

    def built(colors: int | None) -> Image.Image:
        return build(flat, Options(colors=colors)).target

    for colors in (3, 5):
        assert len(built(colors).getcolors() or []) == colors
    assert built(None).tobytes() == built(16).tobytes()
    shaded = Image.open(EXAMPLES / "images" / "pear.png")
    default, explicit = (build(shaded, Options(colors=c)).target for c in (None, 14))
    assert default.tobytes() == explicit.tobytes()


def test_an_image_object_is_treated_like_a_file(tmp_path: Path, searched: list[Seen]) -> None:
    image = Image.new("RGBA", (60, 40), (200, 0, 0, 0))
    image.paste((0, 0, 255, 255), (0, 0, 60, 10))
    image.getexif()[0x0112] = 6
    image.save(tmp_path / "a.png", exif=image.getexif())
    options = Options(colors=0)
    from_file = build(tmp_path / "a.png", options).reference
    assert build(image, options).reference.tobytes() == from_file.tobytes()
    assert from_file.getpixel((10, 256)) == (255, 255, 255)
    assert from_file.getpixel((500, 256)) == (0, 0, 255)


def test_a_rerun_clears_old_attempts_but_nothing_else(
    picture: Path, tmp_path: Path, searched: list[Seen]
) -> None:
    out = tmp_path / "out"
    assert cli.main([str(picture), "-o", str(out), "--engine", "cpu", "--best-of", "3"]) == 0
    assert cli.main([str(picture), "-o", str(out), "--engine", "cpu", "--best-of", "2"]) == 0
    assert len(list((out / "attempts").iterdir())) == 2
    (out / "attempts" / "attempt_mine.png").touch()
    assert cli.main([str(picture), "-o", str(out), "--engine", "cpu"]) == 0
    assert [p.name for p in (out / "attempts").iterdir()] == ["attempt_mine.png"]
    (out / "attempts" / "attempt_mine.png").unlink()
    assert cli.main([str(picture), "-o", str(out), "--engine", "cpu"]) == 0
    assert not (out / "attempts").exists()


def test_asking_for_a_missing_gpu_is_an_error(
    picture: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli.main([str(picture), "--engine", "torch", "--device", "cuda"]) == 1
    assert "does not see a GPU" in capsys.readouterr().err


def test_the_cpu_engine_does_not_import_torch(picture: Path) -> None:
    code = (
        "import sys; from emblem32.cli import main; "
        f"main({[str(picture), *QUICK]!r}); print('torch' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split()[-1] == "False"


def test_options_are_checked() -> None:
    with pytest.raises(ValueError, match="engine"):
        Options(engine="gpu")


def test_raw_image_mode_skips_flattening(scene: Image.Image) -> None:
    search = SearchConfig(layers=1, res=32)
    result = build(scene, Options(colors=0, search=search))
    assert result.target.tobytes() == result.reference.tobytes()


def test_attempts_are_chosen_by_rank_then_blend() -> None:
    # The second judge has the wider spread but only one vote.
    assert choose_attempt([(0.1, 9.0), (0.2, 5.0), (0.3, 1.0)], [3.0, 1.0, 2.0]) == 1
    assert choose_attempt([(0.1, 0.2), (0.2, 0.1)], [2.0, 1.0]) == 1
    assert choose_attempt([(5.0,)], [5.0]) == 0


def test_pixel_score_prefers_the_right_edges(target: np.ndarray) -> None:
    ones = np.ones((48, 48, 1), dtype=np.float32)
    assert pixel_score(target, target, ones) == 0.0
    flat = np.full_like(target, float(target.mean()))
    assert pixel_score(flat, target, ones) > float(((flat - target) ** 2).mean())


def test_regions_are_found_where_they_are() -> None:
    goal = np.zeros((64, 64, 3), dtype=np.float32)
    goal[10:20, 8:48] = 200.0
    bar = color_regions(goal, colors=2)[1]
    assert bar.area == pytest.approx(400 / 4096)
    assert (bar.fit.cx, bar.fit.cy) == pytest.approx((27.5 / 64, 14.5 / 64), abs=1e-6)
    assert bar.fit.sx > 3 * bar.fit.sy
    assert bar.fit.theta % np.pi == pytest.approx(0.0, abs=1e-6) or bar.fit.theta == pytest.approx(
        np.pi
    )
    fits = residual_regions(np.zeros_like(goal), goal, np.ones((64, 64, 1), dtype=np.float32))
    assert len(fits) == 1
    assert (fits[0].cx, fits[0].cy) == pytest.approx((27.5 / 64, 14.5 / 64), abs=0.02)


def test_example_images_match_their_script(tmp_path: Path) -> None:
    runpy.run_path(str(EXAMPLES / "make_images.py"))["main"](tmp_path)
    for path in (EXAMPLES / "images").glob("*.png"):
        stored = np.asarray(Image.open(path), dtype=float)
        drawn = np.asarray(Image.open(tmp_path / path.name), dtype=float)
        assert np.abs(stored - drawn).mean() < 0.5, path.name
