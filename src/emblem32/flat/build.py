"""Picture in, emblem out."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..kinds import KINDS, PALETTES, STYLES
from ..layers import Layer
from ..shapes import SHAPE_IDS
from .budget import MARKED, fit_budget
from .cartoon import cartoon_sheet
from .compose import Chains, Look, Problem, Stack, improve, settle
from .dots import with_dots
from .draw import render
from .face import PARTS, Face, can_run, face_models, find_face, has_mustache, is_human, name_parts
from .mirror import center, even_out, matched
from .outline import coverage
from .parts import parts_of, parts_sheet
from .photo import photo_sheet, straightened
from .portrait import portrait_sheet
from .poster import best_poster, poster_sheet, value
from .rows import with_rows
from .sheet import SIZE, Arr, Sheet, drawn_sheet
from .smooth import smooth
from .subject import Box, find_subject
from .text import Line, find_writing, with_writing, without_writing, written

FULL, QUICK = "full", "quick"
_EFFORT = {  # chains, coarse rounds, coarse moves, fine moves, fine working size
    QUICK: (8, 5, 40, 0, 0),
    FULL: (16, 10, 160, 60, 256),
    "warm": (2, 1, 2, 2, 64),  # see warm_up
}

_BOLD = 0.25  # detail below which small dots are left out
_LAST = {FULL: 4000, "warm": 2}  # steps of the last touch, see smooth.py


_ART = {  # for each stage: working size, rounds, moves, heat, price of a layer, rounds judged
    QUICK: ((128, 6, 60, 1.0, 9.0, 2),),
    FULL: ((128, 8, 200, 1.0, 9.0, 2), (256, 8, 250, 0.25, 5.0, 6)),
}
_SAY = 0.02  # of the judge, against a share of the error


@dataclass(frozen=True)
class Spot:
    """A place that matters, in canvas widths. `gain` is how much more it counts."""

    x: float
    y: float
    radius: float = 0.08
    gain: float = 3.0


@dataclass(frozen=True)
class Settings:
    layers: int = 32  # most layers
    colors: int = 0  # most colors, or 0 to choose
    detail: float = 0.5  # 0 is boldest, 1 keeps the most
    kind: str = "auto"  # or one of KINDS
    style: str = "clean"  # or, for faces, "cartoon" or "art", one of STYLES
    palette: str = "ember"  # which poster, one of PALETTES
    mustache: bool | None = None  # draw one, in the art style; None decides by looking
    mirror: bool | None = None  # make both halves match; None decides by looking
    letters: bool = True  # set writing in the editor's own letters and digits
    parts: bool = False  # draw a photo's subject by its parts, not by its light
    box: Box | None = None  # where the subject is, if it has to be told
    spots: tuple[Spot, ...] = field(default=())
    effort: str = FULL
    seed: int = 0

    def __post_init__(self) -> None:
        if not 4 <= self.layers <= 32:
            raise ValueError("layers must be between 4 and 32")
        if self.colors != 0 and not 2 <= self.colors <= 12:
            raise ValueError("colors must be 0, or between 2 and 12")
        if not 0 <= self.detail <= 1:
            raise ValueError("detail must be between 0 and 1")
        if self.kind not in ("auto", *KINDS):
            raise ValueError(f"kind must be auto, {', '.join(KINDS[:-1])} or {KINDS[-1]}")
        if self.style not in STYLES:
            raise ValueError(f"style must be {', '.join(STYLES[:-1])} or {STYLES[-1]}")
        if self.palette not in PALETTES:
            raise ValueError(f"palette must be one of {', '.join(PALETTES)}")
        if self.style != "clean" and (self.box is not None or self.kind not in ("auto", "face")):
            raise ValueError(f"the {self.style} style is for faces only")
        if self.box is not None:
            if self.kind not in ("auto", "photo"):
                raise ValueError(f"a subject box means nothing for a {self.kind}")
            left, top, right, bottom = self.box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("the subject box must lie inside the picture")
            if min(right - left, bottom - top) < 0.0799:
                raise ValueError("the subject box must be at least 8 percent wide and high")
            if (right - left) * (bottom - top) > 0.98:
                raise ValueError("the subject box must leave some of the picture out")
        if self.effort not in _EFFORT:
            raise ValueError("effort must be quick or full")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be between 0 and 4294967295")


@dataclass
class Emblem:
    layers: list[Layer]
    sheet: Sheet
    kind: str
    seconds: float

    @property
    def colors(self) -> list[tuple[int, int, int]]:
        """The colors in use, in the order they first appear."""
        seen = dict.fromkeys(tuple(round(c) for c in layer.color) for layer in self.layers)
        return [(r, g, b) for r, g, b in seen]


def looks_drawn(image: Arr) -> bool:
    """Drawn art repeats exact colors in its still areas; a photograph's keep drifting."""
    small = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    still = np.abs(small[4:, 4:] - small[:-4, :-4]).max(-1) < 2
    q = (small // 6).astype(np.int64)
    _, count = np.unique(q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2], return_counts=True)
    top = np.sort(count)[::-1][:12].sum() / count.sum()
    return bool(top > 0.75 and still.mean() > 0.5)


def _focus(spots: tuple[Spot, ...]) -> Arr | None:
    if not spots:
        return None
    y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / SIZE
    out = np.ones((SIZE, SIZE))
    for s in spots:
        d = np.hypot(x - s.x, y - s.y) / max(s.radius, 0.01)
        out = np.maximum(out, 1 + s.gain * np.exp(-0.5 * np.maximum(d - 0.5, 0) ** 2 * 4))
    return out


def _person(image: Arr, settings: Settings) -> tuple[Face, Arr, Path] | None:
    """A human face, the parts around it and the networks, or nothing if none is to be seen."""
    insist = settings.kind == "face" or settings.style != "clean"
    models = face_models()
    if models is None:
        if insist:
            if not can_run():
                raise ValueError("the face finder cannot run on this kind of computer")
            raise ValueError("drawing a face needs the face finder; fetch it first")
        return None
    face = find_face(image, models)
    if face is not None:
        parts = name_parts(image, models / PARTS)
        if insist or is_human(face, parts):
            return face, parts, models
    if insist:
        raise ValueError("no face was found in this picture")
    return None


def _focused(sheet: Sheet, settings: Settings) -> Sheet:
    """The sheet with the places marked by hand added to its own."""
    focus = _focus(settings.spots)
    if focus is None or sheet.focus is None:
        return sheet
    return replace(sheet, focus=np.maximum(focus, sheet.focus))


def make_sheet(image: Arr, settings: Settings) -> tuple[Sheet, str]:
    """The flat drawing an emblem is built from, and what kind of picture it was taken for."""
    lines, blank, rest = _written(image, settings)
    sheet, kind = _drawing(blank, rest)
    if lines and kind == "face":  # a word on a cap or a shirt is not what the picture is about
        return _drawing(image, settings)
    return (with_writing(sheet, lines, settings.colors or 0) if lines else sheet), kind


def _written(image: Arr, settings: Settings) -> tuple[list[Line], Arr, Settings]:
    """What is written in the picture, the picture without it, and what is left to draw it with."""
    if (
        not settings.letters
        or settings.style != "clean"
        or settings.kind == "face"
        or settings.mirror
    ):
        return [], image, settings
    lines = find_writing(image, min(settings.layers // 2, settings.layers - 8))
    if not lines:
        return [], image, settings
    # Writing reads one way only, so what it stands on is not mirrored either.
    left = settings.layers - sum(len(v.says) for v in lines)
    return lines, without_writing(image, lines), replace(settings, layers=left, mirror=False)


def _drawing(image: Arr, settings: Settings) -> tuple[Sheet, str]:
    kind, subject = "face" if settings.style != "clean" else settings.kind, None
    if kind == "face" or (kind == "auto" and settings.box is None and not looks_drawn(image)):
        person = _person(image, settings)
        if person is not None:
            draw = cartoon_sheet if settings.style == "cartoon" else portrait_sheet
            sheet = draw(image, *person[:2], settings.layers, settings.colors)
            return _focused(sheet, settings), "face"
    if kind == "auto":
        kind = "drawing" if settings.box is None and looks_drawn(image) else "photo"
    if kind == "photo":
        subject = find_subject(
            cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA), settings.box
        )
        if subject is None:
            kind = "scene"
    focus = _focus(settings.spots)
    # Aim a little under the limit: some parts always take more shapes than they should.
    room = settings.layers / 32
    if subject is not None and settings.parts:
        if settings.mirror is True:
            image, subject, focus = straightened(image, subject, focus)
        keep = None if focus is None else focus > MARKED
        sheet = parts_sheet(
            image,
            subject,
            parts_of(image, subject),
            most=settings.colors - 1 if settings.colors else 7,
            detail=settings.detail,
            keep=keep,
        )
        if settings.mirror is True:
            sheet = matched(sheet)
        elif settings.mirror is None:
            sheet = even_out(sheet, keep=keep)
        if room < 1:
            sheet = fit_budget(sheet, room * (24 + 20 * settings.detail), focus)
        sheet = replace(sheet, focus=focus)
    elif subject is not None:
        budget = room * (14 + 20 * settings.detail)
        sheet = photo_sheet(
            image,
            subject,
            tones=settings.colors - 1 if settings.colors else 4,
            most=settings.colors - 1 if settings.colors else None,
            budget=budget,
            focus=focus,
            mirror=settings.mirror,
        )
    else:
        keep = None if focus is None else focus > MARKED
        budget = room * (16 + 20 * settings.detail)
        sheet = drawn_sheet(
            image,
            settings.colors or 8,
            most=settings.colors or None,
            flat=kind == "drawing",
            keep=keep,
        )
        if settings.mirror is not False:
            sheet = even_out(sheet, keep=keep)
        sheet = replace(fit_budget(sheet, budget, focus), focus=focus)
    sheet = center(sheet)
    if kind == "drawing" and settings.detail >= _BOLD:
        sheet = with_rows(sheet, settings.layers, match=settings.mirror is True)
        sheet = with_dots(
            sheet, settings.layers, colors=settings.colors, match=settings.mirror is True
        )
    return sheet, kind


@dataclass(frozen=True)
class Seen:
    """What a build would aim for, before any shape is placed."""

    sheet: Sheet
    kind: str
    face: Face | None = None
    glasses: bool = False
    mustache: bool = False
    writing: str = ""  # what was read, and is set in the editor's letters


def look_at(image: Image.Image | Arr, settings: Settings) -> Seen:
    """What the engine sees in a picture, in about a second. A build of an art emblem
    compares several drafts; this is the middle one."""
    pixels = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if settings.style != "art":
        sheet, kind = make_sheet(pixels, settings)
        person = _person(pixels, settings) if kind == "face" else None
        return Seen(sheet, kind, person[0] if person else None, writing=written(sheet))
    person = _person(pixels, settings)
    assert person is not None  # it is an error in this style
    face, parts, models = person
    found = has_mustache(pixels, face, models)
    drawn = found if settings.mustache is None else settings.mustache
    sheet = poster_sheet(pixels, face, parts, settings.palette, drawn, 0.45, 0.045)
    return Seen(sheet, "face", face, bool(sheet.marks), drawn)


@cache
def _symmetry(shape: int) -> tuple[int, bool]:
    """(smallest quarter-turn count that leaves the shape unchanged, whether a flip does)."""
    m = coverage(shape, np.array([0.5, 0.5, 0.45, 0.45, 0.0, 0.0]), 200)

    def same(other: Arr) -> bool:
        return bool((m & other).sum() > 0.985 * (m | other).sum())

    turns = 1 if same(np.rot90(m)) else 2 if same(np.rot90(m, 2)) else 4
    return turns, same(np.flip(m, 1))


def simplest(shape: int, pose: Arr) -> Arr:
    """The easiest way to set the same picture: least turning, and no flip that does nothing."""
    x, y, w, h, angle, flip = (float(v) for v in pose)
    turn = round(math.degrees(angle))
    quarters, unflipped = _symmetry(shape)
    if unflipped:
        flip = 0.0
    if quarters < 4:
        turn = (turn + 90) % 180 - 90
    if quarters == 1:
        if abs(w - h) < 1e-6:
            turn = (turn + 45) % 90 - 45
            if SHAPE_IDS[shape] == "full-circle":
                turn = 0
        elif abs(turn) > 45:
            w, h = h, w
            turn -= 90 if turn > 0 else -90
    return np.array([x, y, w, h, math.radians(turn % 360), flip])


def _layer(shape: int, pose: Arr, color: int, sheet: Sheet) -> Layer:
    x, y, w, h, angle, flip = (float(v) for v in simplest(shape, pose))
    r, g, b = (float(c) for c in sheet.palette[color])
    return Layer(
        shape=SHAPE_IDS[shape],
        cx=x,
        cy=y,
        sx=w,
        sy=h,
        theta=angle % (2 * math.pi),
        flip=flip > 0.5,
        outline=False,
        opacity=1.0,
        color=(r, g, b),
    )


def _drawn(stack: Stack, sheet: Sheet) -> list[Layer]:
    """The stack, and on top of it the layers the sheet had already decided."""
    flat = stack.expand(sheet.axis)
    items = [*zip(flat.shape, flat.pose, flat.color, strict=True), *sheet.marks]
    return [_layer(*v, sheet) for v in items]


def _touched(sheet: Sheet) -> list[Layer]:
    disc = SHAPE_IDS.index("full-circle")
    return [
        replace(_layer(disc, pose, 0, sheet), color=(float(r), float(g), float(b)))
        for pose, (r, g, b) in sheet.touches
    ]


def to_layers(stack: Stack, sheet: Sheet) -> list[Layer]:
    return without_idle(_drawn(stack, sheet))


def without_idle(layers: list[Layer], least: float = 0.0002) -> list[Layer]:
    """Drop layers that nobody could see were missing."""
    kept = list(layers)
    whole = render(kept, 256, 1)
    for v in reversed(layers[1:]):
        rest = [k for k in kept if k is not v]
        if (render(rest, 256, 1) != whole).any(-1).mean() < least:
            kept = rest
    return kept


def warm_up() -> None:
    """Compile the search. It takes a minute or so once after installing, then a moment."""
    y, x = np.mgrid[:64, :64]
    picture = np.full((64, 64, 3), (30, 90, 100), np.uint8)
    picture[np.hypot(x - 32, y - 32) < 20] = (230, 120, 60)
    for kind in ("drawing", "photo"):
        draw_emblem(picture, Settings(kind=kind, effort="warm"))


def draw_emblem(
    image: Image.Image | Arr,
    settings: Settings | None = None,
    on_step: Callable[[float, list[Layer]], None] = lambda done, layers: None,
) -> Emblem:
    """Build an emblem from a square picture. The same settings always give the same emblem.

    `on_step` is called as the search goes on, with the share done and the best so far.
    """
    settings = settings or Settings()
    started = time.perf_counter()
    pixels = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if settings.style == "art":
        return _poster(pixels, settings, on_step, started)
    sheet, kind = make_sheet(pixels, settings)
    look = Look(layers=settings.layers)
    chains, rounds, moves, fine_moves, fine = _EFFORT[settings.effort]
    fine_rounds = 3 if fine_moves else 0
    # A move on the fine grid takes about four times as long.
    search_work = rounds * moves + fine_rounds * fine_moves * 4
    work = search_work * (1.2 if fine_moves else 1)  # the rest is the last touch

    goal = sheet
    if sheet.marks:
        # The search builds what lies under the marks, and does not care where they cover it.
        goal = sheet.without_marks()
        look = replace(look, layers=max(settings.layers - len(sheet.marks), 1))
    problem = Problem(goal, look, 128)
    state = Chains.start(problem, chains)
    improve(
        problem,
        state,
        seed=settings.seed,
        rounds=rounds,
        moves=moves,
        on_round=lambda r, c: on_step((r + 1) * moves / work, to_layers(c.best(), sheet)),
    )
    if fine_moves:
        problem = Problem(goal, look, fine)
        before = rounds * moves
        improve(
            problem,
            state,
            seed=settings.seed + 5,
            rounds=fine_rounds,
            moves=fine_moves,
            heat=0.12,
            on_round=lambda r, c: on_step(
                (before + (r + 1) * fine_moves * 4) / work,
                to_layers(c.best(), sheet),
            ),
        )
    stack = settle(problem, state.best())
    if fine_moves:
        on_step(search_work / work, to_layers(stack, sheet))
        stack = smooth(problem, stack, settings.seed, moves=_LAST[settings.effort])
    layers = to_layers(stack, sheet)
    layers += _touched(sheet)[: settings.layers - len(layers)]
    on_step(1.0, layers)  # whoever asked to stop in the meantime is heard here
    return Emblem(layers, sheet, kind, time.perf_counter() - started)


def _poster(
    image: Arr,
    settings: Settings,
    on_step: Callable[[float, list[Layer]], None],
    started: float,
) -> Emblem:
    """A face in the art style.

    The error alone cannot tell which of two stacks still looks like the person, so between
    rounds the best chains are also judged by the network that found the face.
    """
    person = _person(image, settings)
    assert person is not None  # it is an error in this style
    face, parts, models = person
    most = settings.layers
    mustache = settings.mustache
    if mustache is None:
        mustache = has_mustache(image, face, models)
    sheet = best_poster(image, face, parts, models, settings.palette, mustache, most)
    sheet = _focused(sheet, settings)
    goal, look = sheet.without_marks(), Look(layers=max(most - len(sheet.marks), 1))
    plan, chains = _ART[settings.effort], _EFFORT[settings.effort][0]
    work = sum(rounds * moves * res**2 for res, rounds, moves, *_ in plan)
    done = 0

    def worth(stack: Stack) -> float:
        return value(render(_drawn(stack, sheet), 512, 1), image, face, models)

    state: Chains | None = None
    for i, (res, rounds, moves, heat, price, judged) in enumerate(plan):
        problem = Problem(goal, replace(look, layer=price), res)
        if state is None:
            state = Chains.start(problem, chains)

        def report(
            r: int, c: Chains, res: int = res, one: int = moves, last: int = rounds - judged
        ) -> None:
            nonlocal done
            done += one * res**2
            if r >= last:
                base = max(c.cost.min(), 1e-6)
                c.cost[:] = [e / base - _SAY * worth(c.stack(k)) for k, e in enumerate(c.cost)]
            on_step(done / work, to_layers(c.best(), sheet))

        seed = settings.seed + 5 * i
        improve(problem, state, seed=seed, rounds=rounds, moves=moves, heat=heat, on_round=report)
    assert state is not None
    stack = settle(problem, state.best(), neat=0)
    return Emblem(to_layers(stack, sheet), sheet, "face", time.perf_counter() - started)


__all__ = [
    "Emblem",
    "Seen",
    "Settings",
    "Spot",
    "draw_emblem",
    "look_at",
    "looks_drawn",
    "make_sheet",
]
