"""Picture in, emblem out."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache

import cv2
import numpy as np
from PIL import Image

from ..layers import Layer
from ..shapes import SHAPE_IDS
from .budget import MARKED, fit_budget
from .compose import Chains, Look, Problem, Stack, improve, settle
from .draw import render
from .mirror import center, even_out
from .outline import coverage
from .photo import photo_sheet
from .sheet import SIZE, Arr, Sheet, drawn_sheet
from .subject import Box, find_subject

FULL, QUICK = "full", "quick"
_EFFORT = {  # chains, coarse rounds, coarse moves, fine moves, fine working size
    QUICK: (8, 5, 40, 0, 0),
    FULL: (16, 10, 160, 60, 256),
    "warm": (2, 1, 2, 2, 64),  # see warm_up
}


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
    colors: int = 0  # most colors, or 0 to choose: 8 for drawn art, 5 for photographs
    detail: float = 0.5  # 0 is boldest, 1 keeps the most
    kind: str = "auto"  # "drawing", "photo" or "scene" (a photograph or painting used whole)
    mirror: bool | None = None  # make both halves match; None decides by looking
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
        if self.kind not in ("auto", "drawing", "photo", "scene"):
            raise ValueError("kind must be auto, drawing, photo or scene")
        if self.box is not None:
            if self.kind in ("drawing", "scene"):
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


def make_sheet(image: Arr, settings: Settings) -> tuple[Sheet, str]:
    """The flat drawing an emblem is built from, and what kind of picture it was taken for."""
    kind, subject = settings.kind, None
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
    if subject is not None:
        budget = room * (14 + 20 * settings.detail)
        tones = settings.colors - 1 if settings.colors else 4
        sheet = photo_sheet(
            image,
            subject,
            tones=tones,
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
    return center(sheet), kind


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


def to_layers(stack: Stack, sheet: Sheet) -> list[Layer]:
    out = []
    flat = stack.expand(sheet.axis)
    for shape, pose, color in zip(flat.shape, flat.pose, flat.color, strict=True):
        x, y, w, h, angle, flip = (float(v) for v in simplest(shape, pose))
        r, g, b = (float(c) for c in sheet.palette[color])
        out.append(
            Layer(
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
        )
    return without_idle(out)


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
    sheet, kind = make_sheet(pixels, settings)
    look = Look(layers=settings.layers)
    chains, rounds, moves, fine_moves, fine = _EFFORT[settings.effort]
    fine_rounds = 3 if fine_moves else 0
    # A move on the fine grid takes about four times as long.
    work = rounds * moves + fine_rounds * fine_moves * 4

    problem = Problem(sheet, look, 128)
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
        problem = Problem(sheet, look, fine)
        before = rounds * moves
        improve(
            problem,
            state,
            seed=settings.seed + 5,
            rounds=fine_rounds,
            moves=fine_moves,
            heat=0.12,
            on_round=lambda r, c: on_step(
                (before + (r + 1) * fine_moves * 4) / work, to_layers(c.best(), sheet)
            ),
        )
    stack = settle(problem, state.best())
    return Emblem(to_layers(stack, sheet), sheet, kind, time.perf_counter() - started)


__all__ = ["Emblem", "Settings", "Spot", "draw_emblem", "looks_drawn", "make_sheet"]
