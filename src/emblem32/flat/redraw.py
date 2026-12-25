"""Draw one part of a finished emblem again and hold the rest still.

Inside the spot the goal is the flat drawing, as in a build. Outside it the goal is the emblem
as it is, changes made by hand included, so the search has nothing to gain there.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..layers import Layer
from ..shapes import LETTER_IDS, SHAPE_IDS
from .build import Spot, to_layers
from .compose import CENTER, FREE, PAIR, Chains, Look, Problem, Stack, improve, mirrored, settle
from .draw import render
from .outline import coverage
from .sheet import Arr, Sheet
from .smooth import smooth

_CHAINS = 16
_HEAT = 0.25  # enough to change a part, too little to lose the rest
_WEIGHT = 5.0  # of the spot, against 1 outside
_ON_AXIS = 0.05  # a spot this near the middle line is drawn with matching halves
_LAST = 3000  # steps of the last touch, see smooth.py
_LARGE = 0.05  # of the canvas: no color with so much of it is lost by accident


def _paint(layers: list[Layer], sheet: Sheet) -> tuple[Arr, list[int]]:
    """The sheet's palette with any other colors of the layers added, and each layer's place."""
    palette = [np.asarray(c, float) for c in sheet.palette]
    at = []
    for v in layers:
        color = np.asarray(v.color, float)
        gap = [float(np.abs(color - c).max()) for c in palette]
        if min(gap) >= 1:
            palette.append(color)
            gap.append(0.0)
        at.append(int(np.argmin(gap)))
    return np.array(palette), at


def _shown(layers: list[Layer], palette: Arr, size: int) -> Arr:
    """Which color of the palette is seen at every pixel."""
    seen = render(layers, size, 1).astype(np.float32)
    gap = ((seen[:, :, None] - palette[None, None].astype(np.float32)) ** 2).sum(-1)
    out: Arr = gap.argmin(-1).astype(np.uint8)
    return out


def _repainted(plan: Arr, now: Arr, used: set[int], own: int) -> Arr:
    """The plan in the emblem's colors, as far as they can be told.

    A color of the plan that no layer has was changed by hand if a new color lies where it
    should be, or if it is missing from a large area. Missing from a small one, it is a part
    that was lost. Two colors that were swapped are not noticed.
    """
    out = plan.copy()
    for c in np.unique(plan):
        if int(c) in used:
            continue
        count = np.bincount(now[plan == c])
        most = int(count.argmax())
        changed = most >= own or count.sum() > _LARGE * plan.size
        if changed and 2 * count[most] > count.sum():
            out[plan == c] = most
    return out


def _alike(shape: int, one: Arr, two: Arr) -> float:
    a, b = coverage(shape, one, 256) > 0, coverage(shape, two, 256) > 0
    return float((a & b).sum()) / (int((a | b).sum()) or 1)


def _stacked(layers: list[Layer], colors: list[int], sheet: Sheet) -> Stack:
    """The layers as the search holds them. With an axis, two that mirror each other become one
    pair, unless bringing them together in the stack would show."""
    shapes = [SHAPE_IDS.index(v.shape) for v in layers]
    poses = [_pose(v) for v in layers]
    plain = Stack(shapes, poses, colors, [FREE] * len(layers))
    axis = sheet.axis
    if axis is None:
        return plain
    out = Stack(shapes[:1], poses[:1], colors[:1], [FREE])
    taken: set[int] = set()
    for i in range(1, len(layers)):
        if i in taken:
            continue
        shape, pose, other = shapes[i], poses[i], mirrored(poses[i], axis)
        mode = FREE
        if abs(pose[0] - axis) < 0.006 and _alike(shape, pose, other) > 0.96:
            pose, mode = np.array([axis, *pose[1:]]), CENTER
        else:
            for j in range(i + 1, len(layers)):
                same = j not in taken and shapes[j] == shape and colors[j] == colors[i]
                if same and _alike(shape, other, poses[j]) > 0.95:
                    taken.add(j)
                    mode = PAIR
                    break
        out.shape.append(shape)
        out.pose.append(pose)
        out.color.append(colors[i])
        out.mode.append(mode)
    changed = render(to_layers(out, sheet), 256, 1) != render(layers, 256, 1)
    return out if changed.any(-1).mean() < 0.004 else plain


def _pose(v: Layer) -> Arr:
    return np.array([v.cx, v.cy, v.sx, v.sy, v.theta, float(v.flip)])


def has_ground(layers: list[Layer]) -> bool:
    """Whether the bottom layer fills the square, as the search takes for granted."""
    return bool(coverage(SHAPE_IDS.index(layers[0].shape), _pose(layers[0]), 64).all())


def _lights(layers: list[Layer], sheet: Sheet) -> int:
    """How many layers on top are finishing touches, such as the light in an eye.

    They are not in the flat drawing and may be smaller than the search allows, so it would
    drop them or make them larger. It has no letters either. All these are set aside and put back.
    """
    n = 0
    for v in layers[:0:-1]:
        known = v.shape in LETTER_IDS or any(
            np.abs(_pose(v)[:4] - pose[:4]).max() < 0.002 for pose, _ in sheet.touches
        )
        if not known and min(v.sx, v.sy) >= Look().least:
            break
        n += 1
    return n


def _unwritten(sheet: Sheet) -> Sheet:
    """The flat drawing without its letters, which are never drawn again."""
    if sheet.under is None:
        return sheet
    labels = sheet.labels.copy()
    for shape, pose, _ in sheet.marks:
        if SHAPE_IDS[shape] in LETTER_IDS:
            seen = coverage(shape, pose, len(labels)) > 0
            labels[seen] = sheet.under[seen]
    return replace(sheet, labels=labels)


def redraw(
    layers: list[Layer],
    sheet: Sheet,
    spot: Spot,
    *,
    most: int = 32,
    seed: int = 0,
    rounds: int = 6,
    moves: int = 60,
    res: int = 256,
    on_step: Callable[[float, list[Layer]], None] = lambda done, layers: None,
) -> list[Layer]:
    """The emblem with the part at `spot` drawn again, after `sheet`, its flat drawing."""
    if not has_ground(layers):
        raise ValueError("the bottom layer must fill the whole square to redraw a part")
    most = max(most, len(layers))
    last = len(layers) - _lights(layers, sheet)
    layers, lights = layers[:last], layers[last:]
    if any(v.shape in LETTER_IDS for v in layers):
        raise ValueError("a letter lies under another shape; move it to the top to redraw a part")
    sheet = _unwritten(sheet)
    size = len(sheet.labels)
    y, x = (np.mgrid[:size, :size] + 0.5) / size
    inside = np.hypot(x - spot.x, y - spot.y) < spot.radius
    palette, colors = _paint(layers, sheet)
    now = _shown(layers, palette, size)
    plan = _repainted(sheet.labels, now, set(colors), len(sheet.palette))
    middle = sheet.axis is not None and abs(spot.x - sheet.axis) < _ON_AXIS
    goal = replace(
        sheet,
        labels=np.where(inside, plan, now).astype(np.uint8),
        palette=palette,
        focus=np.where(inside, _WEIGHT, 1.0).astype(np.float32),
        axis=sheet.axis if middle else None,
        marks=(),
        under=None,
        touches=(),
    )
    problem = Problem(goal, Look(layers=most - len(lights)), res)
    stack = _stacked(layers, colors, goal)
    n = len(stack.shape)
    state = Chains.start(problem, _CHAINS)
    state.n[:] = n
    state.shape[:, :n], state.pose[:, :n] = stack.shape, np.array(stack.pose)
    state.color[:, :n], state.mode[:, :n] = stack.color, stack.mode
    improve(
        problem,
        state,
        seed=seed + 31,
        rounds=rounds,
        moves=moves,
        heat=_HEAT,
        on_round=lambda r, c: on_step(0.85 * (r + 1) / rounds, to_layers(c.best(), goal) + lights),
    )
    best = smooth(problem, settle(problem, state.best()), seed, moves=_LAST)
    out = to_layers(best, goal) + lights
    on_step(1.0, out)  # whoever asked to stop in the meantime is heard here
    return out


__all__ = ["has_ground", "redraw"]
