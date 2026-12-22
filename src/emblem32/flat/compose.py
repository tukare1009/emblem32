"""Turn a sheet into a stack of layers: set the problem up, search, and tidy the result."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..shapes import SHAPE_IDS
from . import search
from .color import distance, oklab
from .outline import NXT, POOL, PTS, START, coverage
from .search import CENTER, FREE, PAIR
from .sheet import Sheet, fill, ground_parts, regions_of

Arr = np.ndarray[Any, Any]

# Building blocks cost nothing extra; pictures of a thing must earn their place.
PLAIN = {
    "full-circle",
    "square-full",
    "rectangle-medium",
    "half-circle",
    "triangle-wide",
    "pyramid",
    "tube",
    "half-tube",
    "round-square",
    "lamp-shade",
    "monolith",
    "diamond",
    "circle-02",
}
FIGURATIVE = {
    "heart",
    "asterisk-full",
    "ice-star",
    "ninja-star",
    "shuriken",
    "kiss",
    "pillow",
    "half-mustache",
    "bone",
    "tongue",
}
_REFERENCE = 192  # costs are quoted in pixels of a canvas this wide


@dataclass(frozen=True)
class Look:
    """What a good emblem costs. Areas and lengths are in pixels of a 192 px canvas."""

    layers: int = 32
    layer: float = 18.0  # a layer must fix at least this much
    edge: float = 2.0  # a seen edge where the drawing has none
    turn: float = 0.5  # a seen edge that runs across the drawing's
    outline: float = 1.6  # extra weight along the subject's outline
    detail: float = 0.5  # how strongly small regions are favored
    least: float = 0.01  # smallest half size of a layer, in canvas widths


@dataclass
class Stack:
    """Layers from the ground up. `mode` says whether a layer is drawn once or mirrored."""

    shape: list[int] = field(default_factory=list)
    pose: list[Arr] = field(default_factory=list)
    color: list[int] = field(default_factory=list)
    mode: list[int] = field(default_factory=list)

    def expand(self, axis: float | None) -> "Stack":
        """The same picture with every mirrored pair written out as two layers."""
        out = Stack()
        for s, t, c, m in zip(self.shape, self.pose, self.color, self.mode, strict=True):
            for v in (t, mirrored(t, axis)) if m == PAIR and axis is not None else (t,):
                out.shape.append(s)
                out.pose.append(v)
                out.color.append(c)
                out.mode.append(FREE)
        return out


def mirrored(pose: Arr, axis: float) -> Arr:
    x, y, w, h, angle, flip = pose
    return np.array([2 * axis - x, y, w, h, -angle, 1 - flip])


def _self_mirrored() -> Arr:
    """(shape, quarter turn) pairs that look the same in a mirror."""
    out = []
    for s in POOL:
        m = coverage(int(s), np.array([0.5, 0.5, 0.48, 0.48, 0.0, 0.0]), 160)
        for axis, turns in ((1, (0, 2)), (0, (1, 3))):
            f = np.flip(m, axis)
            if (m & f).sum() / (m | f).sum() > 0.955:
                out += [(int(s), q) for q in turns]
    return np.array(out, np.int64)


SELVES = _self_mirrored()


class Problem:
    """A sheet at one working size, with everything the search needs precomputed."""

    def __init__(self, sheet: Sheet, look: Look | None = None, res: int = 128) -> None:
        self.look = look or Look()
        self.sheet, self.res = sheet, res
        k = len(sheet.palette)
        share = [
            cv2.resize(
                (sheet.labels == c).astype(np.float32), (res, res), None, 0, 0, cv2.INTER_AREA
            )
            for c in range(k)
        ]
        self.labels: Arr = np.stack(share).argmax(0).astype(np.int64)
        self.regions: Arr = regions_of(self.labels).astype(np.int64)
        self.task = self._task()

    def _task(self) -> search.Task:
        look, res, L, reg = self.look, self.res, self.labels, self.regions
        k = len(self.sheet.palette)
        lab = oklab(self.sheet.palette)
        d = distance(lab[:, None], lab[None])
        # Any wrong color is wrong; a very different one is about twice as wrong.
        step = np.where(d > 1e-6, 0.45 + 0.55 * np.minimum(d / 0.4, 1), 0.0)

        area = (np.bincount(reg.ravel()) / res**2)[reg]
        weight = np.clip((0.04 / area) ** look.detail, 0.6, 7.0)
        self.ground = self._ground()
        ground = self.ground[reg]
        weight[ground] = np.maximum(weight[ground], 1.3)

        edge = np.zeros((res, res), np.uint8)
        edge[:, 1:] |= L[:, 1:] != L[:, :-1]
        edge[1:] |= L[1:] != L[:-1]
        away = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
        # Being a pixel out along an edge matters less than a hole in the middle,
        # except along the subject's own outline.
        soft = np.clip(np.sqrt(area * res**2 / math.pi) * 0.35, 1.0, 0.03 * res)
        rim = cv2.morphologyEx(
            ground.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
        )
        near = cv2.distanceTransform(1 - rim, cv2.DIST_L2, 5) < 0.03 * res
        soft = np.where(near, np.minimum(soft, 0.008 * res), soft)
        weight = np.where(near, weight * look.outline, weight)
        weight *= 0.35 + 0.65 * np.minimum(away / np.maximum(soft, 0.5), 1)
        if self.sheet.focus is not None:
            weight *= cv2.resize(self.sheet.focus.astype(np.float32), (res, res))

        u = res / _REFERENCE
        calm = np.minimum(np.maximum(away - 1.2 * u, 0) / (0.02 * res), 1.0)
        prior = [0.0 if s in PLAIN else 26.0 if s in FIGURATIVE else 7.0 for s in SHAPE_IDS]
        blobs, colors, at, of = self._blobs()
        return search.Task(
            wrong=np.stack([weight * step[c][L] for c in range(k)]).astype(np.float64),
            step=step,
            labels=L,
            regions=reg,
            calm=calm.astype(np.float64),
            normal=self._normals(edge, k),
            res=res,
            layer=look.layer * u * u,
            prior=np.array(prior) * u * u,
            edge=look.edge * u,
            turn=look.turn * u,
            least=look.least,
            layers=look.layers,
            free=0.35 if self.sheet.lopsided else 0.0,
            axis=-1.0 if self.sheet.axis is None else float(self.sheet.axis),
            pool=POOL,
            selves=SELVES,
            blobs=blobs,
            blob_colors=colors,
            blob_at=at,
            blob_of=of,
            points=PTS,
            next=NXT,
            start=START,
        )

    def _ground(self) -> Arr:
        if self.sheet.ground is None:
            return ground_parts(self.regions)
        small = cv2.resize(
            self.sheet.ground.astype(np.float32), (self.res, self.res), None, 0, 0, cv2.INTER_AREA
        )
        r = self.regions.ravel()
        out: Arr = np.bincount(r, (small > 0.5).ravel()) / np.bincount(r) > 0.5
        return out

    def _normals(self, edge: Arr, k: int) -> Arr:
        """Direction across the nearest drawn edge, at every pixel."""
        res = self.res
        xx = xy = yy = np.zeros((res, res), np.float32)
        for c in range(k):
            soft = cv2.GaussianBlur((self.labels == c).astype(np.float32), (0, 0), 1.6 * res / 192)
            gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
            xx, xy, yy = xx + gx * gx, xy + gx * gy, yy + gy * gy
        angle = 0.5 * np.arctan2(2 * xy, xx - yy)
        index = np.arange(res * res).reshape(res, res)
        near = fill(index, edge > 0) if edge.any() else index
        flat = np.stack([np.cos(angle), np.sin(angle)]).reshape(2, -1)
        out: Arr = flat[:, near].astype(np.float64)
        return out

    def _blobs(self) -> tuple[Arr, Arr, Arr, Arr]:
        """Regions, and unions of regions a lower layer could run beneath."""
        reg, L, res = self.regions, self.labels, self.res
        n = int(reg.max()) + 1
        touch: list[set[int]] = [set() for _ in range(n)]
        for a, b in ((reg[:, :-1], reg[:, 1:]), (reg[:-1], reg[1:])):
            m = a != b
            for u, v in set(zip(a[m].tolist(), b[m].tolist(), strict=True)):
                touch[u].add(v)
                touch[v].add(u)
        color = np.zeros(n, np.int64)
        color[reg.ravel()] = L.ravel()
        inner = [i for i in range(n) if not self.ground[i]] or list(range(n))
        inside = set(inner)
        sets = {frozenset([i]) for i in range(n)}
        for i in inner:
            near = touch[i] & inside
            for j in near:
                sets.add(frozenset([i, j]))
                sets |= {frozenset([i, j, h]) for h in touch[j] & inside - {i}}
            sets.add(frozenset([i, *near]))
            sets.add(frozenset([i, *(j for j in inner if touch[j] <= {i})]))
        sets.add(frozenset(inner))
        rows: list[list[float]] = []
        colors: list[list[int]] = []
        member: list[list[int]] = [[] for _ in range(n)]
        for group in sorted(sets, key=sorted):
            yy, xx = np.nonzero(np.isin(reg, list(group)))
            if len(xx) < 6:
                continue
            x, y = (xx + 0.5) / res, (yy + 0.5) / res
            mx, my, tiny = x.mean(), y.mean(), 0.1 / res**2
            box = [xx.min() / res, (xx.max() + 1) / res, yy.min() / res, (yy.max() + 1) / res]
            spread = [x.var() + tiny, ((x - mx) * (y - my)).mean(), y.var() + tiny]
            rows.append([*box, mx, my, *spread])
            by_size = sorted(group, key=lambda i: (-(reg == i).sum(), i))
            colors.append(([int(color[i]) for i in by_size] * 3)[:3])
            for i in group:
                member[i].append(len(rows) - 1)
        at = np.r_[0, np.cumsum([len(m) for m in member])].astype(np.int64)
        of = np.array([i for m in member for i in m], np.int64)
        return np.array(rows, np.float64), np.array(colors, np.int64), at, of


@dataclass
class Chains:
    """The state of all chains, so a search can go on at another working size."""

    n: Arr
    shape: Arr
    pose: Arr
    color: Arr
    mode: Arr
    cost: Arr

    @classmethod
    def start(cls, problem: Problem, width: int) -> "Chains":
        size = (width, search.MAXN)
        L = problem.labels
        rim = np.r_[L[0], L[-1], L[:, 0], L[:, -1]]
        out = cls(
            np.ones(width, np.int64),
            np.zeros(size, np.int64),
            np.zeros((*size, 6)),
            np.zeros(size, np.int64),
            np.zeros(size, np.int64),
            np.zeros(width),
        )
        out.shape[:, 0] = SHAPE_IDS.index("square-full")
        out.pose[:, 0] = [0.5, 0.5, 0.52, 0.52, 0, 0]  # past the edge: its corners are round
        out.color[:, 0] = np.bincount(rim).argmax()
        return out

    def stack(self, i: int) -> Stack:
        n = int(self.n[i])
        return Stack(
            [int(v) for v in self.shape[i, :n]],
            [v.copy() for v in self.pose[i, :n]],
            [int(v) for v in self.color[i, :n]],
            [int(v) for v in self.mode[i, :n]],
        )

    def best(self) -> Stack:
        return self.stack(int(np.argmin(self.cost)))

    def copy_over(self, source: int, target: int) -> None:
        for a in (self.n, self.shape, self.pose, self.color, self.mode, self.cost):
            a[target] = a[source]


def improve(
    problem: Problem,
    chains: Chains,
    *,
    seed: int,
    rounds: int,
    moves: int,
    heat: float = 1.0,
    on_round: Callable[[int, Chains], None] = lambda number, chains: None,
) -> None:
    """Anneal all chains in place. After each round the weaker half restarts from the stronger."""
    width = len(chains.n)
    layer = problem.task.layer
    for r in range(rounds):
        hot = layer * heat * 0.03 ** (r / max(rounds - 1, 1))
        cold = layer * heat * 0.03 ** min(1, r / max(rounds - 1, 1) + 1 / rounds)
        search.chains(
            np.arange(width) * 9973 + seed * 100003 + r * 77,
            moves,
            hot,
            cold,
            chains.n,
            chains.shape,
            chains.pose,
            chains.color,
            chains.mode,
            chains.cost,
            problem.task,
        )
        on_round(r, chains)
        if r < rounds - 1:
            order = np.argsort(chains.cost, kind="stable")
            for i in range(width // 2):
                chains.copy_over(order[i // 2 if r > 1 else i], order[width - 1 - i])


def settle(problem: Problem, stack: Stack, neat: float = 0.5, passes: int = 6) -> Stack:
    """Move every layer onto what a player can see and set: tenths of a grid cell, whole
    degrees, and tidy angles where they cost little."""
    one = Chains.start(problem, 1)
    n = len(stack.shape)
    one.n[0] = n
    one.shape[0, :n], one.pose[0, :n] = stack.shape, np.array(stack.pose)
    one.color[0, :n], one.mode[0, :n] = stack.color, stack.mode
    search.settle(
        n,
        one.shape[0],
        one.pose[0],
        one.color[0],
        one.mode[0],
        neat * problem.task.layer,
        passes,
        problem.task,
    )
    return one.stack(0)


__all__ = [
    "CENTER",
    "FREE",
    "PAIR",
    "POOL",
    "Chains",
    "Look",
    "Problem",
    "Stack",
    "improve",
    "settle",
]
