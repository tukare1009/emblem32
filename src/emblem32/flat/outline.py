"""Score a shape by walking its outline.

Layers are opaque and the palette is fixed, so every pixel has a fixed gain for being
painted a given color. A shape's score is the sum of that gain over its inside, which by
the discrete Green's theorem is a signed sum of row prefix sums at the points where its
outline crosses each pixel row. The inside is never visited.
"""

import json
import math
from importlib.resources import files
from typing import Any

import cv2
import numpy as np
from numba import njit

from ..shapes import SHAPE_IDS, SHAPES

# Shapes that never read as a clean part of something else.
UNUSED = {
    "scribble",
    "tent",
    "biohazard",
    "half-long-hair",
    "half-short-hair",
    "paint-splash",
}
POOL = np.array([i for i, s in enumerate(SHAPE_IDS) if s not in UNUSED], np.int64)

Arr = np.ndarray[Any, Any]


def simplify(points: Arr, half: Arr, tolerance: float = 0.42) -> Arr:
    """Undo the one-unit staircase the outlines were traced with.

    Corners are found on a coarse polygon and kept; between them the outline is
    resampled and smoothed, then thinned to what a 512 px picture can show.
    """
    p = points * half  # back to traced units, a couple of hundred across
    n = len(p)
    if n < 9:
        return np.asarray(p / half)
    seg = np.hypot(*(np.roll(p, -1, 0) - p).T)
    s = np.r_[0, np.cumsum(seg)]
    total = s[-1]
    m = max(int(total / 1.0), 24)
    u = np.linspace(0, total, m, endpoint=False)
    q = np.stack([np.interp(u, s, np.r_[p[:, k], p[0, k]]) for k in (0, 1)], 1)
    w = 9  # look this many units either way to judge a corner
    a, b = q - np.roll(q, w, 0), np.roll(q, -w, 0) - q
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    corner = [
        i
        for i in range(m)
        if turn[i] > 0.62 and turn[i] >= max(turn[(i + k) % m] for k in range(-w, w + 1)) - 1e-12
    ]
    corner = [c for k, c in enumerate(corner) if k == 0 or c - corner[k - 1] > 3]
    kern = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2)
    kern /= kern.sum()
    if len(corner) < 2:
        r = np.stack(
            [np.convolve(np.r_[q[-12:, k], q[:, k], q[:12, k]], kern, "valid") for k in (0, 1)], 1
        )
        runs = [r]
    else:
        runs = []
        for c, d in zip(corner, [*corner[1:], corner[0] + m], strict=True):
            r = q[np.arange(c, d + 1) % m]
            if len(r) > 6:
                # Reflect through the ends so corners stay where they are.
                e = min(12, len(r) - 1)
                ext = np.r_[2 * r[0] - r[e:0:-1], r, 2 * r[-1] - r[-2 : -e - 2 : -1]]
                k2 = kern[12 - e : 13 + e] / kern[12 - e : 13 + e].sum()
                r = np.stack([np.convolve(ext[:, k], k2, "valid") for k in (0, 1)], 1)
            runs.append(r[:-1])
    r = np.concatenate(runs)
    f = (
        cv2.approxPolyDP(
            (r * 64).round().astype(np.int32).reshape(-1, 1, 2), tolerance * 64, True
        ).reshape(-1, 2)
        / 64.0
    )
    return np.asarray(f / half)


def _area(p: Arr) -> float:
    q = np.roll(p, -1, 0)
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)


def half_sizes() -> dict[str, Arr]:
    raw = json.loads((files("emblem32") / "data" / "shapes.json").read_text(encoding="utf-8"))
    return {
        k: np.array([(v["bounds"][2] - v["bounds"][0]) / 2, (v["bounds"][3] - v["bounds"][1]) / 2])
        for k, v in raw.items()
    }


def _pack() -> tuple[Arr, Arr, Arr]:
    pts: list[Arr] = []
    nxt: list[int] = []
    start = [0]
    halves = half_sizes()
    for sid in SHAPE_IDS:
        base = start[-1]
        n = 0
        if sid not in UNUSED:
            for sub, filled in SHAPES[sid].subpaths:
                p = simplify(np.array(sub, float), halves[sid])
                ar = _area(p)
                if (ar > 0) != filled:
                    p = p[::-1]
                m = len(p)
                pts.append(p)
                nxt += [base + n + (j + 1) % m for j in range(m)]
                n += m
        start.append(base + n)
    return (
        np.concatenate(pts).astype(np.float64),
        np.array(nxt, np.int64),
        np.array(start, np.int64),
    )


PTS, NXT, START = _pack()


@njit(cache=True, fastmath=True)
def walk(prefix, edge, V, sh, p, task):
    """Gain of painting shape `sh` at pose p = (cx, cy, half width, half height, angle, flip)."""
    F, res, edge_w, dir_w = task.normal, task.res, task.edge, task.turn
    PTS, NXT, START = task.points, task.next, task.start
    cx, cy, sx, sy, th, fl = p[0] * res, p[1] * res, p[2] * res, p[3] * res, p[4], p[5]
    c, s = math.cos(th), math.sin(th)
    m = -1.0 if fl > 0.5 else 1.0
    total = 0.0
    ecost = 0.0
    a, b = START[sh], START[sh + 1]
    for i in range(a, b):
        j = NXT[i]
        x0, y0 = PTS[i, 0] * sx * m, PTS[i, 1] * sy
        x1, y1 = PTS[j, 0] * sx * m, PTS[j, 1] * sy
        X0, Y0 = cx + x0 * c - y0 * s, cy + x0 * s + y0 * c
        X1, Y1 = cx + x1 * c - y1 * s, cy + x1 * s + y1 * c
        if edge_w > 0:
            L = math.hypot(X1 - X0, Y1 - Y0)
            n = int(L / 1.5) + 1
            st = L / n
            tx, ty = (X1 - X0) / (L + 1e-9), (Y1 - Y0) / (L + 1e-9)
            for q in range(n):
                t = (q + 0.5) / n
                u, v = int(X0 + (X1 - X0) * t), int(Y0 + (Y1 - Y0) * t)
                if 0 <= u < res and 0 <= v < res and V[v, u] > 0:
                    # F is the drawing's edge normal here: crossing it is a kink.
                    d = tx * F[0, v, u] + ty * F[1, v, u]
                    ecost += (edge[v, u] * edge_w + V[v, u] * dir_w * d * d) * st
        if Y0 == Y1:
            continue
        sg = 1.0
        if Y0 > Y1:
            X0, Y0, X1, Y1 = X1, Y1, X0, Y0
            sg = -1.0
        r0, r1 = math.ceil(Y0 - 0.5), math.ceil(Y1 - 0.5)
        r0, r1 = max(r0, 0), min(r1, res)
        if r0 >= r1:
            continue
        k = (X1 - X0) / (Y1 - Y0)
        x = X0 + (r0 + 0.5 - Y0) * k
        for r in range(r0, r1):
            col = int(math.floor(x + 0.5))
            col = 0 if col < 0 else (res if col > res else col)
            total += sg * prefix[r, col]
            x += k
    return total * m - ecost


@njit(cache=True, fastmath=True)
def outline_cost(owner, can, i, c0, sh, p, task):
    """Cost of the parts of layer i's outline that can be seen in the finished picture."""
    K, dt, F, res = task.step, task.calm, task.normal, task.res
    edge_w, dir_w = task.edge, task.turn
    PTS, NXT, START = task.points, task.next, task.start
    cx, cy, sx, sy, th, fl = p[0] * res, p[1] * res, p[2] * res, p[3] * res, p[4], p[5]
    c, s = math.cos(th), math.sin(th)
    m = -1.0 if fl > 0.5 else 1.0
    e = 0.0
    for a in range(START[sh], START[sh + 1]):
        j = NXT[a]
        x0, y0 = PTS[a, 0] * sx * m, PTS[a, 1] * sy
        x1, y1 = PTS[j, 0] * sx * m, PTS[j, 1] * sy
        X0, Y0 = cx + x0 * c - y0 * s, cy + x0 * s + y0 * c
        X1, Y1 = cx + x1 * c - y1 * s, cy + x1 * s + y1 * c
        L = math.hypot(X1 - X0, Y1 - Y0)
        if L < 1e-9:
            continue
        n = int(L / 1.5) + 1
        st = L / n
        tx, ty = (X1 - X0) / L, (Y1 - Y0) / L
        nx, ny = ty * m * 0.8, -tx * m * 0.8  # outward
        for q in range(n):
            t = (q + 0.5) / n
            X, Y = X0 + (X1 - X0) * t, Y0 + (Y1 - Y0) * t
            u, v = int(math.floor(X - nx)), int(math.floor(Y - ny))
            if not (0 <= u < res and 0 <= v < res) or owner[v, u] != i:
                continue
            u, v = int(math.floor(X + nx)), int(math.floor(Y + ny))
            if not (0 <= u < res and 0 <= v < res):
                continue
            k = K[c0, can[v, u]]
            if k > 0:
                d = tx * F[0, v, u] + ty * F[1, v, u]
                e += k * (dt[v, u] * edge_w + dir_w * d * d) * st
    return e


@njit(cache=True)
def cover(out, res, sh, p, PTS, NXT, START):
    """Binary coverage with exactly the convention `walk` integrates."""
    d = np.zeros((res, res + 1), np.int32)
    cx, cy, sx, sy, th, fl = p[0] * res, p[1] * res, p[2] * res, p[3] * res, p[4], p[5]
    c, s = math.cos(th), math.sin(th)
    m = -1.0 if fl > 0.5 else 1.0
    for i in range(START[sh], START[sh + 1]):
        j = NXT[i]
        x0, y0 = PTS[i, 0] * sx * m, PTS[i, 1] * sy
        x1, y1 = PTS[j, 0] * sx * m, PTS[j, 1] * sy
        X0, Y0 = cx + x0 * c - y0 * s, cy + x0 * s + y0 * c
        X1, Y1 = cx + x1 * c - y1 * s, cy + x1 * s + y1 * c
        if Y0 == Y1:
            continue
        sg = 1
        if Y0 > Y1:
            X0, Y0, X1, Y1 = X1, Y1, X0, Y0
            sg = -1
        r0, r1 = max(math.ceil(Y0 - 0.5), 0), min(math.ceil(Y1 - 0.5), res)
        if r0 >= r1:
            continue
        k = (X1 - X0) / (Y1 - Y0)
        x = X0 + (r0 + 0.5 - Y0) * k
        for r in range(r0, r1):
            col = int(math.floor(x + 0.5))
            col = 0 if col < 0 else (res if col > res else col)
            d[r, col] += sg
            x += k
    for r in range(res):
        run = 0
        for q in range(res):
            run += d[r, q]
            out[r, q] = 1 if run != 0 else 0


def coverage(shape: int, pose: Arr, res: int) -> Arr:
    out = np.zeros((res, res), np.uint8)
    cover(out, res, shape, np.asarray(pose, np.float64), PTS, NXT, START)
    return out
