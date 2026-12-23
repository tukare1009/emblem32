"""The last touch: nudge shapes until their joins run on, without nicks, steps or slivers.

The search scores each shape on its own, so two that meet a pixel apart cost it nothing. An
eye sees the step at once. Here the finished picture is judged instead: around every pixel on
a border, how much of a small disc has that pixel's color. On a clean edge it is half, at a
nick or in a sliver much less. Where the drawing itself has a corner nothing is charged.
"""

import math
from typing import Any

import cv2
import numpy as np
from numba import njit, prange

from .compose import Chains, Problem, Stack
from .search import CENTER, MAXN, _cov, _half, energy, untidy

Arr = np.ndarray[Any, Any]
_REACH = 3  # radius of the disc, in pixels of the working size
DISC = np.array(
    [
        (y, x)
        for y in range(-_REACH, _REACH + 1)
        for x in range(-_REACH, _REACH + 1)
        if y * y + x * x <= _REACH * _REACH + 2
    ],
    np.int64,
)


@njit(cache=True)
def nicks(can, spare, disc, out):
    """Total sharpness of the borders in a picture of color indices, beyond what is spared."""
    res, total, need = can.shape[0], 0.0, 0.5 * len(disc)
    for y in range(res):
        for x in range(res):
            c = can[y, x]
            out[y, x] = 0.0
            if not (
                (x > 0 and can[y, x - 1] != c)
                or (x < res - 1 and can[y, x + 1] != c)
                or (y > 0 and can[y - 1, x] != c)
                or (y < res - 1 and can[y + 1, x] != c)
            ):
                continue
            same = 0
            for k in range(len(disc)):
                v, u = y + disc[k, 0], x + disc[k, 1]
                if not (0 <= v < res and 0 <= u < res) or can[v, u] == c:
                    same += 1
            sharp = (need - same) / len(disc) - spare[y, x]
            if sharp > 0:
                out[y, x] = sharp
                total += sharp
    return total


@njit(cache=True)
def _walk(seed, moves, heat, weight, neat, n, S, T, C, M, spare, disc, task):
    """Anneal small steps on the grid a player can see. Returns the best cost."""
    np.random.seed(seed)
    res, axis = task.res, task.axis
    lo = math.ceil(task.least / 0.005 - 1e-9) * 0.005
    cov = np.zeros((MAXN, res, res), np.uint8)
    old = np.zeros((res, res), np.uint8)
    tmp = np.zeros((res, res), np.uint8)
    can = np.zeros((res, res), np.int64)
    own = np.zeros((res, res), np.int64)
    out = np.zeros((res, res))
    for i in range(1, n):
        _cov(cov[i], tmp, S[i], T[i], M[i], task)
    e = energy(n, S, T, C, M, cov, can, own, task) + weight * nicks(can, spare, disc, out)
    awkward = 0.0
    for i in range(1, n):
        awkward += untidy(T[i])
    e += neat * awkward
    best, bT = e, T.copy()
    p = np.empty(6)
    dg = math.pi / 180
    for k in range(moves):
        temp = heat * (1 - k / moves) ** 2 + 1e-9
        i = 1 + int(np.random.random() * (n - 1))
        p[:] = T[i]
        r = np.random.random()
        sx, sy = np.random.random() < 0.5, np.random.random() < 0.5
        step = 1 + int(np.random.exponential(0.7))
        if r < 0.35:  # move
            p[0] = round(p[0] * 100 + (step if sx else -step) * (np.random.random() < 0.6)) / 100
            p[1] = round(p[1] * 100 + (step if sy else -step) * (np.random.random() < 0.6)) / 100
        elif r < 0.75:  # stretch, half of the time holding one side where it is
            a = 2 if np.random.random() < 0.5 else 3
            was = p[a]
            p[a] = min(
                _half(was + (step if sx else -step) * (0.01 if was > 0.1 else 0.005), lo), 1.2
            )
            if np.random.random() < 0.5:
                d = (p[a] - was) * (1 if sy else -1)
                t = p[4] if a == 2 else p[4] + math.pi / 2
                p[0] = round((p[0] + d * math.cos(t)) * 100) / 100
                p[1] = round((p[1] + d * math.sin(t)) * 100) / 100
        elif r < 0.9:  # turn
            p[4] = (round(p[4] / dg) + (step if sx else -step)) % 360 * dg
        else:  # straighten
            to = (90, 45, 15, 5)[int(np.random.random() * 4)] * dg
            p[4] = round(p[4] / to) * to % (2 * math.pi)
        if M[i] == CENTER:
            p[0], p[4] = axis, T[i, 4]
        if (p == T[i]).all():
            continue
        old[:] = cov[i]
        was_ = T[i].copy()
        T[i] = p
        _cov(cov[i], tmp, S[i], T[i], M[i], task)
        v = energy(n, S, T, C, M, cov, can, own, task) + weight * nicks(can, spare, disc, out)
        now = awkward - untidy(was_) + untidy(p)
        v += neat * now
        if v < e or np.random.random() < math.exp(-(v - e) / temp):
            e, awkward = v, now
            if e < best - 1e-9:
                best = e
                bT[:] = T
        else:
            T[i] = was_
            cov[i] = old
    T[:] = bT
    return best


@njit(parallel=True, nogil=True, cache=True)
def _walks(seeds, moves, heat, weight, neat, n, S, Ts, C, M, cost, spare, disc, task):
    for i in prange(len(seeds)):
        cost[i] = _walk(seeds[i], moves, heat, weight, neat, n, S, Ts[i], C, M, spare, disc, task)


def spared(labels: Arr) -> Arr:
    """How sharp the drawing's own borders are, spread a little: that much is free."""
    out = np.zeros(labels.shape)
    nicks(labels, np.zeros(labels.shape), DISC, out)
    return np.asarray(cv2.dilate(out, np.ones((7, 7), np.uint8)), np.float64)


def smooth(
    problem: Problem,
    stack: Stack,
    seed: int = 0,
    moves: int = 3000,
    weight: float = 12.0,
    neat: float = 0.5,
) -> Stack:
    """The same shapes, joined better. The stack should be settled on the grid already."""
    n, width = len(stack.shape), 8
    if n < 2:
        return stack
    one = Chains.start(problem, 1)
    one.n[0] = n
    one.shape[0, :n], one.pose[0, :n] = stack.shape, np.array(stack.pose)
    one.color[0, :n], one.mode[0, :n] = stack.color, stack.mode
    poses, cost = np.repeat(one.pose, width, 0), np.zeros(width)
    unit = problem.res / 192
    _walks(
        np.arange(width) * 7919 + seed,
        moves,
        0.3 * problem.task.layer,
        weight * unit,
        neat * problem.task.layer,
        n,
        one.shape[0],
        poses,
        one.color[0],
        one.mode[0],
        cost,
        spared(problem.labels),
        DISC,
        problem.task,
    )
    one.pose[0] = poses[int(np.argmin(cost))]
    return one.stack(0)


__all__ = ["nicks", "smooth", "spared"]
