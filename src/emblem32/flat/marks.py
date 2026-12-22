"""Fit single shapes to things that must come out right, such as eyes.

A search over the whole picture weighs an eye against everything else and spends its layers
wherever they pay most, so two eyes never match. Here each mark gets the one shape that covers
it best, and both of a pair get the same one.
"""

import math

import cv2
import numpy as np
from numba import njit, prange

from ..shapes import SHAPE_IDS
from .compose import FIGURATIVE, PLAIN
from .outline import NXT, POOL, PTS, START, cover
from .sheet import Arr

_FRAME = 72  # working width, in pixels, of the square around a mark
# What a shape must be better by to be taken instead of a plain one. Teeth are not a heart.
_ODD = np.array(
    [0.0 if s in PLAIN else 0.12 if s in FIGURATIVE else 0.03 for s in SHAPE_IDS], np.float64
)
_STEP = np.array([0.01, 0.01, 0.005, 0.005])  # what a player can set: tenths of a grid cell


@njit(cache=True)
def _agreement(goal: Arr, shape: int, pose: Arr, out: Arr, pts: Arr, nxt: Arr, start: Arr) -> float:
    """Shared area over joint area."""
    out[:] = 0
    cover(out, goal.shape[0], shape, pose, pts, nxt, start)
    both = one = 0
    flat_goal, flat_out = goal.ravel(), out.ravel()
    for i in range(len(flat_goal)):
        both += flat_goal[i] & flat_out[i]
        one += flat_goal[i] | flat_out[i]
    return both / max(one, 1)


@njit(cache=True, parallel=True)
def _climb(
    goal: Arr, shapes: Arr, starts: Arr, steps: int, pts: Arr, nxt: Arr, start: Arr
) -> tuple[Arr, Arr]:
    """The best pose found for every shape from every start."""
    n, m = len(shapes), len(starts)
    score, poses = np.zeros((n, m)), np.zeros((n, m, 6))
    for job in prange(n * m):
        i, k = job // m, job % m
        np.random.seed(job)
        out = np.zeros(goal.shape, np.uint8)
        pose = starts[k].copy()
        best = _agreement(goal, shapes[i], pose, out, pts, nxt, start)
        for s in range(steps):
            size = 0.14 * (1 - s / steps) + 0.008
            new = pose.copy()
            for a in range(4):
                new[a] += np.random.normal() * size
            new[2], new[3] = max(new[2], 0.02), max(new[3], 0.02)
            if np.random.random() < 0.5:
                new[4] += np.random.normal() * size * 3
            got = _agreement(goal, shapes[i], new, out, pts, nxt, start)
            if got > best:
                best, pose = got, new
        score[i, k], poses[i, k] = best, pose
    return score, poses


def _framed(mask: Arr) -> tuple[Arr, Arr, float]:
    """(the mark in a small square, that square's corner, its width), in canvas widths."""
    ys, xs = np.nonzero(mask)
    size = mask.shape[0]
    middle = np.array([xs.min() + xs.max() + 1, ys.min() + ys.max() + 1]) / 2
    wide = 1.5 * max(np.ptp(xs) + 1, np.ptp(ys) + 1)
    corner = middle - wide / 2
    move = np.array([[wide / _FRAME, 0, corner[0]], [0, wide / _FRAME, corner[1]]])
    small = cv2.warpAffine(
        mask.astype(np.float32),
        move,
        (_FRAME, _FRAME),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    return (small > 0.5).astype(np.uint8), corner / size, wide / size


def _starts(goal: Arr) -> Arr:
    """Lying along the mark, in every quarter turn, plain and flipped."""
    ys, xs = np.nonzero(goal)
    spots = np.stack([xs, ys], -1).astype(np.float32) + 0.5
    (x, y), (w, h), angle = cv2.minAreaRect(spots)
    out = []
    for turn in range(4):
        a, b = (w, h) if turn % 2 == 0 else (h, w)
        for flip in (0.0, 1.0):
            pose = [x, y, a / 2 + 0.5, b / 2 + 0.5]
            out.append([*(v / _FRAME for v in pose), math.radians(angle + 90 * turn), flip])
    return np.array(out)


def _tidy(mask: Arr, shape: int, pose: Arr) -> tuple[float, Arr]:
    """The best nearby pose that can be set by hand."""
    size = 2 * _FRAME
    corner, wide = _framed(mask)[1:]
    move = np.array([[wide / size, 0, corner[0]], [0, wide / size, corner[1]]]) * mask.shape[0]
    big = cv2.warpAffine(
        mask.astype(np.float32), move, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    goal, out = (big > 0.5).astype(np.uint8), np.zeros((size, size), np.uint8)

    def score(p: Arr) -> float:
        inner = np.array([*(p[:2] - corner), *p[2:4], 0, 0]) / wide
        inner[4:] = p[4:]
        return float(_agreement(goal, shape, inner, out, PTS, NXT, START))

    now = pose.copy()
    now[:4] = np.maximum(np.round(now[:4] / _STEP), 2) * _STEP
    now[4] = math.radians(round(math.degrees(now[4])))
    best = score(now)
    for _ in range(12):
        tries = []
        for i in range(5):
            for d in (-1, 1):
                new = now.copy()
                new[i] += d * (_STEP[i] if i < 4 else math.radians(2))
                if min(new[2:4]) >= 0.0099:
                    tries.append((score(new), new))
        got = max(tries, key=lambda v: v[0])
        if got[0] <= best:
            break
        best, now = got
    return best, now


def fit(masks: list[Arr], shapes: Arr = POOL, steps: int = 160) -> tuple[int, list[Arr], float]:
    """(shape, a pose for each mask, how well they agree) for the shape that suits all best."""
    found = []
    for mask in masks:
        goal, corner, wide = _framed(mask)
        score, poses = _climb(goal, shapes, _starts(goal), steps, PTS, NXT, START)
        pick = score.argmax(1)
        rows = np.arange(len(shapes))
        pose = poses[rows, pick]
        pose[:, :4] *= wide
        pose[:, :2] += corner
        found.append((score[rows, pick], pose))
    total = np.sum([s for s, _ in found], 0) - _ODD[shapes] * len(masks)
    best: tuple[float, int, list[Arr]] = (-1.0, 0, [])
    for i in np.argsort(-total)[:6]:  # rounding can change the order
        tidy = [_tidy(m, int(shapes[i]), p[i]) for m, (_, p) in zip(masks, found, strict=True)]
        worth = sum(s - float(_ODD[shapes[i]]) for s, _ in tidy)
        if worth > best[0]:
            best = (worth, int(shapes[i]), [p for _, p in tidy])
    return best[1], best[2], best[0] / len(masks) + float(_ODD[best[1]])


__all__ = ["fit"]
