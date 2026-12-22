"""The search: annealed chains over whole stacks of layers, compiled and run in parallel.

A chain keeps taking a few neighboring layers out and building that part again, at any
depth. Candidates are scored by walking their outlines (see outline.py), about a
microsecond each. Budgets count moves, not seconds, so a seed always gives one emblem.

A stack is five arrays: S shapes, T poses (cx, cy, half width, half height, angle, flip;
lengths in canvas widths), C palette indices, M modes, and its length n. Layer 0 is the
ground and always fills the canvas.
"""

import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit, prange

from .outline import cover, outline_cost, walk

Arr = np.ndarray[Any, Any]

FREE, PAIR, CENTER = 0, 1, 2  # one layer; two layers mirrored about the axis; one on the axis
MAXN = 36
CANDIDATES = 700  # poses scored for each inserted layer


class Task(NamedTuple):
    """Everything that stays fixed during a search."""

    wrong: Arr  # (colors, res, res) cost of showing a color at a pixel
    step: Arr  # (colors, colors) how visible the border between two colors is
    labels: Arr  # (res, res) the drawing
    regions: Arr  # (res, res) its connected regions
    calm: Arr  # (res, res) 0 on the drawing's own edges, rising to 1 away from them
    normal: Arr  # (2, res, res) direction of the nearest drawn edge
    res: int
    layer: float  # cost of a layer
    prior: Arr  # extra cost by shape
    edge: float  # weight of a seen edge where the drawing has none
    turn: float  # weight of a seen edge that runs across the drawing's
    least: float  # smallest half size
    layers: int  # most layers
    free: float  # with an axis, how often to try an unmirrored layer anyway
    axis: float  # x of the mirror axis, or -1
    pool: Arr  # shapes to use
    selves: Arr  # (shape, quarter turn) pairs that are their own mirror image
    blobs: Arr  # bounds and moments of regions and unions of regions
    blob_colors: Arr
    blob_at: Arr  # blobs of region r are blob_of[blob_at[r] : blob_at[r + 1]]
    blob_of: Arr
    points: Arr
    next: Arr
    start: Arr


@njit(cache=True)
def _cov(out, tmp, s, t, m, task):
    res, axis = task.res, task.axis
    cover(out, res, s, t, task.points, task.next, task.start)
    if m == 1:
        q = t.copy()
        q[0], q[4], q[5] = 2 * axis - t[0], -t[4], 1 - t[5]
        cover(tmp, res, s, q, task.points, task.next, task.start)
        for y in range(res):
            for x in range(res):
                out[y, x] |= tmp[y, x]


@njit(cache=True)
def energy(n, S, T, C, M, cov, can, own, task):
    """Cost of a whole stack: wrong color, seen edges, and layers."""
    D, res = task.wrong, task.res
    can[:] = C[0]
    own[:] = 0
    for i in range(1, n):
        ci = C[i]
        for y in range(res):
            for x in range(res):
                if cov[i, y, x]:
                    can[y, x] = ci
                    own[y, x] = i
    e = 0.0
    for y in range(res):
        for x in range(res):
            e += D[can[y, x], y, x]
    for i in range(1, n):
        o = task.layer + task.prior[S[i]] + outline_cost(own, can, i, C[i], S[i], T[i], task)
        e += 2 * o if M[i] == 1 else o
    return e


@njit(cache=True)
def slots(n, M):
    k = 0
    for i in range(n):
        k += 2 if M[i] == 1 else 1
    return k


@njit(cache=True)
def maps(n, at, C, cov, below, vis, P, E, V, task):
    """What each color would gain at each pixel for a layer put in at depth `at`."""
    D, K, dt, res = task.wrong, task.step, task.calm, task.res
    below[:] = C[0]
    vis[:] = 1.0
    for i in range(1, n):
        for y in range(res):
            for x in range(res):
                if cov[i, y, x]:
                    if i < at:
                        below[y, x] = C[i]
                    else:
                        vis[y, x] = 0.0
    for c in range(D.shape[0]):
        for y in range(res):
            run = 0.0
            P[c, y, 0] = 0.0
            for x in range(res):
                b = below[y, x]
                v = vis[y, x]
                run += (D[b, y, x] - D[c, y, x]) * v
                P[c, y, x + 1] = run
                V[c, y, x] = v * K[c, b]
                E[c, y, x] = dt[y, x] * V[c, y, x]


@njit(cache=True)
def climb(P, E, V, s, p, c, m, steps, amp0, task):
    """Improve one pose in place by random steps that shrink. Returns its gain."""
    lo = task.least
    best = walk(P[c], E[c], V[c], s, p, task)
    q = p.copy()
    for k in range(steps):
        amp = amp0 * (1 - k / steps) + 0.03
        q[:] = p
        r = np.random.random()
        size = math.sqrt(q[2] * q[3])
        if r < 0.35 or r > 0.8:
            if m != 2:
                q[0] += np.random.normal() * 0.22 * amp * size
            q[1] += np.random.normal() * 0.22 * amp * size
        if 0.35 <= r < 0.6 or r > 0.8:
            q[2] *= math.exp(np.random.normal() * 0.22 * amp)
            q[3] *= math.exp(np.random.normal() * 0.22 * amp)
        if r >= 0.6 and m != 2:
            q[4] += np.random.normal() * 0.3 * amp
        q[2] = min(max(q[2], lo), 1.2)
        q[3] = min(max(q[3], lo), 1.2)
        v = walk(P[c], E[c], V[c], s, q, task)
        if v > best:
            best = v
            p[:] = q
    return best


@njit(cache=True)
def pose(x0, x1, y0, y1, mx, my, sxx, sxy, syy, res, box, grow, turn, p):
    """Lay a shape over a blob: by moments (tilted) or by bounding box (upright)."""
    if box:
        a, b, th = (x1 - x0) / 2 + grow, (y1 - y0) / 2 + grow, 0.0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    else:
        th = 0.5 * math.atan2(2 * sxy, sxx - syy)
        h = math.hypot((sxx - syy) / 2, sxy)
        a = 1.9 * math.sqrt((sxx + syy) / 2 + h) + grow
        b = 1.9 * math.sqrt(max((sxx + syy) / 2 - h, 0.05)) + grow
        cx, cy = mx, my
    p[0], p[1] = cx / res, cy / res
    p[2], p[3] = (a / res, b / res) if turn % 2 == 0 else (b / res, a / res)
    p[4] = th + turn * math.pi / 2


@njit(cache=True)
def flood(can, L, vis, res, y, x, mark, stack, stamp):
    """Bounds and moments of the wrongly colored patch around a pixel."""
    c = L[y, x]
    top = 1
    stack[0] = y * res + x
    mark[y, x] = stamp
    n = 0
    sx = sy = xx = xy = yy = 0.0
    x0, x1, y0, y1 = res, 0, res, 0
    while top:
        top -= 1
        v = stack[top]
        a, b = v // res, v % res
        n += 1
        fx, fy = b + 0.5, a + 0.5
        sx += fx
        sy += fy
        xx += fx * fx
        xy += fx * fy
        yy += fy * fy
        x0, x1, y0, y1 = min(x0, b), max(x1, b + 1), min(y0, a), max(y1, a + 1)
        for k in range(4):
            i = a + (1 if k == 0 else -1 if k == 1 else 0)
            j = b + (1 if k == 2 else -1 if k == 3 else 0)
            if (
                0 <= i < res
                and 0 <= j < res
                and mark[i, j] != stamp
                and L[i, j] == c
                and can[i, j] != c
                and vis[i, j] > 0
            ):
                mark[i, j] = stamp
                stack[top] = i * res + j
                top += 1
    mx, my = sx / n, sy / n
    return (
        n,
        float(x0),
        float(x1),
        float(y0),
        float(y1),
        mx,
        my,
        xx / n - mx * mx + 0.1,
        xy / n - mx * my,
        yy / n - my * my + 0.1,
    )


@njit(cache=True)
def chain(seed, moves, t0, t1, n, S, T, C, M, task):
    """One annealed walk over stacks. Returns the best stack it saw."""
    D, L, reg, res = task.wrong, task.labels, task.regions, task.res
    pool, selfs, axis, lo = task.pool, task.selves, task.axis, task.least
    lam, prior = task.layer, task.prior
    np.random.seed(seed)
    k = D.shape[0]
    cov = np.zeros((MAXN, res, res), np.uint8)
    tmp = np.zeros((res, res), np.uint8)
    can = np.zeros((res, res), np.int64)
    own = np.zeros((res, res), np.int64)
    below = np.zeros((res, res), np.int64)
    vis = np.ones((res, res))
    P = np.zeros((k, res, res + 1))
    E = np.zeros((k, res, res))
    V = np.zeros((k, res, res))
    mark = np.zeros((res, res), np.int64)
    stack = np.zeros(res * res * 4, np.int64)
    stamp = 0
    for i in range(n):
        _cov(cov[i], tmp, S[i], T[i], M[i], task)
    e = energy(n, S, T, C, M, cov, can, own, task)
    bn, bS, bT, bC, bM, be = n, S.copy(), T.copy(), C.copy(), M.copy(), e
    nS, nT, nC, nM, ncov = S.copy(), T.copy(), C.copy(), M.copy(), cov.copy()
    qv = np.empty(CANDIDATES)
    qs = np.empty(CANDIDATES, np.int64)
    qt = np.empty((CANDIDATES, 6))
    qc = np.empty(CANDIDATES, np.int64)
    qm = np.empty(CANDIDATES, np.int64)
    p = np.empty(6)
    for mv in range(moves):
        temp = t0 * (t1 / t0) ** (mv / max(moves - 1, 1))
        nn = n
        nS[:n], nT[:n], nC[:n], nM[:n] = S[:n], T[:n], C[:n], M[:n]
        ncov[:n] = cov[:n]
        kind = np.random.random()
        inserts = 0
        z = n
        if kind < 0.62 or n < 3:  # rebuild a neighbourhood
            if n > 1 and np.random.random() < 0.9:
                g = min(1 + int(np.random.exponential(1.1)), n - 1, 5)
                i0 = 1 + int(np.random.random() * (n - 1))
                d = np.empty(n - 1)
                for i in range(1, n):
                    d[i - 1] = (abs(T[i, 0] - T[i0, 0]) + abs(T[i, 1] - T[i0, 1])) / (
                        0.1 + T[i, 2] + T[i, 3] + T[i0, 2] + T[i0, 3]
                    ) + 0.25 * np.random.random()
                d[i0 - 1] = -1
                order = np.argsort(d)[:g] + 1
                w = 1
                z = order.min()
                for i in range(1, n):
                    hit = False
                    for o in order:
                        hit |= o == i
                    if not hit:
                        nS[w], nT[w], nC[w], nM[w] = nS[i], nT[i], nC[i], nM[i]
                        ncov[w] = ncov[i]
                        w += 1
                nn = w
                inserts = g + int(np.random.random() * 2.2)
            else:
                inserts = 1 + int(np.random.random() * 2)
        elif kind < 0.72:  # change depth
            i = 1 + int(np.random.random() * (n - 1))
            j = 1 + int(np.random.random() * (n - 1))
            if i == j:
                continue
            s_, t_, c_, m_, v_ = nS[i], nT[i].copy(), nC[i], nM[i], ncov[i].copy()
            step = 1 if j > i else -1
            for a in range(i, j, step):
                nS[a], nT[a], nC[a], nM[a] = nS[a + step], nT[a + step], nC[a + step], nM[a + step]
                ncov[a] = ncov[a + step]
            nS[j], nT[j], nC[j], nM[j] = s_, t_, c_, m_
            ncov[j] = v_
        else:  # refit one layer where it is, sometimes as another shape or color
            i = 1 + int(np.random.random() * (n - 1))
            maps(n, i, nC, _without(ncov, i), below, vis, P, E, V, task)
            best, bs, bc = -1e18, nS[i], nC[i]
            p[:] = nT[i]
            r = np.random.random()
            bt = p.copy()
            if r < 0.45:
                for a in range(len(pool)):
                    if nM[i] == 2:
                        break
                    for turn in range(4):
                        q = p.copy()
                        q[4] += turn * math.pi / 2
                        if turn % 2:
                            q[2], q[3] = p[3], p[2]
                        q[5] = 1.0 if np.random.random() < 0.5 else 0.0
                        v = walk(P[bc], E[bc], V[bc], pool[a], q, task) - prior[pool[a]]
                        v += np.random.random() * lam * 0.5
                        if v > best:
                            best, bs = v, pool[a]
                            bt[:] = q
            elif r < 0.55:
                for c in range(k):
                    v = walk(P[c], E[c], V[c], bs, p, task)
                    if v > best:
                        best, bc = v, c
            climb(P, E, V, bs, bt, bc, nM[i], 110, 0.7, task)
            nS[i], nC[i] = bs, bc
            nT[i] = bt
            _cov(ncov[i], tmp, bs, bt, nM[i], task)
        ne = energy(nn, nS, nT, nC, nM, ncov, can, own, task)
        for _ in range(inserts):
            room = task.layers - slots(nn, nM)
            if room < 1:
                break
            at = (
                nn
                if np.random.random() < 0.5 or z >= nn
                else z + int(np.random.random() * (nn - z + 1))
            )
            maps(nn, at, nC, ncov, below, vis, P, E, V, task)
            # A wrong pixel, chosen by how much it hurts.
            tot = 0.0
            for y in range(res):
                for x in range(res):
                    if vis[y, x] > 0:
                        tot += D[below[y, x], y, x]
            if tot <= 0:
                break
            u = np.random.random() * tot
            fy = fx = -1
            for y in range(res):
                for x in range(res):
                    if vis[y, x] > 0:
                        u -= D[below[y, x], y, x]
                        if u <= 0:
                            fy, fx = y, x
                            break
                if fy >= 0:
                    break
            if fy < 0:
                continue
            stamp += 1
            col = L[fy, fx]
            na, x0, x1, y0, y1, mx, my, sxx, sxy, syy = flood(
                below, L, vis, res, fy, fx, mark, stack, stamp
            )
            r_ = reg[fy, fx]
            nb = task.blob_at[r_ + 1] - task.blob_at[r_]
            q = 0
            while q < CANDIDATES:
                c = col
                use_blob = nb > 0 and q >= CANDIDATES // 2
                if use_blob:
                    b = task.blob_of[task.blob_at[r_] + int(np.random.random() * nb)]
                    B = task.blobs[b]
                    bx0, bx1, by0, by1 = B[0] * res, B[1] * res, B[2] * res, B[3] * res
                    if np.random.random() < 0.35:
                        c = task.blob_colors[b, int(np.random.random() * 3)]
                    arg = (
                        bx0,
                        bx1,
                        by0,
                        by1,
                        B[4] * res,
                        B[5] * res,
                        B[6] * res * res,
                        B[7] * res * res,
                        B[8] * res * res,
                    )
                    grow = 0.0
                else:
                    arg = (x0, x1, y0, y1, mx, my, sxx, sxy, syy)
                    grow = (q % 3) * 1.0
                mid = (arg[0] + arg[1]) / 2 / res
                mode = 0
                if axis > 0:
                    mode = 1
                    if np.random.random() < task.free:
                        mode = 0
                    elif abs(mid - axis) < 0.04 and np.random.random() < 0.8 or room < 2:
                        mode = 2
                if mode == 2:
                    j = int(np.random.random() * len(selfs))
                    qs[q] = selfs[j, 0]
                    pose(*arg, res, True, grow, selfs[j, 1], qt[q])
                    qt[q, 0], qt[q, 5] = axis, 0
                else:
                    qs[q] = pool[int(np.random.random() * len(pool))]
                    pose(
                        *arg,
                        res,
                        np.random.random() < 0.5,
                        grow,
                        int(np.random.random() * 4),
                        qt[q],
                    )
                    qt[q, 5] = 1.0 if np.random.random() < 0.5 else 0.0
                qt[q, 2] = min(max(qt[q, 2], lo), 1.2)
                qt[q, 3] = min(max(qt[q, 3], lo), 1.2)
                qc[q], qm[q] = c, mode
                v = walk(P[c], E[c], V[c], qs[q], qt[q], task) - prior[qs[q]] - lam
                qv[q] = 2 * v if mode == 1 else v
                q += 1
            order = np.argsort(-qv)
            tries = 0
            top = np.full(10, -1e18)
            who = np.zeros(10, np.int64)
            for o in order:
                dup = False
                for a in range(tries):
                    dup |= qs[who[a]] == qs[o] and qc[who[a]] == qc[o] and qm[who[a]] == qm[o]
                if dup:
                    continue
                who[tries] = o
                v = climb(P, E, V, qs[o], qt[o], qc[o], qm[o], 70, 1.0, task) - prior[qs[o]] - lam
                top[tries] = 2 * v if qm[o] == 1 else v
                tries += 1
                if tries == 10:
                    break
            rank = np.argsort(-top[:tries])
            pick = min(int(np.random.exponential(0.45)), tries - 1)
            o = who[rank[pick]]
            climb(P, E, V, qs[o], qt[o], qc[o], qm[o], 130, 0.5, task)
            for a in range(nn, at, -1):
                nS[a], nT[a], nC[a], nM[a] = nS[a - 1], nT[a - 1], nC[a - 1], nM[a - 1]
                ncov[a] = ncov[a - 1]
            nS[at], nC[at], nM[at] = qs[o], qc[o], qm[o]
            nT[at] = qt[o]
            _cov(ncov[at], tmp, qs[o], qt[o], qm[o], task)
            e2 = energy(nn + 1, nS, nT, nC, nM, ncov, can, own, task)
            if e2 < ne:
                nn, ne = nn + 1, e2
            else:  # it did not pay: take it out again
                for a in range(at, nn):
                    nS[a], nT[a], nC[a], nM[a] = nS[a + 1], nT[a + 1], nC[a + 1], nM[a + 1]
                    ncov[a] = ncov[a + 1]
        if ne < e or np.random.random() < math.exp(-(ne - e) / temp):
            n, e = nn, ne
            S[:n], T[:n], C[:n], M[:n] = nS[:n], nT[:n], nC[:n], nM[:n]
            cov[:n] = ncov[:n]
            if e < be - 1e-9:
                bn, be = n, e
                bS[:], bT[:], bC[:], bM[:] = S, T, C, M
    return bn, bS, bT, bC, bM, be


@njit(cache=True)
def _without(cov, i):
    out = cov.copy()
    out[i] = 0
    return out


@njit(parallel=True, nogil=True, cache=True)
def chains(seeds, moves, t0, t1, ns, Ss, Ts, Cs, Ms, es, task):
    """One chain per seed, side by side. The stacks are updated in place."""
    for i in prange(len(seeds)):
        n, S, T, C, M, e = chain(
            seeds[i],
            moves,
            t0,
            t1,
            ns[i],
            Ss[i].copy(),
            Ts[i].copy(),
            Cs[i].copy(),
            Ms[i].copy(),
            task,
        )
        ns[i], es[i] = n, e
        Ss[i], Ts[i], Cs[i], Ms[i] = S, T, C, M


@njit(cache=True)
def untidy(p):
    """How awkward a pose is to set by hand, 0 to 1."""
    d = p[4] * 180 / math.pi
    e = (
        0.0
        if abs(d - round(d / 90) * 90) < 0.01
        else 0.12
        if abs(d - round(d / 45) * 45) < 0.01
        else 0.25
        if abs(d - round(d / 15) * 15) < 0.01
        else 0.4
        if abs(d - round(d / 5) * 5) < 0.01
        else 1.0
    )
    return e + (0.0 if abs(p[2] - p[3]) < 1e-6 else 0.15)


@njit(cache=True)
def _half(v, lo):
    s = 0.01 if v > 0.1 else 0.005
    return max(round(v / s) * s, lo)


@njit(cache=True)
def settle(n, S, T, C, M, neat, passes, task):
    """Move every layer onto the grid a player can see: tenths of a cell, whole degrees."""
    D, res, axis, lo = task.wrong, task.res, task.axis, task.least
    k = D.shape[0]
    cov = np.zeros((MAXN, res, res), np.uint8)
    tmp = np.zeros((res, res), np.uint8)
    can = np.zeros((res, res), np.int64)
    own = np.zeros((res, res), np.int64)
    below = np.zeros((res, res), np.int64)
    vis = np.zeros((res, res))
    P = np.zeros((k, res, res + 1))
    E = np.zeros((k, res, res))
    V = np.zeros((k, res, res))
    dg = math.pi / 180
    lo5 = math.ceil(lo / 0.005 - 1e-9) * 0.005
    for i in range(1, n):
        p = T[i]
        p[0], p[1] = (axis if M[i] == 2 else round(p[0] * 100) / 100), round(p[1] * 100) / 100
        p[2], p[3] = _half(p[2], lo5), _half(p[3], lo5)
        p[4] = (round(p[4] / dg) % 360) * dg
        _cov(cov[i], tmp, S[i], p, M[i], task)
    q = np.zeros(6)
    best = np.zeros(6)
    for _ in range(passes):
        moved = False
        for i in range(n - 1, 0, -1):
            cov[i] = 0
            maps(n, i, C, cov, below, vis, P, E, V, task)
            c = C[i]
            best[:] = T[i]
            bv = walk(P[c], E[c], V[c], S[i], best, task) - neat * untidy(best)
            for _again in range(3):
                hit = False
                for a in range(5):
                    if M[i] == 2 and (a == 0 or a == 4):
                        continue
                    for u in (-15, -10, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 10, 15, 0):
                        q[:] = best
                        if a < 2:
                            if abs(u) > 4:
                                continue
                            q[a] = round(q[a] * 100 + u) / 100
                        elif a < 4:
                            if abs(u) > 5:
                                continue
                            if u == 0:
                                q[a] = q[5 - a]
                            else:
                                q[a] = min(
                                    _half(q[a] + u * (0.01 if q[a] > 0.1 else 0.005), lo5), 1.2
                                )
                        else:
                            g = round(q[4] / dg)
                            q[4] = ((round(g / 5) * 5 if u == 0 else g + u) % 360) * dg
                        v = walk(P[c], E[c], V[c], S[i], q, task) - neat * untidy(q)
                        if v > bv + 1e-9:
                            bv = v
                            best[:] = q
                            hit = True
                    # both sizes together
                    if a == 2:
                        for u in (-2, -1, 1, 2):
                            q[:] = best
                            q[2] = min(_half(q[2] + u * 0.01, lo5), 1.2)
                            q[3] = min(_half(q[3] + u * 0.01, lo5), 1.2)
                            v = walk(P[c], E[c], V[c], S[i], q, task) - neat * untidy(q)
                            if v > bv + 1e-9:
                                bv = v
                                best[:] = q
                                hit = True
                if not hit:
                    break
                moved = True
            T[i] = best
            _cov(cov[i], tmp, S[i], T[i], M[i], task)
        if not moved:
            break
    return energy(n, S, T, C, M, cov, can, own, task)
