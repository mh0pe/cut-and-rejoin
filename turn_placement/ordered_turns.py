"""Exact joint placement and multi-depth tracking of ordered spiral turns.

Implements the ordered multi-surface minimum-cut formulation of Li, Wu, Chen,
and Sonka (IEEE TPAMI 28(1), 2006) extended with wrap-around spiral seam
continuation (turn ``k`` at the last angular column continues into turn ``k+1``
at column 0), directional structure-tensor lead penalties, soft inter-turn
spacing priors, coarse-to-fine banded refinement, multi-depth joint stack
solving, and turn-tracking evaluation metrics.

Pure NumPy + SciPy implementation using ``scipy.sparse.csgraph.maximum_flow``
(with ``scipy.optimize.linprog`` dual-simplex LP cross-check / large-capacity
fallback).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linprog
from scipy.sparse import csr_array, csr_matrix, eye_array, hstack, vstack
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

FORBIDDEN = 1e8
SCALE = 1000
HARD = 10**12
BIG = 2 * FORBIDDEN

LINE = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0])
BRIGHT = np.array([-0.6, -0.3, 0.0, 0.25, 0.5, 0.8, 1.2, 1.8, 2.6])
NEAR = (80.0, 104.0, 128.0, 160.0)
WIDE = (240.0, 320.0)
UNIT = 8.0
ARC = 2.0 * np.pi * 1000.0 / 1024.0 * 12.0

WEIGHTS: dict[str, Any] = dict(
    line=[4.5, 2.5, 0.5, -1.5, -3.5, -3.5, -3.5],
    inside=[0.12, 0.12, 0.12, 0.03, -0.5, -1.1, -1.5, -1.5, -1.5],
    near=[0.0, 0.0, 0.0, 0.0],
    wide=[0.0, 0.0],
    smooth_o=1.2,
    smooth_i=1.0,
)
GEOMETRY: dict[str, Any] = dict(
    dr=4.0,
    rows=3,
    cols=12,
    gap_min=56.0,
    thick_min=12.0,
    thick_max=230.0,
    air_max=330.0,
    slope=1.4,
    slope_z=24.0,
    across=1.0,
)

AIR = -3
FREE = 1e5
SIZES = (0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
FURTHER = ("first", "last", "n0", "n1", "n2", "n3", "n4", "n5")


def _per_surface(values: Any, num_surfaces: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(values, dtype=float), (num_surfaces,))


def _solve_min_cut_lp(
    n: int,
    tails: np.ndarray,
    heads: np.ndarray,
    caps: np.ndarray,
    hard_cap: int = HARD,
) -> np.ndarray:
    """Exact s-t minimum cut via totally unimodular dual-simplex LP (HiGHS)."""
    src, snk = n, n + 1
    is_src = tails == src
    is_snk = heads == snk
    is_hard = caps >= hard_cap
    inner = ~is_src & ~is_snk

    lo = np.zeros(n, dtype=float)
    hi = np.ones(n, dtype=float)
    lo[heads[is_src & is_hard]] = 1.0
    hi[tails[is_snk & is_hard]] = 0.0
    if (lo > hi).any():
        raise ValueError("no placement satisfies the constraints")

    c = np.zeros(n, dtype=float)
    np.add.at(c, heads[is_src & ~is_hard], -caps[is_src & ~is_hard].astype(float))
    np.add.at(c, tails[is_snk & ~is_hard], caps[is_snk & ~is_hard].astype(float))

    def _arc_matrix(mask: np.ndarray) -> csr_array:
        k = int(mask.sum())
        if k == 0:
            return csr_array((0, n), dtype=float)
        rows = np.r_[np.arange(k), np.arange(k)]
        cols = np.r_[tails[mask], heads[mask]]
        vals = np.r_[np.ones(k), -np.ones(k)]
        return csr_array((vals, (rows, cols)), shape=(k, n))

    a_hard = _arc_matrix(inner & is_hard)
    b_soft = _arc_matrix(inner & ~is_hard)
    k_soft = b_soft.shape[0]

    obj = np.r_[c, caps[inner & ~is_hard].astype(float)] / SCALE
    a_ub = vstack([
        hstack([a_hard, csr_array((a_hard.shape[0], k_soft))]),
        hstack([b_soft, -eye_array(k_soft)]),
    ]).tocsr()
    b_ub = np.zeros(a_hard.shape[0] + k_soft, dtype=float)
    bounds = np.c_[np.r_[lo, np.zeros(k_soft)], np.r_[hi, np.ones(k_soft)]]

    res = linprog(obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs-ds")
    if res.status != 0:
        raise ValueError("no placement satisfies the constraints")
    return res.x[:n] > 0.5


def _solve_min_cut(
    n: int,
    tails: np.ndarray,
    heads: np.ndarray,
    caps: np.ndarray,
    hard_cap: int = HARD,
    max_int32_bound: int = 1_000_000_000,
) -> np.ndarray:
    """Exact s-t minimum cut via SciPy Dinic maximum flow with LP fallback."""
    src, snk = n, n + 1
    tails = np.asarray(tails, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    caps = np.asarray(caps, dtype=np.int64)
    is_hard = caps >= hard_cap

    g_hard = csr_matrix(
        (np.ones(int(is_hard.sum()), dtype=np.int8), (tails[is_hard], heads[is_hard])),
        shape=(n + 2, n + 2),
    )
    forced_src = np.zeros(n + 2, dtype=bool)
    forced_src[breadth_first_order(g_hard, src, return_predecessors=False)] = True
    forced_snk = np.zeros(n + 2, dtype=bool)
    forced_snk[breadth_first_order(g_hard.T.tocsr(), snk, return_predecessors=False)] = True
    if (forced_src & forced_snk).any():
        raise ValueError("no placement satisfies the constraints")

    remap = np.arange(n + 2, dtype=np.int64)
    remap[forced_src] = src
    remap[forced_snk] = snk

    t2, h2 = remap[tails], remap[heads]
    keep = (
        (t2 != h2)
        & (t2 != snk)
        & (h2 != src)
        & ~((t2 == src) & (h2 == snk))
        & (caps > 0)
    )
    t2, h2, p2, hard2 = t2[keep], h2[keep], caps[keep], is_hard[keep]
    fin = ~hard2

    u_src = int(p2[fin & (t2 == src)].sum()) + 1
    u_snk = int(p2[fin & (h2 == snk)].sum()) + 1
    ub = max(1, min(u_src, u_snk))
    if ub > max_int32_bound:
        return _solve_min_cut_lp(n, tails, heads, caps, hard_cap=hard_cap)

    g_fin = csr_matrix((p2[fin], (t2[fin], h2[fin])), shape=(n + 2, n + 2))
    g_fin.sum_duplicates()
    g_h = csr_matrix(
        (np.full(int(hard2.sum()), ub, dtype=np.int64), (t2[hard2], h2[hard2])),
        shape=(n + 2, n + 2),
    )
    g_h.sum_duplicates()
    g = g_fin + g_h
    g.data = np.minimum(g.data, ub).astype(np.int32)

    res = maximum_flow(g, src, snk)
    left = g - res.flow
    left.data = np.maximum(left.data, 0)
    left.eliminate_zeros()

    side = np.zeros(n + 2, dtype=bool)
    side[breadth_first_order(left, src, return_predecessors=False)] = True
    side[forced_src] = True
    side[forced_snk] = False
    return side[:n]


def graph(
    cost: np.ndarray,
    pairs: list[tuple[int, int, int, int | None]] | tuple[Any, ...],
    step: int,
    smooth: Any,
    follow: list[int | None] | tuple[int | None, ...] | None,
    step_z: int,
    smooth_z: Any,
    soft: list[tuple[int, int, int, float, str]] | tuple[Any, ...] = (),
    lead: tuple[np.ndarray, np.ndarray] | list[np.ndarray] | None = None,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build integer s-t cut arcs ``(n, tail, head, capacity, hard_cap)``.

    Terminals are ``n`` (source) and ``n + 1`` (sink).
    """
    cost = np.asarray(cost, dtype=np.float64)
    M, Z, R, C = cost.shape
    smooth_arr = _per_surface(smooth, M)
    smooth_z_arr = _per_surface(smooth_z, M)
    n = M * Z * R * C
    ids = np.arange(n, dtype=np.int64).reshape(M, Z, R, C)
    forb = cost >= FORBIDDEN
    if forb.all(2).any():
        raise ValueError("a column has no allowed row")

    q = np.rint(np.where(forb, 0.0, cost) * SCALE).astype(np.int64)
    w = np.empty_like(q)
    w[:, :, 1:] = q[:, :, 1:] - q[:, :, :-1]
    w[:, :, 0] = 0

    T: list[np.ndarray] = []
    H: list[np.ndarray] = []
    P: list[np.ndarray] = []

    def arcs(a: np.ndarray, b: np.ndarray, cap: int) -> None:
        af = a.ravel()
        T.append(af)
        H.append(b.ravel())
        P.append(np.full(len(af), int(cap), dtype=np.int64))

    def near(
        A: np.ndarray,
        B: np.ndarray,
        st: int,
        sm: float,
        go: np.ndarray | None = None,
        back: np.ndarray | None = None,
    ) -> None:
        if st < R:
            arcs(A[..., st:, :], B[..., : R - st, :], HARD)
            arcs(B[..., st:, :], A[..., : R - st, :], HARD)
        if sm <= 0:
            return
        v = int(round(sm * SCALE))
        if v <= 0:
            return
        if go is None:
            arcs(A[..., 1:, :], B[..., 1:, :], v)
            arcs(B[..., 1:, :], A[..., 1:, :], v)
            return
        for a_blk, b_blk, g_blk in ((A, B, go), (B, A, back)):
            assert g_blk is not None
            k = (g_blk > 0) & (g_blk < R)
            x = np.take_along_axis(b_blk, np.clip(g_blk, 0, R - 1), -2)
            arcs(a_blk[k], x[k], v)
            over = a_blk[g_blk >= R].ravel()
            if len(over):
                T.append(over)
                H.append(np.full(len(over), n + 1, dtype=np.int64))
                P.append(np.full(len(over), v, dtype=np.int64))

    # Monotone surface indicator: row 0 belongs to source side; row r => row r-1.
    row0 = ids[:, :, 0, :].ravel()
    T.append(np.full(len(row0), n, dtype=np.int64))
    H.append(row0)
    P.append(np.full(len(row0), HARD, dtype=np.int64))
    if R > 1:
        arcs(ids[:, :, 1:], ids[:, :, :-1], HARD)

    # Hard exclusion of forbidden cells (S != r).
    if forb.any():
        fm, fz, fr, fc = np.nonzero(forb)
        mid = fr < R - 1
        if mid.any():
            T.append(ids[fm[mid], fz[mid], fr[mid], fc[mid]])
            H.append(ids[fm[mid], fz[mid], fr[mid] + 1, fc[mid]])
            P.append(np.full(int(mid.sum()), HARD, dtype=np.int64))
        top = fr == R - 1
        if top.any():
            T.append(ids[fm[top], fz[top], fr[top], fc[top]])
            H.append(np.full(int(top.sum()), n + 1, dtype=np.int64))
            P.append(np.full(int(top.sum()), HARD, dtype=np.int64))

    for m in range(M):
        if C > 1:
            near(
                ids[m][..., :-1],
                ids[m][..., 1:],
                step,
                float(smooth_arr[m]),
                *(() if lead is None else (g[..., :-1] for g in lead)),
            )
        if Z > 1:
            near(ids[m][:-1], ids[m][1:], step_z, float(smooth_z_arr[m]))

    if follow is not None:
        for m, k in enumerate(follow):
            if k is not None:
                near(
                    ids[m][..., -1:],
                    ids[k][..., :1],
                    step,
                    float(smooth_arr[m]),
                    *(() if lead is None else (g[..., -1:] for g in lead)),
                )

    for i, j, lo_d, hi_d in pairs:
        lo_i = int(lo_d)
        if lo_i < 0:
            raise ValueError("pair lower bound must be non-negative")
        a, b = ids[i], ids[j]
        if lo_i < R:
            arcs(a[:, : R - lo_i], b[:, lo_i:], HARD)
        if lo_i > 0:
            x = a[:, max(0, R - lo_i) :].ravel()
            T.append(x)
            H.append(np.full(len(x), n + 1, dtype=np.int64))
            P.append(np.full(len(x), HARD, dtype=np.int64))
        if hi_d is not None and int(hi_d) < R:
            hi_i = int(hi_d)
            arcs(b[:, hi_i:], a[:, : R - hi_i], HARD)

    for i, j, t_raw, v_raw, kind in soft:
        t = int(t_raw)
        v = int(round(v_raw * SCALE))
        if not (0 < t <= R):
            raise ValueError(f"soft spacing threshold {t} out of range (0, {R}]")
        if v <= 0:
            continue
        a, b = ids[i], ids[j]
        if kind == "hi":
            if t < R:
                arcs(b[:, t:], a[:, : R - t], v)
            continue
        if t < R:
            arcs(a[:, : R - t], b[:, t:], v)
        x = a[:, R - t :].ravel()
        T.append(x)
        H.append(np.full(len(x), n + 1, dtype=np.int64))
        P.append(np.full(len(x), v, dtype=np.int64))
        x2 = b[:, 1:t].ravel()
        if len(x2):
            T.append(np.full(len(x2), n, dtype=np.int64))
            H.append(x2)
            P.append(np.full(len(x2), v, dtype=np.int64))

    f = w.ravel()
    neg = np.nonzero(f < 0)[0]
    if len(neg):
        T.append(np.full(len(neg), n, dtype=np.int64))
        H.append(neg)
        P.append(-f[neg])
    pos = np.nonzero(f > 0)[0]
    if len(pos):
        T.append(pos)
        H.append(np.full(len(pos), n + 1, dtype=np.int64))
        P.append(f[pos])

    return n, np.concatenate(T), np.concatenate(H), np.concatenate(P), HARD


def solve(
    cost: np.ndarray,
    pairs: Any,
    step: int,
    smooth: Any = 0.0,
    follow: Any = None,
    step_z: int = 1,
    smooth_z: Any = 0.0,
    soft: Any = (),
    lead: Any = None,
) -> tuple[np.ndarray, float]:
    """Exact joint placement of ordered surfaces via s-t minimum cut.

    Parameters
    ----------
    cost : ndarray of shape (M, Z, R, C)
        Per-cell surface costs (values ``>= FORBIDDEN`` are disallowed).
    pairs : sequence of (i, j, lo, hi)
        Order and distance bounds ``lo <= S[j] - S[i] <= hi``.
    step : int
        Maximum row step between adjacent angular columns.
    smooth : float or sequence of float
        Along-sheet smoothness weight(s).
    follow : sequence of (int or None), optional
        Wrap-around continuation surface after the last column.
    step_z : int
        Maximum row step between adjacent depths.
    smooth_z : float or sequence of float
        Across-depth smoothness weight(s).
    soft : sequence of (i, j, t, weight, kind), optional
        Linear soft distance penalties (``kind`` in ``{'lo', 'hi'}``).
    lead : (go, back), optional
        Monotone directional lead tables of shape ``(Z, R, C)``.
    """
    n, T, H, P, hard_cap = graph(cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)
    side = _solve_min_cut(n, T, H, P, hard_cap=hard_cap)
    return finish(cost, side, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)


def solve_lp(
    cost: np.ndarray,
    pairs: Any,
    step: int,
    smooth: Any = 0.0,
    follow: Any = None,
    step_z: int = 1,
    smooth_z: Any = 0.0,
    soft: Any = (),
    lead: Any = None,
) -> tuple[np.ndarray, float]:
    """Solve the same multi-surface cut graph via HiGHS dual-simplex LP."""
    n, T, H, P, hard_cap = graph(cost, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)
    side = _solve_min_cut_lp(n, T, H, P, hard_cap=hard_cap)
    return finish(cost, side, pairs, step, smooth, follow, step_z, smooth_z, soft, lead)


def finish(
    cost: np.ndarray,
    side: np.ndarray,
    pairs: Any,
    step: int,
    smooth: Any,
    follow: Any,
    step_z: int,
    smooth_z: Any,
    soft: Any = (),
    lead: Any = None,
) -> tuple[np.ndarray, float]:
    S = side.reshape(np.shape(cost)).sum(2) - 1
    if (
        (S < 0).any()
        or not check(S, pairs, step, follow, step_z)
        or (np.take_along_axis(np.asarray(cost, float), S[:, :, None, :], 2) >= FORBIDDEN).any()
    ):
        raise ValueError("no placement satisfies the constraints")
    return S, energy(cost, S, smooth, follow, smooth_z, soft, lead)


def miss(
    a: np.ndarray,
    b: np.ndarray,
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> np.ndarray:
    """Rows by which steps from ``a`` to ``b`` depart from local direction ``(go, back)``."""
    if go is None:
        return np.abs(b - a)
    assert back is not None
    r = np.arange(len(go)).reshape(-1, *[1] * np.ndim(a))
    return ((r <= a) & (go > b)).sum(0) + ((r <= b) & (back > a)).sum(0)


def energy(
    cost: np.ndarray,
    S: np.ndarray,
    smooth: Any = 0.0,
    follow: Any = None,
    smooth_z: Any = 0.0,
    soft: Any = (),
    lead: Any = None,
) -> float:
    M = len(S)
    s = _per_surface(smooth, M)
    sz = _per_surface(smooth_z, M)
    e = float(np.take_along_axis(np.asarray(cost, float), S[:, :, None, :], 2).sum())
    if S.shape[1] > 1:
        e += float(sz @ np.abs(np.diff(S, axis=1)).sum((1, 2)))

    def _lead_slice(q: slice) -> tuple[Any, ...]:
        if lead is None:
            return ()
        return tuple(np.moveaxis(x[..., q], 1, 0) for x in lead)

    if S.shape[2] > 1:
        e += sum(
            float(s[m] * miss(S[m][:, :-1], S[m][:, 1:], *_lead_slice(slice(None, -1))).sum())
            for m in range(M)
        )
    if follow is not None:
        e += sum(
            float(s[m] * miss(S[m, :, -1:], S[k, :, :1], *_lead_slice(slice(-1, None))).sum())
            for m, k in enumerate(follow)
            if k is not None
        )
    for i, j, t, v, kind in soft:
        d = S[j] - S[i]
        e += float(v) * float(np.clip(d - t if kind == "hi" else t - d, 0, None).sum())
    return e


def check(
    S: np.ndarray,
    pairs: Any,
    step: int,
    follow: Any = None,
    step_z: int = 1,
) -> bool:
    """Verify hard slope, ordering, spacing, and spiral continuation constraints."""
    ok = bool(
        (np.abs(np.diff(S, axis=2)) <= step).all()
        and (np.abs(np.diff(S, axis=1)) <= step_z).all()
    )
    for i, j, lo, hi in pairs:
        d = S[j] - S[i]
        ok = ok and bool((d >= lo).all() and (hi is None or (d <= hi).all()))
    if follow is not None:
        ok = ok and all(
            bool((np.abs(S[m, :, -1] - S[k, :, 0]) <= step).all())
            for m, k in enumerate(follow)
            if k is not None
        )
    return ok


def brute(
    cost: np.ndarray,
    pairs: Any,
    step: int,
    smooth: Any = 0.0,
    follow: Any = None,
    step_z: int = 1,
    smooth_z: Any = 0.0,
    soft: Any = (),
    lead: Any = None,
) -> tuple[float, np.ndarray | None]:
    """Exhaustive reference solver for small verification problems."""
    cost_f = np.asarray(cost, float)
    M, Z, R, C = cost_f.shape
    best: tuple[float, np.ndarray | None] = (np.inf, None)
    for tup in itertools.product(range(R), repeat=M * Z * C):
        S = np.array(tup).reshape(M, Z, C)
        if check(S, pairs, step, follow, step_z) and (
            np.take_along_axis(cost_f, S[:, :, None, :], 2) < FORBIDDEN
        ).all():
            e = energy(cost_f, S, smooth, follow, smooth_z, soft, lead)
            if e < best[0] - 1e-12:
                best = (e, S)
    return best


def pool(E: np.ndarray, rows: int, cols: int, how: str = "max") -> np.ndarray:
    R, C = E.shape[-2:]
    trimmed = E[..., : R // rows * rows, : C // cols * cols]
    blocks = trimmed.reshape(*E.shape[:-2], R // rows, rows, C // cols, cols)
    reduced = blocks.max(-3) if how == "max" else blocks.mean(-3)
    return reduced.mean(-1)


def slopes(
    X: np.ndarray,
    E: np.ndarray,
    rows: float = 2.0,
    cols: float = 4.0,
    line: float = 0.1,
    far: float = 0.05,
    limit: float = 2.5,
    p: int = 32,
) -> np.ndarray:
    """Local sheet slope (rows per column) via multi-scale structure tensor."""
    out = []
    pad = min(int(p), X.shape[-1])
    for x, e in zip(X, E):
        A = 0.0
        B = 0.0
        for arr, w in ((x, 1.0), (e, line)):
            wrapped = np.concatenate([arr[:, -pad:], arr, arr[:, :pad]], axis=1).astype(np.float32)
            g = gaussian_filter(wrapped, 1.0, mode="nearest")
            gy, gx = np.gradient(g)
            A = A + w * gx * gy
            B = B + w * gy * gy

        def _smooth(a: np.ndarray, q: float) -> np.ndarray:
            return gaussian_filter(a, (rows * q, cols * q), mode="nearest", truncate=3.0)

        A_s = _smooth(A, 1) + far * _smooth(A, 3) + 1e-3 * _smooth(A, 8)
        B_s = _smooth(B, 1) + far * _smooth(B, 3) + 1e-3 * _smooth(B, 8)
        clipped = np.clip(-A_s / (B_s + 1e-7), -limit, limit)
        out.append(clipped[:, pad:-pad] if pad > 0 else clipped)
    return np.stack(out)


def leads(M: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Monotone forward/backward row lead tables on ``(a x b)`` pooled cells."""
    Z, R, C = M.shape
    rows, cols = R // a, C // b
    go, back = [], []
    for m in M:
        m_trim = m[:, : cols * b]
        n = m_trim.shape[1]
        pair = []
        for sign in (1, -1):
            r = np.repeat((np.arange(rows) * a + (a - 1) / 2.0)[:, None], cols, axis=1)
            c = np.arange(cols) * b + (b - 1) / 2.0
            for t in range(b):
                j = np.rint(c + sign * (t + 0.5) - 0.25).astype(int) % n
                i = np.clip(r, 0, R - 1)
                k = np.minimum(np.floor(i).astype(int), max(R - 2, 0))
                f = i - k
                k_next = min(R - 1, 1)
                step_val = (1 - f) * m_trim[k, j] + f * m_trim[np.minimum(k + k_next, R - 1), j]
                r = r + sign * step_val
            quant = np.clip(np.rint((r - (a - 1) / 2.0) / a).astype(int), 0, rows - 1)
            pair.append(np.maximum.accumulate(quant, axis=0))
        go.append(pair[0])
        back.append(np.roll(pair[1], -1, axis=1))
    return np.stack(go), np.stack(back)


def extend(lead: tuple[np.ndarray, np.ndarray] | list[np.ndarray], park: int) -> list[np.ndarray]:
    """Extend ``(go, back)`` tables across ``park`` boundary parking rows."""
    out = []
    for g in lead:
        Z, R, C = g.shape
        r = np.arange(R + 2 * park)[None, :, None] * np.ones((Z, 1, C), dtype=int)
        r[:, park : park + R] = g + park
        out.append(np.maximum.accumulate(r, axis=1))
    return out


def unary(
    E: np.ndarray,
    X: np.ndarray,
    w: dict[str, Any],
    row_px: float,
    col_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inner-face, outer-face, and full-column turn costs."""
    q = col_px / ARC
    b = np.interp(X, BRIGHT, w["inside"]) * row_px / UNIT * q
    B = np.concatenate([np.zeros_like(X[:, :1]), np.cumsum(b, axis=1)], axis=1)
    return -B[:, :-1], B[:, 1:] + q * np.interp(E, LINE, w["line"]), B[:, -1:]


def spacing(
    K: int,
    w: dict[str, Any],
    row_px: float,
    col_px: float,
) -> list[tuple[int, int, int, float, str]]:
    """Soft spacing penalties between consecutive outer faces."""
    f = row_px / UNIT * col_px / ARC

    def _rows(px: float) -> int:
        return max(1, int(round(px / row_px)))

    lo_terms = [
        (2 * k - 1, 2 * k + 1, _rows(t), float(v) * f, "lo")
        for k in range(1, K)
        for t, v in zip(NEAR, w["near"])
        if v > 0
    ]
    hi_terms = [
        (2 * k - 1, 2 * k + 1, _rows(t), float(v) * f, "hi")
        for k in range(2, K - 1)
        for t, v in zip(WIDE, w["wide"])
        if v > 0
    ]
    return lo_terms + hi_terms


def parking(g: dict[str, Any], row_px: float) -> int:
    return (
        max(
            1,
            int(np.floor(g["gap_min"] / row_px)),
            int(np.floor(g["thick_min"] / row_px)),
            int(round(max(NEAR) / row_px)),
        )
        + 2
    )


def problem(
    E: np.ndarray,
    X: np.ndarray,
    K: int,
    w: dict[str, Any],
    g: dict[str, Any],
    row_px: float,
    col_px: float,
) -> tuple[np.ndarray, list[tuple[int, int, int, int | None]], int, dict[str, Any]]:
    """Assemble cost volume, surface-pair bounds, parking offset, and solver kwargs."""
    Z, R, C = E.shape
    gm = max(1, int(np.floor(g["gap_min"] / row_px)))
    tm = max(1, int(np.floor(g["thick_min"] / row_px)))
    tx = int(np.ceil(g["thick_max"] / row_px))
    ax = int(np.ceil(g["air_max"] / row_px))
    park = parking(g, row_px)
    T = R + 2 * park

    cI, cO, full = unary(E, X, w, row_px, col_px)
    c = np.full((2 * K, Z, T, C), BIG, dtype=float)
    c[0::2, :, park : park + R] = cI[None]
    c[1::2, :, park : park + R] = cO[None]
    c[:2, :, :park] = 0.0
    c[-2, :, park + R :] = -full
    c[-1, :, park + R :] = full

    pairs: list[tuple[int, int, int, int | None]] = []
    for k in range(K):
        end = k in (0, K - 1)
        pairs.append((2 * k, 2 * k + 1, 0 if end else tm - 1, None if end else tx))
        if k:
            near_end = k in (1, K - 1)
            pairs += [
                (2 * k - 1, 2 * k, 1, None if near_end else ax),
                (2 * k - 1, 2 * k + 1, gm, None),
            ]
    kw = dict(
        step=max(1, int(np.ceil(g["slope"] * col_px / row_px))),
        follow=[m + 2 if m + 2 < 2 * K else None for m in range(2 * K)],
        step_z=max(1, int(np.ceil(g["slope_z"] / row_px))),
    )
    return c, pairs, park, kw


def solve_level(
    E: np.ndarray,
    X: np.ndarray,
    K: int,
    w: dict[str, Any],
    g: dict[str, Any],
    row_px: float,
    col_px: float,
    centre: np.ndarray | None = None,
    band: int | None = None,
    extra: np.ndarray | None = None,
    lead: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Solve one resolution level for ``K`` turns (optionally restricted to ``band`` around ``centre``)."""
    c, pairs, park, kw = problem(E, X, K, w, g, row_px, col_px)
    T = c.shape[2]
    lo, hi = 0, T
    soft = spacing(K, w, row_px, col_px) if centre is None else ()
    if extra is not None:
        c = c + extra
    if centre is not None:
        assert band is not None
        r = np.arange(T)[None, None, :, None]
        c[np.abs(r - (centre + park)[:, :, None, :]) > band] = BIG
        lo = int(max(0, np.floor((centre + park).min()) - band))
        hi = int(min(T, np.ceil((centre + park).max()) + band + 1))

    s = [w["smooth_i"] * row_px / UNIT, w["smooth_o"] * row_px / UNIT] * K
    z = [0.0 if m < 2 or m >= 2 * K - 2 else g["across"] * v for m, v in enumerate(s)]
    lead_sub = (
        None
        if lead is None
        else [np.clip(q[:, lo:hi] - lo, 0, hi - lo) for q in extend(lead, park)]
    )
    S, e = solve(
        c[:, :, lo:hi],
        pairs,
        kw["step"],
        s,
        kw["follow"],
        kw["step_z"],
        z,
        soft,
        lead_sub,
    )
    return S + lo - park, e


def refine(S: np.ndarray, a: int, b: int, a2: int, b2: int, C2: int) -> np.ndarray:
    """Interpolate coarse ``(a x b)`` turn rows onto fine ``(a2 x b2)`` cells across angle 0."""
    Q = S * a + (a - 1) / 2.0
    u = (np.arange(C2) + 0.5) * b2 / b - 0.5
    n = S.shape[-1]
    i = np.clip(np.floor(u).astype(int), -1, n - 1)
    f = u - i
    x = np.concatenate(
        [
            np.concatenate([Q[:2, :, :1], Q[:-2, :, -1:]]),
            Q,
            np.concatenate([Q[2:, :, :1], Q[-2:, :, -1:]]),
        ],
        axis=-1,
    )
    return np.rint((((1 - f) * x[..., i + 1] + f * x[..., i + 2]) - (a2 - 1) / 2.0) / a2)


def disturb(
    E: np.ndarray,
    X: np.ndarray,
    size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Add smooth spatially correlated perturbations to ``E`` and ``X``."""

    def _field(sh: tuple[int, ...]) -> np.ndarray:
        raw = np.stack([
            gaussian_filter(
                rng.standard_normal(sh[1:]),
                (3.0, 6.0 * sh[-1] / 1024.0),
                mode=("nearest", "wrap"),
            )
            for _ in range(sh[0])
        ])
        return (raw / max(float(raw.std()), 1e-8)).astype(np.float32)

    return E + 1.5 * size * _field(E.shape) * (E != 0), X + 0.25 * size * _field(X.shape)


def load_weights(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        w = json.load(fh)
    return w.get("weights", w)


def track(
    E: np.ndarray,
    X: np.ndarray,
    turns: tuple[int, ...] = (3, 4, 5, 6),
    finer: tuple[tuple[int, int, int], ...] = ((1, 4, 10),),
    weights: dict[str, Any] | None = None,
    noise: tuple[float, np.random.Generator] | None = None,
    keep: bool = False,
    direction: bool = True,
    **kw: Any,
) -> dict[str, Any]:
    """Coarse-to-fine multi-turn placement with automatic turn-count selection."""
    g = {**GEOMETRY, **kw}
    w = weights or WEIGHTS
    E3 = E if E.ndim == 3 else E[None]
    X3 = X if X.ndim == 3 else X[None]
    R, C = E3.shape[-2:]
    if noise is not None:
        E3, X3 = disturb(E3, X3, *noise)

    arc = 2.0 * np.pi * 1000.0 / C
    a, b = g["rows"], g["cols"]
    en: dict[int, float] = {}
    T: dict[int, np.ndarray] = {}
    e = pool(E3, a, b)
    x = pool(X3, a, b, "mean")
    M = slopes(X3, E3) if direction else None

    def _way(ra: int, cb: int) -> tuple[np.ndarray, np.ndarray] | None:
        return leads(M, ra, cb) if (direction and M is not None) else None

    q = _way(a, b)
    for K in turns:
        T[K], en[K] = solve_level(e, x, K, w, g, g["dr"] * a, arc * b, lead=q)

    K_best = min(en, key=lambda k: en[k])
    S = T[K_best]
    a0, b0 = a, b
    for a2, b2, band in finer:
        e_f = pool(E3, a2, b2)
        x_f = pool(X3, a2, b2, "mean")
        c_f = refine(S, a0, b0, a2, b2, e_f.shape[-1])
        for wide in (1, 1.5, 2, 4):
            try:
                S, _ = solve_level(
                    e_f,
                    x_f,
                    K_best,
                    w,
                    g,
                    g["dr"] * a2,
                    arc * b2,
                    c_f,
                    int(band * wide),
                    lead=_way(a2, b2),
                )
                break
            except ValueError:
                if wide == 4:
                    raise
        a0, b0 = a2, b2

    S_px = S * a0 + (a0 - 1) / 2.0
    S_px = np.where((S_px < 0) | (S_px >= R), np.nan, S_px)
    out: dict[str, Any] = dict(O=S_px[1::2], I=S_px[0::2], K=K_best, energy=en)
    if keep:
        out["coarse"] = T
    return out


# ---------------------------------------------------------------------------
# Multi-depth joint stack tracker (stack.py)
# ---------------------------------------------------------------------------


def track_stack(
    E: np.ndarray,
    X: np.ndarray,
    w: dict[str, Any] | None = None,
    across: float = 1.0,
    turns: tuple[int, ...] = (4, 5, 6),
    fine: tuple[int, int, int] | None = (1, 4, 10),
    noise: tuple[float, np.random.Generator] | None = None,
    log: Any = None,
    **kw: Any,
) -> dict[str, Any]:
    """Place all turns jointly across ``Z`` depths, then refine each depth in a band."""
    weights = w or WEIGHTS
    g = {**GEOMETRY, "slope_z": FREE, "across": across, **kw}
    Z, R, C = E.shape
    arc = 2.0 * np.pi * 1000.0 / C
    a, b = g["rows"], g["cols"]
    en: dict[int, float] = {}
    if noise is not None:
        E, X = disturb(E, X, *noise)

    e, x = pool(E, a, b), pool(X, a, b, "mean")
    M = slopes(X, E)
    q = leads(M, a, b)
    for K in turns:
        en[K] = sum(
            solve_level(
                e[z : z + 1],
                x[z : z + 1],
                K,
                weights,
                g,
                g["dr"] * a,
                arc * b,
                lead=(q[0][z : z + 1], q[1][z : z + 1]),
            )[1]
            for z in range(Z)
        )
        if log is not None:
            log("turns", K, "sum_single_depths", round(en[K], 1))

    K_best = min(en, key=lambda k: en[k])
    S, cost_all = solve_level(e, x, K_best, weights, g, g["dr"] * a, arc * b, lead=q)
    if log is not None:
        log("turns", K_best, "all_depths", round(cost_all, 1))

    if fine is None:
        S_px = S * a + (a - 1) / 2.0
    else:
        a2, b2, band = fine
        e2, x2 = pool(E, a2, b2), pool(X, a2, b2, "mean")
        q2 = leads(M, a2, b2)
        F = []
        for z in range(Z):
            c_f = refine(S[:, z : z + 1], a, b, a2, b2, e2.shape[-1])
            for wide in (1, 1.5, 2, 4):
                try:
                    F.append(
                        solve_level(
                            e2[z : z + 1],
                            x2[z : z + 1],
                            K_best,
                            weights,
                            g,
                            g["dr"] * a2,
                            arc * b2,
                            c_f,
                            int(band * wide),
                            lead=(q2[0][z : z + 1], q2[1][z : z + 1]),
                        )[0]
                    )
                    break
                except ValueError:
                    if wide == 4:
                        raise
        S_px = np.concatenate(F, axis=1) * a2 + (a2 - 1) / 2.0

    S_px = np.where((S_px < 0) | (S_px >= R), np.nan, S_px)
    return dict(O=S_px[1::2], I=S_px[0::2], K=K_best, energy=en)


def read(
    directory: str | Path,
    depths: list[int] | tuple[int, ...],
    a: str = "E",
    b: str = "X",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read aligned polar ``(E, X)`` maps across multiple depth files ``{directory}/{z}.npz``."""
    loaded = []
    for z in depths:
        with np.load(Path(directory) / f"{z}.npz") as npz:
            loaded.append({k: npz[k] for k in (a, b, "r")})
    r = np.array([q["r"][0] for q in loaded], dtype=float)
    n = min(len(q["r"]) for q in loaded)
    if np.ptp(r) >= 16 or max(len(q["r"]) for q in loaded) - n >= 8:
        raise ValueError(f"maps do not fit together: r0={r.tolist()}")
    E = np.stack([q[a][:n] for q in loaded]).astype(np.float32)
    X = np.stack([q[b][:n] for q in loaded]).astype(np.float32)
    return E, X, r


def shuffled(A: np.ndarray, seed: int, sectors: int = 24) -> np.ndarray:
    """Permute ``sectors`` equal angular sectors deterministically from ``seed``."""
    C = A.shape[-1]
    n = C // sectors
    order = np.random.default_rng([seed, 99]).permutation(sectors)
    idx = np.concatenate([np.arange(q * n, (q + 1) * n) for q in order] + [np.arange(sectors * n, C)])
    return A[..., idx]


def picture(
    directory: str | Path,
    depths: list[int] | tuple[int, ...],
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, np.random.Generator] | None]:
    """Load named map variant (``main``, ``first``, ``last``, ``n0..n5``, or ``x``-prefixed sector-shuffled)."""
    is_shuffled = name.startswith("x")
    base = name[1:] if is_shuffled else name
    keys = dict(first=("EA", "XA"), last=("EB", "XB")).get(base, ("E", "X"))
    E, X, r = read(directory, depths, *keys)
    if is_shuffled:
        E, X = shuffled(E, depths[0]), shuffled(X, depths[0])
    noise = (
        (SIZES[int(base[1:])], np.random.default_rng([depths[0], int(base[1:])]))
        if base.startswith("n")
        else None
    )
    return E, X, r, noise


def answer(O: np.ndarray, start: float) -> tuple[int, np.ndarray, float, float]:
    """Nearest outer turn at angle 0 for ``start``, its path, full-turn end, and start distance."""
    d = np.where(np.isfinite(O[:, 0]), np.abs(O[:, 0] - start), np.inf)
    k = int(d.argmin())
    if not np.isfinite(d[k]):
        return -1, np.full(O.shape[1], np.nan), np.nan, np.inf
    end = float(O[k + 1, 0]) if k + 1 < len(O) else np.nan
    return k, O[k], end, float(d[k])


def steep(p: np.ndarray, e: float, step: float = 30.0) -> int:
    """Count angular steps steeper than ``step * 256 / len(p)`` along a one-turn path."""
    diffs = np.abs(np.diff(np.r_[p, e]))
    return int((np.isfinite(diffs) & (diffs > step * 256.0 / len(p))).sum())


def judged(
    S: list[np.ndarray] | tuple[np.ndarray, ...],
    start: float,
    need: int = 8,
    least: float = 0.8,
    limit: float = 40.0,
    climbs: int = 2,
) -> tuple[int, np.ndarray, float, np.ndarray, bool]:
    """Consensus resolution test across primary solution ``S[0]`` and perturbed replicates ``S[1:]``."""
    k, p, e, d = answer(S[0], start)
    g, end_ok = support(p, e, [answer(o, start)[1:3] for o in S[1:]], need)
    resolved = bool(
        k >= 0
        and d <= limit
        and end_ok
        and float(g.mean()) >= least
        and steep(p, e) <= climbs
    )
    return k, p, e, g, resolved


# ---------------------------------------------------------------------------
# Turn-tracking scorer (scoring.py)
# ---------------------------------------------------------------------------


def owner(
    ref: np.ndarray,
    rad: np.ndarray,
    outside: float = 14.0,
    inner: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each radius in ``rad`` to containing turn ``0..K-1``, ``AIR``, ``-2`` (outside), or ``-1`` (NaN)."""
    K, C = ref.shape
    out = np.full(C, -2, dtype=int)
    done = np.zeros(C, dtype=bool)
    for k in range(K):
        m = np.isfinite(ref[k]) & ~done & (rad <= ref[k] + outside)
        out[m] = k
        if inner is not None:
            out[m & (rad < inner[k] - outside)] = AIR
        done |= m
    return np.where(np.isfinite(rad), out, -1)


def nearest(ref: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """Index of the turn whose outer line in ``ref`` is closest to ``rad`` (``-1`` where NaN)."""
    d = np.where(np.isfinite(ref), np.abs(ref - rad), np.inf)
    return np.where(np.isfinite(rad) & np.isfinite(d).any(0), d.argmin(0), -1)


def judge(
    ref: np.ndarray,
    start: float,
    path: np.ndarray,
    end: float,
    outside: float = 14.0,
    min_run: int | None = None,
    inner: np.ndarray | None = None,
    given: np.ndarray | None = None,
    line: bool = False,
) -> dict[str, Any]:
    """Evaluate a one-turn tracked ``path`` and ``end`` radius against reference outer lines ``ref``."""
    K, C = ref.shape
    at0 = None if inner is None else inner[:, :1]

    def _who(a: np.ndarray, b: np.ndarray, inn: np.ndarray | None) -> np.ndarray:
        return nearest(a, b) if line else owner(a, b, outside, inn)

    r0 = int(_who(ref[:, :1], np.array([start]), at0)[0])
    if r0 < 0:
        return dict(turn=r0, judgeable=False)
    nxt = r0 + 1
    ok = nxt < K and np.isfinite(ref[nxt, 0]) and float(np.isfinite(ref[r0]).mean()) > 0.9
    if not ok:
        return dict(turn=r0, judgeable=False)

    own = _who(ref, path, inner)
    miss_mask = ~np.isfinite(ref[r0])
    own = np.where(miss_mask, r0, own)
    run = min_run or int(np.ceil(5 * C / 360))
    g = np.ones(C, dtype=bool) if given is None else np.asarray(given, dtype=bool)
    own_g = own[g]

    lab: list[int] = []
    i = 0
    while i < len(own_g):
        j = i
        while j < len(own_g) and own_g[j] == own_g[i]:
            j += 1
        if own_g[i] != AIR and (j - i >= run or not lab) and (not lab or lab[-1] != own_g[i]):
            lab.append(int(own_g[i]))
        i = j

    e_turn = int(_who(ref[:, :1], np.array([end]), at0)[0]) if np.isfinite(end) else -1
    near = (np.abs(path - ref[r0]) <= outside)[g & ~miss_mask]
    return dict(
        turn=r0,
        judgeable=True,
        correct=bool(e_turn == nxt),
        share_on=float((own_g == r0).mean()) if len(own_g) else 0.0,
        share_near=float(near.mean()) if len(near) else 0.0,
        jumps=max(len(lab) - 1, 0),
        end_turn=e_turn,
    )


def merges(
    paths: list[np.ndarray] | np.ndarray,
    starts_turn: list[int] | np.ndarray,
    close: float = 5.0,
) -> tuple[int, list[int]]:
    """Count pairs of tracks starting on distinct turns that approach closer than ``close``."""
    n = 0
    bad: set[int] = set()
    for a in range(len(paths)):
        for b in range(a + 1, len(paths)):
            if (
                starts_turn[a] != starts_turn[b]
                and starts_turn[a] >= 0
                and starts_turn[b] >= 0
                and np.nanmin(np.abs(paths[a] - paths[b]), initial=1e9) < close
            ):
                n += 1
                bad |= {a, b}
    return n, sorted(bad)


def fold(truth: np.ndarray, C: int) -> np.ndarray:
    """Resample reference turn radii ``truth`` (``K x N``) onto ``C`` column centres."""
    _, N = truth.shape
    x = (np.arange(C) + 0.5) * N / C - 0.5
    i = np.floor(x).astype(int)
    f = x - i
    a = truth[:, np.clip(i, 0, N - 1)]
    b = truth[:, np.clip(i + 1, 0, N - 1)]
    return (1.0 - f) * a + f * b


def line_error(ref: np.ndarray, O: np.ndarray, tol: float = 12.0) -> dict[str, Any]:
    """Align placed outer turns ``O`` to ``ref`` over shifts ``-2..2`` and report hit/misassignment shares."""
    K, _ = ref.shape
    has = np.isfinite(ref)
    denom = max(int(has.sum()), 1)
    best: tuple[int, float, np.ndarray] | None = None
    for s in range(-2, 3):
        k = np.arange(K)
        j = k + s
        ok = (j >= 0) & (j < len(O))
        d = np.full(ref.shape, np.inf)
        d[ok] = np.abs(O[j[ok]] - ref[k[ok]])
        d = np.where(np.isfinite(d), d, np.inf)
        hit = (d <= tol) & has
        v = float(hit.sum() / denom)
        if best is None or v > best[1]:
            best = (s, v, d)
    assert best is not None
    s_best, v_best, d_best = best
    other = np.zeros(ref.shape, dtype=bool)
    for j in range(len(O)):
        for k in range(K):
            if j != k + s_best:
                other[k] |= np.isfinite(O[j]) & (np.abs(O[j] - ref[k]) <= tol) & ~(d_best[k] <= tol)
    return dict(
        shift=int(s_best),
        within=v_best,
        on_other=float((other & has).sum() / denom),
    )


def support(
    p: np.ndarray,
    e: float,
    others: list[tuple[np.ndarray, float]],
    need: int,
    tol: float = 25.0,
) -> tuple[np.ndarray, bool]:
    """Columns and end position where at least ``need`` replicate tracks agree within ``tol``."""
    if not len(others):
        return np.zeros(len(p), dtype=bool), False
    a = np.array([
        np.isfinite(q)
        & np.isfinite(p)
        & (np.abs(np.where(np.isfinite(q), q, 1e9) - np.where(np.isfinite(p), p, -1e9)) <= tol)
        for q, _ in others
    ]).sum(0)
    b = sum(
        bool(np.isfinite(f) and np.isfinite(e) and abs(f - e) <= tol)
        for _, f in others
    )
    return a >= need, b >= need
