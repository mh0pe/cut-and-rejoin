"""Row-by-row papyrus sheet identity, inner-face routing, fibre ribbons, and rim/gap auditing.

Provides seven pure-NumPy/SciPy geometric and textural verification tools:
- ``frame``: axial-slice smoothing-spline coordinate frames ``(t, l, d)`` that
  preserve axial fibre texture without mixing z slices.
- ``straighten``: 3D chart-normal surface resampling (pure geometry, zero
  internal dataset or guard coupling).
- ``follow``: bidirectional dynamic-programming inner-face routing with rival
  sheet margins and multi-band surface composition.
- ``fibres``: axial-fibre landmark ribbon tracking, ribbon-aligned high-pass
  cross-boundary correlation, displaced-papyrus chance calibration, and
  orthogonal fibre-direction profiling.
- ``identity``: row-by-row sheet attribution combining fibre-ribbon continuity
  with local depth-profile classification (inner face, bared outer layer,
  papyrus on both sides, or explicit gap/missing failure reasons).
- ``gap``: dual-scan phase-correlation alignment, Otsu material segmentation,
  mount/case/liner filtering, planted-sheet positive controls, and rim material
  verdicts.
- ``rim``: bidirectional outer-face tracking into a rim window, cross-band
  surface chaining, and layered-papyrus vs thin-film classification.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
    map_coordinates,
    uniform_filter,
    uniform_filter1d,
)
from scipy.spatial import cKDTree

# follow constants
MOVE = 0.5
FULL = 0.5
LEAST = 0.3
FOLLOW_OTHER = 12

# fibres constants
STEP = 4
PIECE = (31, 9)
EVERY = 6
SEARCH = (2, 2)
MEMORY = 3
CLOSE = (9, 5)
ENOUGH = 0.4
SLACK = (2, 1)
FINE = 15
CHANCE = 99
AWAY = (-80, -64, -48, 48, 64, 80)
DEEP = (-36, -30, -24, -18, 18, 24, 30, 36)
FIBRE_REACH = 44
_HALF = (PIECE[0] // 2, PIECE[1] // 2)

# gap constants
THIN = 65.0
NEAR = 150.0
GAP_REACH = 160.0
EDGE = 60.0
RUN = 4
SHEET = 160.0
GAP_SAME = 3
NOTHING, PAPYRUS, ALONE, MASKED, BUILT = range(5)
GAP_OTHER = MASKED
WALL: dict[str, float | int] = dict(window=15, mean=118.0, spread=22.0, least=5000)
SOLID = 500.0
ROUGH = 65.0
LINER: dict[str, float | int] = dict(rows=200, deep=5, least=300, spread=0.14)

# rim constants
SHARE = 0.25
MARGIN = 12.0
RIM_SAME = 3
NEXT = 6
FILM = 8
LAYERS = 0.12


# ---------------------------------------------------------------------------
# Axial-slice smoothing-spline ruler frame (frame.py)
# ---------------------------------------------------------------------------


def frame_curve(
    yx: np.ndarray,
    inward: np.ndarray | tuple[float, float] | list[float],
    smooth: float = 1.0,
    extend: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Points and inward unit normals sampled every voxel along a smoothing spline through ``yx``."""
    pts_in = np.asarray(yx, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts_in, axis=0).T))])
    k_deg = min(3, len(s) - 1)
    fit = [UnivariateSpline(s, pts_in[:, k], k=k_deg, s=len(s) * smooth**2 / 2.0) for k in range(2)]
    fine = np.linspace(0.0, float(s[-1]), int(20 * s[-1]) + 1)
    p = np.stack([f(fine) for f in fit], axis=1)
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.interp(np.arange(0, int(length[-1]) + 1), length, fine)
    p = np.stack([f(at) for f in fit], axis=1)
    g = np.stack([f.derivative()(at) for f in fit], axis=1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    a_ext, b_ext = extend
    if a_ext:
        p = np.concatenate([p[0] - np.arange(a_ext, 0, -1)[:, None] * g[0], p])
        g = np.concatenate([np.repeat(g[:1], a_ext, axis=0), g])
    if b_ext:
        p = np.concatenate([p, p[-1] + np.arange(1, b_ext + 1)[:, None] * g[-1]])
        g = np.concatenate([g, np.repeat(g[-1:], b_ext, axis=0)])
    n = np.stack([g[:, 1], -g[:, 0]], axis=1)
    if np.median(n @ np.asarray(inward, dtype=float)) < 0:
        n = -n
    return p, n


def straighten_frame(
    volume: np.ndarray,
    origin: np.ndarray | tuple[int, int, int] | list[int],
    points: np.ndarray,
    normals: np.ndarray,
    rows: np.ndarray | list[int] | range,
    depths: np.ndarray,
) -> np.ndarray:
    """Resample native z slices ``rows`` bilinearly in the ``(t, l, d)`` spline frame (NaN outside)."""
    depths_f = np.asarray(depths, dtype=float)
    orig = np.asarray(origin, dtype=float)
    q = points[:, None, :] + depths_f[None, :, None] * normals[:, None, :] - orig[1:]
    c = np.moveaxis(q, -1, 0)
    rows_list = list(rows)
    out = np.empty((len(rows_list),) + q.shape[:2], dtype=np.float32)
    z0 = int(orig[0])
    for i, z in enumerate(rows_list):
        idx = int(z) - z0
        if idx < 0 or idx >= len(volume):
            out[i] = np.nan
        else:
            out[i] = map_coordinates(
                np.asarray(volume[idx], dtype=np.float32),
                c,
                order=1,
                mode="constant",
                cval=np.nan,
            )
    return out


def frame_locate(
    points: np.ndarray,
    normals: np.ndarray,
    l: Any,
    d: Any,
) -> np.ndarray:
    """Convert frame coordinates ``(l, d)`` back to native ``(y, x)`` coordinates."""
    l_arr = np.asarray(l, dtype=float)
    k = np.arange(len(points))
    p = np.stack([np.interp(l_arr, k, points[:, i]) for i in range(2)], axis=-1)
    n = np.stack([np.interp(l_arr, k, normals[:, i]) for i in range(2)], axis=-1)
    return p + np.asarray(d, dtype=float)[..., None] * n


def frame_place(
    points: np.ndarray,
    normals: np.ndarray,
    yx: np.ndarray,
    reach: float = 80.0,
) -> np.ndarray:
    """Project native ``(y, x)`` points onto frame coordinates ``(l, d)`` within ``reach`` voxels."""
    yx_2d = np.atleast_2d(np.asarray(yx, dtype=float))
    dist, k = cKDTree(points).query(yx_2d, distance_upper_bound=reach)
    out = np.full((len(yx_2d), 2), np.nan)
    ok = np.isfinite(dist)
    v = yx_2d[ok] - points[k[ok]]
    out[ok, 0] = k[ok]
    out[ok, 1] = np.einsum("ij,ij->i", v, normals[k[ok]])
    end = (k == 0) | (k == len(points) - 1)
    out[end] = np.nan
    return out


# ---------------------------------------------------------------------------
# 3D chart-normal surface resampling (straighten.py, zero guard coupling)
# ---------------------------------------------------------------------------


def chart_grid(path: str | Path) -> np.ndarray:
    """Load masked ``(mask, xyz)`` chart archive as ``(H, W, 3)`` ``(z, y, x)`` array (NaN outside)."""
    with np.load(path, allow_pickle=False) as m:
        mask = m["mask"]
        xyz = m["xyz"]
    x = np.full(mask.shape + (3,), np.nan, dtype=float)
    x[mask] = xyz[:, ::-1]
    return x


def chart_normals(
    x: np.ndarray,
    towards: np.ndarray | tuple[float, float, float] | list[float] = (0.0, 1.0, 0.0),
    sigma: float = 3.0,
) -> np.ndarray:
    """Compute smoothed unit surface normals oriented so ``towards`` has non-negative median projection."""
    w = np.isfinite(x[..., 0]).astype(float)
    f = np.where(np.isfinite(x), x, 0.0)
    g = np.stack(
        [
            gaussian_filter(f[..., k], sigma) / np.maximum(gaussian_filter(w, sigma), 1e-6)
            for k in range(3)
        ],
        axis=-1,
    )
    g[w == 0] = np.nan
    n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    proj = np.nanmedian(n @ np.asarray(towards, dtype=float))
    return -n if proj < 0 else n


def straighten_chart(
    volume: np.ndarray,
    origin: np.ndarray | tuple[float, float, float] | list[float],
    x: np.ndarray,
    n: np.ndarray,
    depths: np.ndarray,
) -> np.ndarray:
    """Resample 3D ``volume`` at signed ``depths`` along chart normals ``n`` from ``x``."""
    v = np.asarray(volume, dtype=np.float32)
    orig = np.asarray(origin, dtype=float)

    def _coords(d: float) -> np.ndarray:
        return np.moveaxis(np.nan_to_num(x + float(d) * n - orig, nan=-1e3), -1, 0)

    return np.stack(
        [map_coordinates(v, _coords(d), order=1, mode="constant", cval=0.0) for d in depths]
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Bidirectional inner-face DP router (follow.py)
# ---------------------------------------------------------------------------


def follow_bands(
    volume: np.ndarray,
    half: int = 4,
    every: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``volume`` over ``2*half + 1`` columns at centres spaced by ``every``."""
    centres = np.arange(half, volume.shape[1] - half, every)
    m = uniform_filter1d(volume.astype(np.float32), 2 * half + 1, axis=1, mode="nearest")[:, centres]
    return uniform_filter1d(m, 3, axis=0, mode="nearest"), centres


def row_cost(e: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(e), 1.0 - np.clip(np.nan_to_num(e) / FULL, -1.0, 1.0), 2.0).astype(
        np.float32
    )


def sides(profile: np.ndarray, reach: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Mean brightness over ``reach`` depths before and after each depth."""
    n = profile.shape[-1]
    c = np.cumsum(
        np.concatenate([np.zeros(profile.shape[:-1] + (1,), dtype=np.float64), profile], axis=-1),
        axis=-1,
    )
    before = np.full(profile.shape, np.nan, dtype=np.float32)
    after = np.full(profile.shape, np.nan, dtype=np.float32)
    k = np.arange(reach, n - reach)
    if len(k):
        before[..., k] = (c[..., k] - c[..., k - reach]) / reach
        after[..., k] = (c[..., k + 1 + reach] - c[..., k + 1]) / reach
    return before, after


def edge(profile: np.ndarray, air: float, papyrus: float, reach: int = 3) -> np.ndarray:
    """Normalized papyrus-to-air brightness drop across each depth."""
    before, after = sides(profile, reach)
    return (before - after) / (papyrus - air)


def faces_in_row(
    profile: np.ndarray,
    air: float,
    papyrus: float,
    least: float = LEAST,
    apart: int = 5,
) -> list[int]:
    """Detect non-overlapping papyrus-to-gap inner-face depths in a 1D depth profile."""
    before, after = sides(np.asarray(profile, dtype=float))
    e = np.nan_to_num((before - after) / (papyrus - air), nan=-1.0)
    middle = (air + papyrus) / 2.0
    face = (e >= least) & (np.nan_to_num(before) > middle) & (np.nan_to_num(after, nan=1e9) < middle)
    top = np.nonzero((e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:]) & face[1:-1])[0] + 1
    kept: list[int] = []
    for i in top[np.argsort(-e[top], kind="stable")]:
        if all(abs(int(i) - j) >= apart for j in kept):
            kept.append(int(i))
    return sorted(kept)


def sweep(cost: np.ndarray, start_depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic-programming forward cost and predecessor-step table from ``start_depth`` at row 0."""
    n = cost.shape[1]
    total = np.full(cost.shape, np.inf, dtype=np.float32)
    came = np.zeros(cost.shape, dtype=np.int8)
    total[0, start_depth] = cost[0, start_depth]
    big = np.full(1, np.inf, dtype=np.float32)
    steps = np.array([0, -1, 1], dtype=np.int8)
    cols = np.arange(n)
    for t in range(1, len(cost)):
        p = total[t - 1]
        o = np.stack([p, np.concatenate([big, p[:-1]]) + MOVE, np.concatenate([p[1:], big]) + MOVE])
        j = o.argmin(0)
        total[t] = cost[t] + o[j, cols]
        came[t] = steps[j]
    return total, came


def route(came: np.ndarray, end_depth: int) -> np.ndarray:
    """Backtrack optimal depth per row ending at ``end_depth``."""
    r = np.empty(len(came), dtype=int)
    r[-1] = end_depth
    for t in range(len(came) - 1, 0, -1):
        r[t - 1] = r[t] + int(came[t, r[t]])
    return r


def connect(
    e: np.ndarray,
    tops: list[int],
    bottoms: list[int],
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Pairwise optimal route costs and trajectories from ``tops`` (row 0) to ``bottoms`` (last row)."""
    c = row_cost(e)
    table = np.full((len(tops), len(bottoms)), np.inf, dtype=float)
    routes: dict[tuple[int, int], np.ndarray] = {}
    for i, a in enumerate(tops):
        total, came = sweep(c, a)
        for j, b in enumerate(bottoms):
            table[i, j] = float(total[-1, b])
            routes[i, j] = route(came, b)
    return table, routes


def match(
    table: np.ndarray,
    tops: list[int] | np.ndarray,
    bottoms: list[int] | np.ndarray,
    other: int = FOLLOW_OTHER,
) -> list[dict[str, Any]]:
    """Match each top face to its best bottom partner and compute rival-sheet cost margins."""
    tops_a, bottoms_a = np.asarray(tops), np.asarray(bottoms)
    out: list[dict[str, Any]] = []

    def _least(vals: np.ndarray) -> float:
        return float(vals.min()) if len(vals) else np.inf

    for i, row in enumerate(table):
        j = int(np.argmin(row))
        rec: dict[str, Any] = dict(
            partner=j,
            cost=float(row[j]),
            outward=_least(row[bottoms_a <= bottoms_a[j] - other]),
            inward=_least(row[bottoms_a >= bottoms_a[j] + other]),
            intruder=_least(table[np.abs(tops_a - tops_a[i]) >= other, j]),
        )
        rec["margin"] = min(rec["outward"], rec["inward"], rec["intruder"]) - rec["cost"]
        out.append(rec)
    return out


def follow_faces(
    volume: np.ndarray,
    air: float,
    papyrus: float,
    own: np.ndarray | float,
    rows: int = 8,
    near: int = 6,
) -> list[dict[str, Any]]:
    """Follow inner faces starting near ``own`` across all bands of ``volume``."""
    m, centres = follow_bands(volume)
    e = edge(m, air, papyrus)
    own_arr = np.broadcast_to(np.asarray(own, dtype=float), (volume.shape[1],))
    out: list[dict[str, Any]] = []
    for j, c in enumerate(centres):
        tops = faces_in_row(m[:rows, j].mean(0), air, papyrus)
        ends = faces_in_row(m[-rows:, j].mean(0), air, papyrus)
        rec: dict[str, Any] = dict(column=int(c), first=tops, last=ends, start=None)
        out.append(rec)
        close = [i for i, f in enumerate(tops) if abs(f - own_arr[c]) <= near]
        if not close:
            continue
        i = min(close, key=lambda k: abs(tops[k] - own_arr[c]))
        rec["start"] = tops[i]
        if ends:
            table, routes = connect(e[:, j], tops, ends)
            q = match(table, tops, ends)[i]
            rt = routes[i, q["partner"]]
            rec.update(
                q,
                end=ends[q["partner"]],
                route=rt,
                strength=np.nan_to_num(e[np.arange(len(e)), j, rt]),
            )
    return out


def compose(
    records: list[dict[str, Any]],
    shape: tuple[int, int],
    margin: float,
    share: float,
    step: int = 8,
    bridge: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble passing band routes into a 2D surface ``(nt, nl)`` and ``followed`` column mask."""
    nt, nl = shape
    good = [
        r
        for r in records
        if r["start"] is not None
        and "route" in r
        and r["margin"] >= margin
        and r["cost"] <= share * nt
    ]
    kept = []
    for r in good:
        neighbors = [q for q in good if q is not r and abs(q["column"] - r["column"]) <= 8]
        if not neighbors or max(float(np.mean(np.abs(q["route"] - r["route"]) <= step)) for q in neighbors) >= 0.75:
            kept.append(r)

    f = np.full((nt, nl), np.nan, dtype=float)
    followed = np.zeros(nl, dtype=bool)
    for a, b in zip(kept[:-1], kept[1:]):
        x, y = int(a["column"]), int(b["column"])
        if 0 < y - x <= bridge:
            w = (np.arange(x, y + 1) - x) / (y - x)
            f[:, x : y + 1] = a["route"][:, None] * (1.0 - w) + b["route"][:, None] * w
            if y - x <= 4:
                followed[x : y + 1] = True
    return f, followed


# ---------------------------------------------------------------------------
# Axial-fibre landmark ribbons & cross-boundary correlation (fibres.py)
# ---------------------------------------------------------------------------


def slices(
    volume: np.ndarray,
    air: float,
    papyrus: float,
    step: int = STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``volume`` in ``step``-row axial slabs and extract interior papyrus masks."""
    n = len(volume) // step
    v = np.nan_to_num(np.asarray(volume[: n * step], dtype=np.float32), nan=air).reshape(
        (n, step) + volume.shape[1:]
    )
    v = gaussian_filter(v, (0.0, 0.0, 0.6, 0.6))
    solid = v.min(1) > (air + papyrus) / 2.0
    pad = [(8, 8), (8, 8)]
    whole = [binary_closing(np.pad(m, pad), np.ones(CLOSE))[8:-8, 8:-8] for m in solid]
    eroded = np.stack([binary_erosion(m, np.ones((5, 3))) for m in whole]).astype(np.float32)
    return v.mean(1), eroded


def _curve_interp(at: np.ndarray, l: np.ndarray, d: np.ndarray) -> np.ndarray:
    k = np.argsort(l, kind="stable")
    return np.interp(at, l[k], d[k])


def flat_pieces(
    s: np.ndarray,
    inside: np.ndarray,
    l: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sliding ``PIECE`` windows along slice ``s`` straightened around curve ``(l, d)``."""
    x = np.arange(-_HALF[0], s.shape[0] + _HALF[0])
    y = _curve_interp(x, l, d)[:, None] + np.arange(-FIBRE_REACH - _HALF[1], FIBRE_REACH + _HALF[1] + 1)
    at = [np.broadcast_to(x[:, None], y.shape), y]
    return tuple(  # type: ignore[return-value]
        sliding_window_view(map_coordinates(im, at, order=1, mode="constant", cval=0.0), PIECE)
        for im in (s, inside)
    )


def _compare_pieces(
    p: np.ndarray,
    wp: np.ndarray,
    q: np.ndarray,
    wq: np.ndarray,
    along_only: bool,
) -> np.ndarray:
    w = wp * wq
    n = w.sum((-2, -1))
    if along_only:
        k = np.maximum(w.sum(-2, keepdims=True), 1e-6)
        a = p - (w * p).sum(-2, keepdims=True) / k
        b = q - (w * q).sum(-2, keepdims=True) / k
    else:
        k = np.maximum(n, 1e-6)[..., None, None]
        a = p - (w * p).sum((-2, -1), keepdims=True) / k
        b = q - (w * q).sum((-2, -1), keepdims=True) / k
    r = (w * a * b).sum((-2, -1)) / np.sqrt(
        np.maximum((w * a * a).sum((-2, -1)) * (w * b * b).sum((-2, -1)), 1e-3)
    )
    return np.where(n >= ENOUGH * PIECE[0] * PIECE[1], r, np.nan)


def _parabola_top(r: np.ndarray, axis_values: np.ndarray) -> np.ndarray:
    k = np.nanargmax(np.where(np.isfinite(r), r, -9.0), axis=-1)
    i = np.clip(k, 1, r.shape[-1] - 2)
    y0, y1, y2 = (
        np.take_along_axis(np.nan_to_num(r, nan=-1.0), (i + s)[..., None], axis=-1)[..., 0]
        for s in (-1, 0, 1)
    )
    c = y0 - 2.0 * y1 + y2
    shift_sub = np.where(
        (c < -1e-6) & (k == i),
        np.clip(0.5 * (y0 - y2) / np.where(c < -1e-6, c, -1.0), -0.5, 0.5),
        0.0,
    )
    return axis_values[k] + shift_sub


def _weighted_mean(pieces: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    w = np.sum([b for _, b in pieces], axis=0)
    return np.sum([a * b for a, b in pieces], axis=0) / np.maximum(w, 1e-6), w / len(pieces)


def _pick_pieces(
    views: tuple[np.ndarray, np.ndarray],
    l_idx: np.ndarray,
    d_idx: np.ndarray | int,
) -> tuple[np.ndarray, np.ndarray]:
    n = views[0].shape[0]
    k = np.clip(l_idx, 0, n - 1)
    valid = ((l_idx >= 0) & (l_idx < n))[..., None, None]
    return views[0][k, d_idx], views[1][k, d_idx] * valid


def ribbon(
    s: np.ndarray,
    inside: np.ndarray,
    l_start: np.ndarray,
    d_start: np.ndarray,
) -> dict[str, np.ndarray]:
    """Track overlapping papyrus pieces from ``(l_start, d_start)`` in slice 0 across all slices."""
    l = np.asarray(l_start, dtype=float).copy()
    d = np.asarray(d_start, dtype=float).copy()
    L, D = [l.copy()], [d.copy()]
    x = np.arange(-SEARCH[0], SEARCH[0] + 1)
    y = np.arange(-SEARCH[1], SEARCH[1] + 1)
    k = np.arange(len(l))
    past: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, len(s)):
        at = np.rint(l).astype(int)
        past = (past + [_pick_pieces(flat_pieces(s[i - 1], inside[i - 1], l, d), at, FIBRE_REACH)])[-MEMORY:]
        p, wp = _weighted_mean(past)
        q, wq = _pick_pieces(
            flat_pieces(s[i], inside[i], l, d),
            at[:, None, None] + x[:, None],
            FIBRE_REACH + y[None, :],
        )
        r = _compare_pieces(p[:, None, None], wp[:, None, None], q, wq, False)
        best = np.where(np.isfinite(r), r, -9.0).reshape(len(l), -1)
        a, b = np.unravel_index(best.argmax(1), (len(x), len(y)))
        trust = np.clip(best.max(1), 0.0, 1.0) ** 4
        soft = gaussian_filter1d(trust, 2.0, mode="nearest") + 1e-6
        l = l + gaussian_filter1d(trust * _parabola_top(r[k, :, b], x), 2.0, mode="nearest") / soft
        d = d + gaussian_filter1d(trust * _parabola_top(r[k, a, :], y), 2.0, mode="nearest") / soft
        L.append(l.copy())
        D.append(d.copy())
    return dict(l=np.array(L), d=np.array(D))


def ribbon_back(s: np.ndarray, inside: np.ndarray, r: dict[str, np.ndarray]) -> np.ndarray:
    """Round-trip consistency check: track ``r`` backward and return endpoint drift in voxels."""
    q = ribbon(s[::-1], inside[::-1], r["l"][-1], r["d"][-1])
    return np.hypot(q["l"][-1] - r["l"][0], q["d"][-1] - r["d"][0])


def unroll_ribbon(
    s: np.ndarray,
    inside: np.ndarray,
    r: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample ``(s, inside)`` onto ribbon-following material coordinates ``(slice, u, depth)``."""
    start_l = r["l"][0]
    u = np.arange(np.ceil(start_l.min()), np.floor(start_l.max()) + 1)
    deep = np.arange(-FIBRE_REACH, FIBRE_REACH + 1)
    out = [np.empty((len(s), len(u), len(deep)), dtype=np.float32) for _ in range(2)]
    for i in range(len(s)):
        l_i = np.interp(u, start_l, r["l"][i])
        d_i = np.interp(u, start_l, r["d"][i])
        at = [np.broadcast_to(l_i[:, None], out[0][i].shape), d_i[:, None] + deep]
        for o, im in zip(out, (s, inside)):
            o[i] = map_coordinates(im[i], at, order=1, mode="constant", cval=0.0)
    return out[0], out[1], u


def fine_fibres(m: np.ndarray, w: np.ndarray, width: int = FINE) -> np.ndarray:
    """High-pass filter ``m`` along the roll within papyrus weight mask ``w``."""

    def _box(x: np.ndarray) -> np.ndarray:
        return uniform_filter1d(x, width, axis=1, mode="constant", cval=0.0)

    return np.where(w > 0, m - _box(m * w) / np.maximum(_box(w), 1e-3), 0.0).astype(np.float32)


def blocks(
    m: np.ndarray,
    w: np.ndarray,
    size: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Papyrus-weighted ``size``-slice means before and after each interior boundary."""
    x = np.arange(size, len(m) - size + 1)
    zero = np.zeros((1,) + m.shape[1:], dtype=np.float32)
    cw = np.concatenate([zero, np.cumsum(w, axis=0)])
    cm = np.concatenate([zero, np.cumsum(m * w, axis=0)])
    out: list[np.ndarray] = []
    for first in (x - size, x):
        have = cw[first + size] - cw[first]
        out += [(cm[first + size] - cm[first]) / np.maximum(have, 1e-3), have / size]
    return out, x


def agreement(
    sides_blk: list[np.ndarray],
    width: int,
    shift_u: int = 0,
    deep: int = 0,
) -> np.ndarray:
    """Fibre correlation across each boundary over ``width``-voxel strips at displacement ``(shift_u, deep)``."""
    p, wp, q, wq = sides_blk
    n, nu, nd = p.shape
    out = np.full((n, nu), np.nan, dtype=float)
    half = PIECE[1] // 2
    a, b = max(-shift_u, 0), nu - max(shift_u, 0)
    c0, c1 = FIBRE_REACH - half + deep, FIBRE_REACH + half + 1 + deep
    if n == 0 or b - a < 3 or c0 < 0 or c1 > nd:
        return out
    core = slice(FIBRE_REACH - half, FIBRE_REACH + half + 1)
    moved_sl = slice(c0, c1)
    p_c, wp_c = p[:, a:b, core], wp[:, a:b, core]
    q_c = q[:, a + shift_u : b + shift_u, moved_sl]
    v = wp_c * wq[:, a + shift_u : b + shift_u, moved_sl]

    def _box(x: np.ndarray) -> np.ndarray:
        return uniform_filter1d(x, width, axis=1, mode="constant", cval=0.0) * width

    c = _box(v)
    k = np.maximum(c, 1e-3)
    sp, sq = _box(v * p_c), _box(v * q_c)
    num = (_box(v * p_c * q_c) - sp * sq / k).sum(-1)
    den = np.maximum((_box(v * p_c * p_c) - sp * sp / k).sum(-1), 0.0) * np.maximum(
        (_box(v * q_c * q_c) - sq * sq / k).sum(-1), 0.0
    )
    out[:, a:b] = np.where(
        c.sum(-1) >= ENOUGH * width * PIECE[1],
        num / np.sqrt(np.maximum(den, 1e-3)),
        np.nan,
    )
    return out


def nearby(
    sides_blk: list[np.ndarray],
    width: int,
    shift_u: int = 0,
    deep: int = 0,
) -> np.ndarray:
    """Best cross-boundary fibre agreement within ``±SLACK`` around ``(shift_u, deep)``."""
    best: np.ndarray | None = None
    for dx in range(-SLACK[0], SLACK[0] + 1):
        for dy in range(-SLACK[1], SLACK[1] + 1):
            r = agreement(sides_blk, width, shift_u + dx, deep + dy)
            best = r if best is None else np.fmax(best, r)
    assert best is not None
    return best


def across(
    m: np.ndarray,
    w: np.ndarray,
    size: int,
    width: int,
    away: tuple[int, ...] = AWAY,
    deep: tuple[int, ...] = DEEP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cross-boundary fibre continuity along the ribbon and on displaced null controls."""
    sides_blk, x = blocks(fine_fibres(m, w), w, size)
    none = np.zeros((0, len(x), m.shape[1]), dtype=float)
    along = np.array([nearby(sides_blk, width, shift_u=k) for k in away]) if len(away) else none
    other = np.array([nearby(sides_blk, width, deep=k) for k in deep]) if len(deep) else none
    return nearby(sides_blk, width), along, other, x


def chance_limit(
    along: np.ndarray,
    other: np.ndarray,
    level: float = CHANCE,
    least: int = 200,
) -> float:
    """Null agreement threshold at ``level`` percentile across along-roll and cross-sheet displacements."""
    pools = [np.asarray(c)[np.isfinite(c)] for c in (along, other)]
    return max(float(np.percentile(c, level)) if len(c) >= least else np.inf for c in pools)


def fibre_direction(
    volume: np.ndarray,
    face: np.ndarray,
    air: float,
    papyrus: float,
    depths: np.ndarray = np.arange(0, 25),
    smooth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fibre anisotropy index ``(+1 axial, -1 roll)`` and solid-papyrus share vs offset from ``face``."""
    v = np.nan_to_num(np.asarray(volume, dtype=np.float32), nan=air)
    nt, nl, _ = v.shape
    f = np.asarray(face, dtype=float)
    known = np.isfinite(f)
    t, l = np.mgrid[0:nt, 0:nl]
    index = np.full(len(depths), np.nan, dtype=float)
    share = np.zeros(len(depths), dtype=float)
    for i, k in enumerate(depths):
        p = map_coordinates(v, [t, l, np.where(known, f - k, -9.0)], order=1, mode="constant", cval=air)
        solid = binary_erosion((gaussian_filter(p, 1.0) > (air + papyrus) / 2.0) & known, np.ones((3, 3)))
        share[i] = float(solid.sum() / max(int(known.sum()), 1))
        if int(solid.sum()) < 100:
            continue
        g = gaussian_filter(p, smooth)
        a, b = np.gradient(g)
        along_t = float(np.mean(a[solid] ** 2))
        along_l = float(np.mean(b[solid] ** 2))
        index[i] = (along_l - along_t) / max(along_l + along_t, 1e-9)
    return index, share


def ribbon_offset(r: dict[str, np.ndarray], face: np.ndarray) -> np.ndarray:
    """Signed distance from each ribbon piece to traced inner ``face`` (positive when ribbon is outward)."""
    n = len(r["l"])
    f = np.asarray(face, dtype=float)[: n * STEP].reshape(n, STEP, -1).mean(1)
    k = np.rint(r["l"]).astype(int)
    ok = (k >= 0) & (k < f.shape[1])
    g = np.full(k.shape, np.nan, dtype=float)
    idx = np.broadcast_to(np.arange(n)[:, None], k.shape)
    g[ok] = f[idx[ok], k[ok]]
    return g - r["d"]


# ---------------------------------------------------------------------------
# Row-by-row sheet identity attribution (identity.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """Pre-registered geometric and statistical thresholds for sheet-identity attribution."""

    width: int = 73
    size: int = 6
    chance: float = 99.0
    depths: tuple[int, ...] = (14, 10, 18)
    beside: int = 12
    bared: int = 5
    thick: int = 24
    gap: int = 5


def beside(
    profile: np.ndarray,
    air: float,
    papyrus: float,
    column: int,
    start_d: float,
    reach: int,
    move_lim: float = 1.0,
    stop: int = 8,
) -> np.ndarray:
    """Trace an inner face laterally from ``(column, start_d)`` in one ``(l, d)`` slice."""
    e = np.nan_to_num(edge(profile, air, papyrus), nan=-1.0)
    out = np.full(len(profile), np.nan, dtype=float)
    out[column] = start_d
    for step_dir in (1, -1):
        d_curr, blind = float(start_d), 0
        for c in range(column + step_dir, column + step_dir * (reach + 1), step_dir):
            if not (0 <= c < len(profile)):
                break
            k = np.arange(max(int(round(d_curr)) - 2, 0), min(int(round(d_curr)) + 3, profile.shape[1]))
            w = e[c, k] - 0.05 * np.abs(k - d_curr)
            best_idx = int(w.argmax())
            if e[c, k[best_idx]] >= LEAST:
                d_curr = d_curr + float(np.clip(k[best_idx] - d_curr, -move_lim, move_lim))
                blind = 0
            else:
                blind += 1
            if blind > stop:
                out[c - step_dir * stop : c + step_dir : step_dir] = np.nan
                break
            out[c] = d_curr
    return out


def level_of(displaced: dict[str, dict[str, np.ndarray]], chance: float, least: int = 200) -> float:
    """Aggregate null agreement threshold across all sheets' displaced controls."""
    pools = [
        np.concatenate(
            [d[k][..., ::EVERY].ravel() for d in displaced.values()] or [np.zeros(0, dtype=float)]
        )
        for k in ("along", "other")
    ]
    return chance_limit(pools[0], pools[1], level=chance, least=least)


def sheet_ribbons(
    volume: np.ndarray,
    air: float,
    papyrus: float,
    faces: dict[str, np.ndarray],
    rule: Rule = Rule(),
    level: float | None = None,
) -> dict[str, Any]:
    """Build multi-depth fibre ribbons and null calibrations for each candidate start face."""
    s, inside = slices(volume, air, papyrus)
    half = PIECE[0] // 2
    out: dict[str, list[dict[str, Any]]] = {}
    displaced: dict[str, dict[str, np.ndarray]] = {}
    for name, f_in in faces.items():
        f = np.asarray(f_in, dtype=float)
        l = np.arange(half, volume.shape[1] - half, EVERY)
        l = l[np.isfinite(f[l])]
        if len(l) < 3:
            continue
        out[name] = []
        for i, depth in enumerate(rule.depths):
            r = ribbon(s, inside, l, f[l] - depth)
            m, w, u = unroll_ribbon(s, inside, r)
            use_chance = level is None and i == 0
            run, along, other, x = across(
                m,
                w,
                rule.size,
                rule.width,
                *(() if use_chance else ((), ())),
            )
            out[name].append(dict(depth=depth, ribbon=r, u=u, run=run, boundary=x))
            if use_chance:
                displaced[name] = dict(along=along, other=other)
    if level is None:
        level = level_of(displaced, rule.chance)
    return dict(level=level, displaced=displaced, ribbons=out, mean=s, middle=(air + papyrus) / 2.0)


def at_column(q: dict[str, Any], column: Any, values: np.ndarray) -> np.ndarray:
    """Sample ribbon boundary ``values`` at ``column`` across boundaries ``0..n``."""
    r = q["ribbon"]
    col_arr = np.broadcast_to(np.asarray(column, dtype=float), (len(r["l"]),))
    out = np.full(values.shape[:-2] + (len(r["l"]) + 1,), np.nan, dtype=float)
    if len(q["u"]) == 0:
        return out
    for i, x in enumerate(q["boundary"]):
        j = min(int(x), len(r["l"]) - 1)
        k = np.argsort(r["l"][j], kind="stable")
        u = np.interp(col_arr[j], r["l"][j][k], r["l"][0][k], left=np.nan, right=np.nan)
        if np.isfinite(u):
            u_idx = int(np.clip(round(float(u) - float(q["u"][0])), 0, len(q["u"]) - 1))
            out[..., int(x)] = values[..., i, u_idx]
    return out


def ribbon_support(
    q: dict[str, Any],
    column: Any,
    level: float,
    anchor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Determine contiguous slice range around ``anchor`` over which ribbon fibres run on above ``level``."""
    n = len(q["ribbon"]["l"])
    value = at_column(q, column, q["run"])
    have = np.isin(np.arange(n + 1), q["boundary"])
    state = np.full(n + 1, "", dtype=object)
    state[~have] = "too close to the end of the block"
    state[have & ~np.isfinite(value)] = "papyrus missing"
    state[have & np.isfinite(value) & ~(np.nan_to_num(value) > level)] = "fibres do not run on"

    joined = np.zeros(n, dtype=bool)
    why = np.full(n, "", dtype=object)
    joined[anchor] = True
    for step_dir in (1, -1):
        reason = ""
        rng = range(anchor + 1, n) if step_dir > 0 else range(anchor, 0, -1)
        for x in rng:
            reason = reason or str(state[x])
            e_idx = x if step_dir > 0 else x - 1
            joined[e_idx] = not bool(reason)
            why[e_idx] = reason
    return joined, why, value


def under(
    found: dict[str, Any],
    surface: np.ndarray,
    column: Any,
    half: int = 8,
    out: int = 30,
    beyond: int = 6,
    n_slices: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract median-smoothed depth brightness profiles relative to ``surface`` around ``column``."""
    s = found["mean"]
    k = np.arange(-out, beyond + 1)
    f = np.asarray(surface, dtype=float)[: len(s) * STEP]
    col_arr = np.broadcast_to(np.asarray(column, dtype=int), (len(s),))
    p = np.full((len(s), len(k)), np.nan, dtype=float)
    depth_axis = np.arange(s.shape[2])
    for i in range(len(s)):
        c = np.arange(max(int(col_arr[i]) - half, 0), min(int(col_arr[i]) + half + 1, f.shape[1]))
        rows_blk = f[i * STEP : (i + 1) * STEP, c]
        g = np.isfinite(rows_blk).any(0)
        if int(g.sum()) < 3:
            continue
        d = np.nanmean(rows_blk[:, g], axis=0)
        p[i] = np.mean(
            [np.interp(x + k, depth_axis, s[i, y], left=np.nan, right=np.nan) for x, y in zip(d, c[g])],
            axis=0,
        )
    known = np.isfinite(p).any(1)
    smooth_p = np.full_like(p, np.nan)
    for i in np.nonzero(known)[0]:
        near = np.arange(max(int(i) - n_slices // 2, 0), min(int(i) + n_slices // 2 + 1, len(p)))
        smooth_p[i] = np.median(p[near[known[near]]], axis=0)
    return smooth_p, k


def surface_part(
    profile: np.ndarray,
    k: np.ndarray,
    distance: float,
    middle: float,
    depth: float,
    rule: Rule = Rule(),
) -> tuple[bool, str]:
    """Classify where a surface lies relative to a sheet whose ribbon is ``distance`` voxels outward."""
    if not np.isfinite(distance) or not np.isfinite(profile[k >= -4]).all():
        return False, "surface not known"
    if not (0.0 <= distance <= rule.thick):
        return False, "surface is not on this sheet"
    dark = profile < middle
    if float(profile[(k >= -4) & (k <= -2)].mean()) < middle:
        return False, "surface lies in a gap"
    run = longest = 0
    for x in dark[(k >= -distance + 2) & (k <= -2)]:
        run = run + 1 if x else 0
        longest = max(longest, run)
    if longest >= rule.gap:
        return False, "a gap lies between the surface and this sheet"
    if float(profile[(k >= 2) & (k <= 5)].mean()) >= middle:
        return True, "papyrus on both sides"
    return True, ("inner face" if distance >= depth - rule.bared else "bared outer layer")


def _identity_verdict(found_sheets: dict[str, dict[str, Any]], i: int) -> tuple[str | None, str]:
    on = [(k, v) for k, v in found_sheets.items() if v["part"][i][0]]
    held = [(k, v["part"][i][1]) for k, v in on if v["joined"][i]]
    if len(held) == 1:
        return held[0]
    if len(held) > 1:
        return None, "two sheets fit: " + ", ".join(k for k, _ in held)
    if on:
        return None, str(on[0][1]["why"][i])
    near = [
        (abs(float(v["distance"][i]) - float(v["depth"])), k)
        for k, v in found_sheets.items()
        if np.isfinite(v["distance"][i])
    ]
    return None, (found_sheets[min(near)[1]]["part"][i][1] if near else "surface not known")


def judge_identity(
    found: dict[str, Any],
    surface: np.ndarray,
    column: Any,
    anchor: int | None = None,
    rule: Rule = Rule(),
) -> dict[str, Any]:
    """Row-by-row sheet-identity verdict for ``surface`` near ``column`` anchored at ``anchor``."""
    out: dict[str, Any] = {}
    n = 0
    anc = rule.size if anchor is None else anchor
    profile, k = under(found, surface, column)
    for name, ribbons in found["ribbons"].items():
        best: tuple[tuple[int, float], dict[str, Any], np.ndarray, np.ndarray, np.ndarray] | None = None
        for q in ribbons:
            joined, why, value = ribbon_support(q, column, found["level"], anc)
            score = (int(joined.sum()), float(np.nansum(value)))
            if best is None or score > best[0]:
                best = (score, q, joined, why, value)
        assert best is not None
        _, q, joined, why, value = best
        r = q["ribbon"]
        n = len(r["l"])
        col_b = np.broadcast_to(np.asarray(column, dtype=float), (n,))[:, None]
        gaps_r = ribbon_offset(r, surface)
        gaps_r = np.where(np.abs(r["l"] - col_b) <= rule.beside, gaps_r, np.nan)
        known = np.isfinite(gaps_r).any(1)
        dist = np.full(n, np.nan, dtype=float)
        if known.any():
            dist[known] = np.nanmedian(gaps_r[known], axis=1)
        parts = [surface_part(profile[i], k, float(dist[i]), found["middle"], q["depth"], rule) for i in range(n)]
        out[name] = dict(
            distance=dist,
            joined=joined,
            why=why,
            part=parts,
            agreement=value,
            depth=q["depth"],
            ribbon=r,
            chosen=q,
        )
    sheet_only = {key: val for key, val in out.items() if key != "verdict"}
    out["verdict"] = [_identity_verdict(sheet_only, i) for i in range(n)]
    return out


# ---------------------------------------------------------------------------
# Dual-scan rim material classification & planted controls (gap.py)
# ---------------------------------------------------------------------------


def otsu_levels(b: np.ndarray) -> tuple[float, float]:
    """Estimate ``(air_median, material_median)`` on positive values of ``b`` via Otsu's threshold."""
    v = b[np.nan_to_num(b) > 0][::7]
    h, e = np.histogram(v, 256)
    centers = (e[1:] + e[:-1]) / 2.0
    c, w = centers[:-1], np.cumsum(h)[:-1]
    m = np.cumsum(h * centers)[:-1]
    all_sum, n = float((h * centers).sum()), len(v)
    valid = (w > 0) & (w < n)
    if not valid.any():
        val = float(np.median(v))
        return val, val
    score = np.where(valid, (all_sum * w / n - m) ** 2 / np.where(valid, w.astype(float) * (n - w), 1.0), -1.0)
    t = c[int(np.argmax(score))]
    lo_vals = v[v <= t]
    hi_vals = v[v > t]
    return (
        float(np.median(lo_vals)) if len(lo_vals) else float(t),
        float(np.median(hi_vals)) if len(hi_vals) else float(t),
    )


def near_to(m: np.ndarray, r: float) -> np.ndarray:
    """Boolean dilation: pixels within Euclidean distance ``r`` of True entries in ``m``."""
    return distance_transform_edt(~m) <= r if m.any() else np.zeros(m.shape, dtype=bool)


def material(b: np.ndarray, air: float, papyrus: float) -> np.ndarray:
    """Segment voxels brighter than ``(air + papyrus) / 2`` after light ``(s, d)`` smoothing."""
    return gaussian_filter(np.nan_to_num(b, nan=0.0), (1.0, 0.0, 1.0)) > (air + papyrus) / 2.0


def thick(m: np.ndarray, um: float) -> np.ndarray:
    """Retain material components at least ``THIN`` micrometres thick in each band plane."""
    r = THIN / 2.0 / um
    out = np.zeros(m.shape, dtype=bool)
    for k in range(m.shape[1]):
        out[:, k] = near_to(distance_transform_edt(m[:, k]) > r, r)
    return out


def moved(m: np.ndarray, by: tuple[int, int]) -> np.ndarray:
    """Translate ``(s, band, d)`` array ``m`` by integer ``(ds, dd)`` shifts with zero fill."""
    out = np.zeros_like(m)
    (i, j), (n, _, d) = by, m.shape
    s_dst = slice(max(i, 0), n + min(i, 0))
    d_dst = slice(max(j, 0), d + min(j, 0))
    s_src = slice(max(-i, 0), n - max(i, 0))
    d_src = slice(max(-j, 0), d - max(j, 0))
    if s_dst.start < s_dst.stop and d_dst.start < d_dst.stop:
        out[s_dst, :, d_dst] = m[s_src, :, d_src]
    return out


def shift(one: np.ndarray, two: np.ndarray, reach: int) -> tuple[tuple[int, int], float]:
    """FFT cross-correlation alignment shift ``(ds, dd)`` within ``±reach`` voxels and normalized score."""
    size = [next_fast_len(k + reach + 1, real=True) for k in (one.shape[0], one.shape[2])]
    total: Any = 0.0
    power = np.zeros(2, dtype=float)
    for k in range(one.shape[1]):
        a = one[:, k].astype(float) - float(one[:, k].mean())
        b = two[:, k].astype(float) - float(two[:, k].mean())
        total = total + irfft2(rfft2(a, size) * np.conj(rfft2(b, size)), size)
        power += (float((a**2).sum()), float((b**2).sum()))
    k_rng = np.arange(-reach, reach + 1)
    near = total[np.ix_(k_rng, k_rng)]
    i, j = np.unravel_index(int(near.argmax()), near.shape)
    return (int(k_rng[i]), int(k_rng[j])), float(near.max() / np.sqrt(max(float(power.prod()), 1e-9)))


def case(plane: np.ndarray) -> np.ndarray:
    """Detect uniform-grey structural mount/case regions in a 2D slice."""
    m = plane.astype(np.float32)
    w = int(WALL["window"])
    mean = uniform_filter(m, w)
    var = np.maximum(uniform_filter(m * m, w) - mean**2, 0.0)
    even_mask = (mean >= WALL["mean"]) & (var <= WALL["spread"] ** 2)
    pieces, n = label(even_mask)
    big = np.append(False, np.bincount(pieces.ravel(), minlength=n + 1)[1:] >= int(WALL["least"]))
    return near_to(big[pieces], w // 2)


def even(pieces: np.ndarray, n: int, grey: np.ndarray) -> list[int]:
    """Identify long, internally low-variance liner components among labeled ``pieces``."""
    deep = distance_transform_edt(pieces > 0) > LINER["deep"]
    out: list[int] = []
    for i in range(1, n + 1):
        m = pieces == i
        inside = grey[m & deep]
        if (
            int(m.any(1).sum()) >= int(LINER["rows"])
            and len(inside) >= int(LINER["least"])
            and float(inside.std()) <= float(LINER["spread"])
        ):
            out.append(i)
    return out


def material_classes(
    mine: np.ndarray,
    other: np.ndarray,
    seen: np.ndarray,
    um: float,
    grey: np.ndarray | None = None,
    wall: np.ndarray | None = None,
    share: float = 0.2,
) -> np.ndarray:
    """Classify ``mine`` voxels into ``NOTHING``, ``PAPYRUS``, ``ALONE``, ``MASKED``, or ``BUILT``."""
    near, r_solid = NEAR / um, SOLID / 2.0 / um
    out = np.zeros(mine.shape, dtype=np.uint8)
    for k in range(mine.shape[1]):
        both = mine[:, k] & near_to(other[:, k], near)
        built = np.zeros_like(both)
        rest = mine[:, k] & ~both
        if wall is not None and wall[:, k].any():
            solid_core = near_to(distance_transform_edt(binary_fill_holes(mine[:, k])) > r_solid, r_solid)
            built = rest & near_to(wall[:, k] & solid_core, ROUGH / um)
            thin_rem = rest & ~built
            r_thin = THIN / 2.0 / um
            rest = thin_rem & near_to(distance_transform_edt(thin_rem) > r_thin, r_thin)
        pieces, n = label(rest)
        if grey is not None:
            built = built | np.isin(pieces, even(pieces, n, grey[:, k]))
        hidden = rest & near_to(~seen[:, k], near)
        size = np.maximum(np.bincount(pieces.ravel(), minlength=n + 1), 1)
        known = np.bincount(pieces.ravel(), (rest & ~hidden).ravel(), minlength=n + 1) / size
        out[:, k] = np.select(
            [both, built, hidden & (known[pieces] < share), rest],
            [PAPYRUS, BUILT, MASKED, ALONE],
            NOTHING,
        )
    return out


def outline(c: np.ndarray, kind: int = PAPYRUS) -> np.ndarray:
    """Outermost depth of class ``kind`` per ``(row, band)`` (NaN where absent)."""
    p = c == kind
    return np.where(p.any(2), p.argmax(2), np.nan)


def outline_edges(line: np.ndarray, um: float) -> list[tuple[int, float]]:
    """Detect ``(row, step_voxels)`` jumps of ``>= EDGE`` micrometres within ``RUN`` rows."""
    step = np.nan_to_num(line[RUN:] - line[:-RUN], nan=0.0)
    big = np.abs(step) >= EDGE / um
    pieces, n = label(big)
    out: list[tuple[int, float]] = []
    for i in range(1, n + 1):
        at = np.nonzero(pieces == i)[0]
        row_c = int(round(float(at.mean()) + RUN / 2.0))
        delta = float(line[min(int(at[-1]) + RUN, len(line) - 1)] - line[int(at[0])])
        out.append((row_c, delta))
    return out


def gap_part(
    one: np.ndarray,
    two: np.ndarray,
    um: float,
    wall: np.ndarray | None = None,
) -> dict[str, Any]:
    """Align and classify a dual-scan sub-block ``(one, two)`` at voxel scale ``um``."""
    limits = otsu_levels(one), otsu_levels(two)
    loose = [material(b, *q) for b, q in zip((one, two), limits)]
    m, n = (thick(q, um) for q in loose)
    reach_px = max(1, int(GAP_REACH / um))
    by, score = shift(m, n, reach_px)
    n_mov = moved(n, by)
    seen = moved(np.nan_to_num(two) > limits[1][0] / 2.0, by)
    denom = max(limits[0][1] - limits[0][0], 1e-6)
    grey = (np.nan_to_num(one) - limits[0][0]) / denom
    a = material_classes(m, n_mov, seen, um, grey, wall)
    b = material_classes(n_mov, m, np.isfinite(one), um)
    return dict(
        levels=limits,
        shift=by,
        score=score,
        at_limit=max(map(abs, by)) >= reach_px,
        one=a,
        two=b,
        seen=seen,
        thin=loose[0],
        solid=m,
        lines=(outline(a), outline(b)),
    )


def gap_part_alone(one: np.ndarray, um: float, wall: np.ndarray | None) -> dict[str, Any]:
    """Single-scan classification separating structural ``BUILT`` case from ``GAP_OTHER`` material."""
    limits = otsu_levels(one)
    loose = material(one, *limits)
    m = thick(loose, um)
    none = np.zeros(one.shape, dtype=bool)
    c = material_classes(m, none, none, um, None, wall)
    return dict(levels=(limits,), one=c, thin=loose, solid=m, lines=(outline(c, GAP_OTHER),))


def zone(
    c: np.ndarray,
    at: tuple[float, float, float] | list[float],
    radius: float,
    um: float,
    between: float,
) -> np.ndarray:
    """Presence matrix ``(band_in_ball, class_id)`` within a 3D ball of ``radius`` um around ``at``."""
    s, k, d = at
    i, j = np.ogrid[: c.shape[0], : c.shape[2]]
    out: list[list[bool]] = []
    for b in range(c.shape[1]):
        left = radius**2 - ((b - k) * between) ** 2
        if left >= 0:
            inside = c[:, b][((i - s) ** 2 + (j - d) ** 2) * um**2 <= left]
            out.append([bool((inside == q).any()) for q in range(BUILT + 1)])
    return np.array(out, dtype=bool)


def border(c: np.ndarray, kind: int = PAPYRUS) -> np.ndarray:
    """Coordinates ``(s, band, d)`` of boundary voxels of class ``kind``."""
    p = np.pad(c == kind, ((1, 1), (0, 0), (1, 1)))
    inner = p[:-2, :, 1:-1] & p[2:, :, 1:-1] & p[1:-1, :, :-2] & p[1:-1, :, 2:]
    return np.argwhere(p[1:-1, :, 1:-1] & ~inner)


def best_run(m: np.ndarray, line: np.ndarray, n: int, length: int) -> list[tuple[int, float]]:
    """Best ``length``-row window of ``n``-voxel outer-papyrus occupancy in each band."""
    k = np.arange(n)
    out: list[tuple[int, float]] = []
    for band in range(m.shape[1]):
        at = np.nan_to_num(line[:, band], nan=0.0).astype(int)[:, None] + k
        full = np.take_along_axis(m[:, band], np.minimum(at, m.shape[2] - 1), 1).mean(1) * np.isfinite(
            line[:, band]
        )
        run = np.convolve(full, np.ones(length) / length, "valid")
        out.append((int(run.argmax()), float(run.max())))
    return out


def planted(
    one: np.ndarray,
    two: np.ndarray,
    m: np.ndarray,
    seen: np.ndarray,
    line: np.ndarray,
    at: tuple[float, float, float] | list[float],
    length: int,
    needed: tuple[int, int],
    um: float,
    air: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Plant a real ``SHEET``-thick papyrus strip at ``at`` as a positive-control pair ``(first, second)``."""
    n = max(1, int(round(SHEET / um)))
    gap_px = 4
    a = int(np.clip(round(at[0]) - length // 2, 0, len(one) - length))
    with np.errstate(invalid="ignore"):
        room = ~(line - at[2] < n / 2.0 + gap_px + 2)
    win = tuple(
        slice(max(int(round(at[idx])) - needed[idx], 0), int(round(at[idx])) + needed[idx] + 1)
        for idx in (0, 1)
    )
    if not room[win].all():
        return None
    first, second = one.copy(), two.copy()
    k = np.arange(-gap_px, n + gap_px)
    inside = (k >= 0) & (k < n)
    for band, (row, _) in enumerate(best_run(m, line, n, length)):
        valid_rows = np.nonzero(np.isfinite(line[row : row + length, band]) & room[a : a + length, band])[0]
        for i in valid_rows:
            source = int(line[row + i, band]) + k
            to = int(round(at[2] - n / 2.0)) + k
            s = a + int(i)
            ok = (source >= 0) & (source < one.shape[2]) & (to >= 0) & (to < one.shape[2])
            src_ok, to_ok, keep = source[ok], to[ok], inside[ok]
            first[s, band, to_ok] = np.where(keep, one[row + i, band, src_ok], air[0])
            second[s, band, to_ok] = np.where(
                seen[s, band, to_ok],
                np.where(keep, two[row + i, band, src_ok], air[1]),
                0.0,
            )
    return first, second


def meet(left: np.ndarray, right: np.ndarray) -> float:
    """Share of bands where ``left`` and ``right`` outlines agree within ``GAP_SAME`` on >=90% of rows."""
    with np.errstate(invalid="ignore"):
        near = np.abs(left - right) <= GAP_SAME
    return float((near.mean(0) >= 0.9).mean())


def nearest_piece(
    c: np.ndarray,
    at: tuple[float, float, float] | list[float],
    kind: int,
    um: float,
) -> dict[str, Any] | None:
    """Distance, roll length, and thickness quantiles (in um) of the nearest component of ``kind``."""
    s, k, d = (int(round(v)) for v in at)
    pieces, n = label(c[:, k] == kind)
    if not n:
        return None
    q = np.argwhere(pieces)
    away = np.hypot(*(q - (s, d)).T)
    m = pieces == pieces[tuple(q[int(away.argmin())])]
    rows = m.any(1)
    single = (np.diff(np.pad(m, ((0, 0), (1, 1))).astype(np.int8), axis=1) == 1).sum(1) == 1
    thick_um = m.sum(1)[rows & single] * um
    return dict(
        away_um=float(away.min() * um),
        length_um=float(rows.sum() * um),
        thickness_um=[float(v) for v in np.percentile(thick_um, (50, 10, 90))] if len(thick_um) else None,
    )


def gap_verdict(
    parts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    control: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    where: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...],
    radius: float,
    um: float,
    between: float,
    loose: float = 1000.0,
) -> tuple[str, str]:
    """Dual-scan rim material verdict ``(word, reason)`` combining two halves and planted control."""
    looks = [[zone(p[k], at, radius, um, between) for k in ("one", "two")] for p, at in zip(parts, where)]
    if any(p["at_limit"] for p in parts):
        return "unresolved", "the two scans do not lie on each other within the reach"
    if all(float(q[:, PAPYRUS].mean()) >= 0.5 for look in looks for q in look):
        return "papyrus", "both scans have papyrus at the place"
    if control is None:
        return (
            "unresolved",
            "papyrus is so near that no sheet can be copied to the place, but it is not at the place in both scans",
        )
    for p, at in zip(control, where):
        if not zone(p["one"], at, radius, um, between)[:, [PAPYRUS, ALONE, MASKED]].any(1).all():
            return "unresolved", "a sheet copied to the place is missed or taken for the mount"
    if any(q[:, PAPYRUS].any() for look in looks for q in look):
        return "unresolved", "papyrus in a part of the zone only"
    kinds = []
    for rows in zip(*(look[0] for look in looks)):
        known = [q for q in rows if not q[MASKED]]
        if not known:
            return "unresolved", "material in the first scan where the second scan is masked"
        kinds.append(np.any(known, axis=0))
    first = np.any(kinds, axis=0)
    other = any(zone(p["two"], at, max(radius, loose), um, between)[:, ALONE].any() for p, at in zip(parts, where))
    if first[ALONE]:
        if other:
            return "unresolved", "different material in both scans: a piece that moved cannot be excluded"
        return "mount", "material in the first scan only, where the second scan sees none"
    if first[BUILT]:
        return "mount", "case or liner of the first scan"
    suffix = "; the second scan has some that the first does not show" if other else ""
    return "empty", "no material in the first scan" + suffix


def gap_verdict_alone(
    parts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    control: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    where: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...],
    radius: float,
    um: float,
    between: float,
) -> tuple[str, str]:
    """Single-scan conservative material verdict ``(word, reason)``."""
    looks = [zone(p["one"], at, radius, um, between) for p, at in zip(parts, where)]
    if any(q[:, GAP_OTHER].any() for q in looks):
        return "other material", "something that is not the case; the first scan alone does not say what it is"
    if control is None:
        return "unresolved", "other material is so near that no sheet can be copied to the place"
    if not all(zone(p["one"], at, radius, um, between)[:, GAP_OTHER].all() for p, at in zip(control, where)):
        return "unresolved", "a sheet copied to the place is missed or taken for the case"
    if any(q[:, BUILT].any() for q in looks):
        return "case", "everything in the zone is the case"
    return "empty", "no material"


# ---------------------------------------------------------------------------
# Bidirectional rim outer-surface continuation (rim.py)
# ---------------------------------------------------------------------------


def slabs(
    volume: np.ndarray,
    origin: np.ndarray | tuple[int, int, int] | list[int],
    points: np.ndarray,
    normals: np.ndarray,
    zs: np.ndarray | list[int],
    depths: np.ndarray,
    half: int = 4,
) -> np.ndarray:
    """Sample ``(2*half + 1)``-slice axial means around ``zs`` in the spline frame ``(s, band, d)``."""
    depths_f = np.asarray(depths, dtype=float)
    orig = np.asarray(origin, dtype=float)
    q = points[:, None, :] + depths_f[None, :, None] * normals[:, None, :] - orig[1:]
    out = np.empty((len(points), len(zs), len(depths_f)), dtype=np.float32)
    c = np.moveaxis(q, -1, 0)
    for i, z in enumerate(zs):
        k = int(z) - int(orig[0])
        if k - half < 0 or k + half >= len(volume):
            out[:, i] = np.nan
            continue
        m = np.asarray(volume[k - half : k + half + 1], dtype=np.float32).mean(0)
        out[:, i] = map_coordinates(m, c, order=1, mode="constant", cval=np.nan)
    return out


def rim_side(image: np.ndarray, air: float, papyrus: float, rows: int = 8) -> list[dict[str, Any]]:
    """Follow outer faces from the first ``rows`` of ``image`` (``s, d``) to the last ``rows``."""
    n = image.shape[1]
    m = np.nan_to_num(image[:, ::-1], nan=air)
    e = edge(m, air, papyrus)
    tops = faces_in_row(m[:rows].mean(0), air, papyrus)
    ends = faces_in_row(m[-rows:].mean(0), air, papyrus)
    out: list[dict[str, Any]] = [
        dict(start=n - 1 - a, end=None, cost=np.inf, margin=-np.inf, counts=False, route=None)
        for a in tops
    ]
    if tops and ends:
        table, routes = connect(e, tops, ends)
        for i, q in enumerate(match(table, tops, ends)):
            r = n - 1 - routes[i, q["partner"]]
            out[i].update(
                end=int(r[-1]),
                cost=q["cost"],
                margin=q["margin"],
                route=r,
                counts=bool(q["cost"] <= SHARE * len(image) and q["margin"] >= MARGIN),
            )
    return sorted(out, key=lambda rec: int(rec["start"]))


def rim_both(
    image: np.ndarray,
    air: float,
    papyrus: float,
    window: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Trace outer faces from both ends of ``image`` into overlap ``window = (a, b)``."""
    a, b = window
    left = rim_side(image[:b], air, papyrus)
    right = rim_side(image[a:][::-1], air, papyrus)
    for r in left:
        r["inside"] = None if r["route"] is None else r["route"][a:b]
    for r in right:
        r["inside"] = None if r["route"] is None else r["route"][::-1][: b - a]
    return left, right


def meeting(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> list[tuple[int, int, np.ndarray]]:
    """Pair passing left and right runs that agree within ``RIM_SAME`` across >=90% of the window."""
    out: list[tuple[int, int, np.ndarray]] = []
    for i, p in enumerate(left):
        for j, q in enumerate(right):
            if (
                p["counts"]
                and q["counts"]
                and float(np.mean(np.abs(p["inside"] - q["inside"]) <= RIM_SAME)) >= 0.9
            ):
                out.append((i, j, (p["inside"] + q["inside"]) / 2.0))
    return out


def rim_surfaces(
    found: list[list[tuple[int, int, np.ndarray]]],
    least: float = 0.5,
) -> list[dict[str, np.ndarray]]:
    """Chain meeting face trajectories across neighbouring axial bands."""
    chains: list[dict[str, list[Any]]] = []
    for k, pairs_k in enumerate(found):
        free = list(range(len(pairs_k)))
        for c in sorted(chains, key=lambda item: -len(item["bands"])):
            near = [
                i
                for i in free
                if k - int(c["bands"][-1]) <= 2
                and float(np.median(np.abs(pairs_k[i][2] - c["depth"][-1]))) <= NEXT
            ]
            if near:
                i = min(near, key=lambda idx: float(np.median(np.abs(pairs_k[idx][2] - c["depth"][-1]))))
                c["bands"].append(k)
                c["depth"].append(pairs_k[i][2])
                free.remove(i)
        chains += [dict(bands=[k], depth=[pairs_k[i][2]]) for i in free]
    kept = [
        dict(bands=np.array(c["bands"]), depth=np.array(c["depth"]))
        for c in chains
        if len(c["bands"]) >= least * len(found)
    ]
    return sorted(kept, key=lambda c: float(np.median(c["depth"])))


def rim_below(
    block: np.ndarray,
    surface: dict[str, np.ndarray],
    window: tuple[int, int],
    reach: int = 60,
    out: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean depth brightness profile from ``-out`` to ``reach`` inward of ``surface`` across ``window``."""
    k = np.arange(-out, reach + 1)
    a, b = window
    rows = np.arange(a, b)
    total = [
        np.nanmean(
            map_coordinates(
                np.nan_to_num(block[:, int(band)], nan=0.0),
                [np.repeat(rows[:, None], len(k), axis=1), f[:, None] + k],
                order=1,
                mode="nearest",
            ),
            axis=0,
        )
        for band, f in zip(surface["bands"], surface["depth"])
    ]
    return k, np.mean(total, axis=0)


def rim_kind(
    k: np.ndarray,
    profile: np.ndarray,
    air: float,
    papyrus: float,
) -> tuple[str, int, float]:
    """Classify material inward of a rim surface into ``'papyrus'``, ``'film'``, or ``'unlayered'``."""
    p = (profile - air) / (papyrus - air)
    inward = p[k >= 1]
    dark = np.nonzero(inward < 0.5)[0]
    thick_px = int(dark[0]) if len(dark) else len(inward)
    strength = float(np.std(inward[4:])) if len(inward) > 4 else 0.0
    if thick_px < FILM:
        return "film", thick_px, strength
    return ("papyrus" if strength >= LAYERS else "unlayered"), thick_px, strength


def rim_positions(
    surface: dict[str, np.ndarray],
    window: tuple[int, int],
    points: np.ndarray,
    normals: np.ndarray,
    depths: np.ndarray,
    zs: np.ndarray | list[int],
) -> np.ndarray:
    """Map surface samples inside ``window`` back to native ``(z, y, x)`` coordinates."""
    a, b = window
    s = np.arange(a, b)
    out = []
    depth_idx = np.arange(len(depths))
    for band, f in zip(surface["bands"], surface["depth"]):
        d = np.interp(f, depth_idx, depths)
        yx = points[s] + d[:, None] * normals[s]
        out.append(np.column_stack([np.full(len(s), float(zs[int(band)])), yx]))
    return np.concatenate(out, axis=0)


def rim_nearest(
    place: np.ndarray | tuple[float, float, float] | list[float],
    samples: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Euclidean distance in voxels from ``place`` to the closest ``(z, y, x)`` sample, and that sample."""
    samples_arr = np.asarray(samples, dtype=float)
    d = np.linalg.norm(samples_arr - np.asarray(place, dtype=float), axis=1)
    idx = int(d.argmin())
    return float(d[idx]), samples_arr[idx]


# Sub-module compatibility views
frame = SimpleNamespace(
    curve=frame_curve,
    straighten=straighten_frame,
    locate=frame_locate,
    place=frame_place,
)
straighten = SimpleNamespace(
    grid=chart_grid,
    normals=chart_normals,
    straighten=straighten_chart,
)
follow = SimpleNamespace(
    MOVE=MOVE,
    FULL=FULL,
    LEAST=LEAST,
    OTHER=FOLLOW_OTHER,
    bands=follow_bands,
    row_cost=row_cost,
    sides=sides,
    edge=edge,
    faces_in_row=faces_in_row,
    sweep=sweep,
    route=route,
    connect=connect,
    match=match,
    follow=follow_faces,
    compose=compose,
)
fibres = SimpleNamespace(
    STEP=STEP,
    PIECE=PIECE,
    EVERY=EVERY,
    SEARCH=SEARCH,
    MEMORY=MEMORY,
    CLOSE=CLOSE,
    ENOUGH=ENOUGH,
    SLACK=SLACK,
    FINE=FINE,
    CHANCE=CHANCE,
    AWAY=AWAY,
    DEEP=DEEP,
    REACH=FIBRE_REACH,
    slices=slices,
    flat=flat_pieces,
    ribbon=ribbon,
    back=ribbon_back,
    unroll=unroll_ribbon,
    fine=fine_fibres,
    blocks=blocks,
    agreement=agreement,
    nearby=nearby,
    across=across,
    limit=chance_limit,
    direction=fibre_direction,
    offset=ribbon_offset,
)
identity = SimpleNamespace(
    Rule=Rule,
    beside=beside,
    sheets=sheet_ribbons,
    level_of=level_of,
    at_column=at_column,
    support=ribbon_support,
    under=under,
    part=surface_part,
    judge=judge_identity,
)
gap = SimpleNamespace(
    THIN=THIN,
    NEAR=NEAR,
    REACH=GAP_REACH,
    EDGE=EDGE,
    RUN=RUN,
    SHEET=SHEET,
    SAME=GAP_SAME,
    NOTHING=NOTHING,
    PAPYRUS=PAPYRUS,
    ALONE=ALONE,
    MASKED=MASKED,
    BUILT=BUILT,
    OTHER=GAP_OTHER,
    WALL=WALL,
    SOLID=SOLID,
    ROUGH=ROUGH,
    LINER=LINER,
    levels=otsu_levels,
    near_to=near_to,
    material=material,
    thick=thick,
    moved=moved,
    shift=shift,
    case=case,
    even=even,
    classes=material_classes,
    outline=outline,
    edges=outline_edges,
    part=gap_part,
    part_alone=gap_part_alone,
    zone=zone,
    border=border,
    best=best_run,
    planted=planted,
    meet=meet,
    piece=nearest_piece,
    verdict=gap_verdict,
    verdict_alone=gap_verdict_alone,
)
rim = SimpleNamespace(
    SHARE=SHARE,
    MARGIN=MARGIN,
    SAME=RIM_SAME,
    NEXT=NEXT,
    FILM=FILM,
    LAYERS=LAYERS,
    slabs=slabs,
    side=rim_side,
    both=rim_both,
    meeting=meeting,
    surfaces=rim_surfaces,
    below=rim_below,
    kind=rim_kind,
    positions=rim_positions,
    nearest=rim_nearest,
)
