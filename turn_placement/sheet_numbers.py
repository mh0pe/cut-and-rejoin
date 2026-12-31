"""Global integer sheet numbering from 3D CT layer flattening and orthogonal fibre bands.

Combines three stages without requiring pre-traced surfaces:
1. ``field``: local 3D structure-tensor layer slopes, DCT Poisson surface
   integration (``height``, ``carrier``), carrier-relative flattening, and
   in-layer orthogonal fibre orientation measurement (written-side horizontal
   fibres vs outer/back axial fibres).
2. ``bands``: depth-profile segmentation into ``WRITTEN`` and ``BACK`` fibre
   bands and slope-guided cross-profile band linking (``Bands``).
3. ``number``: exact convex integer difference minimization via iterative
   unit-step s-t minimum cuts (Bioucas-Dias & Valadao 2007 discrete convex
   level-move algorithm) warm-started by IRLS conjugate-gradient (``Terms``,
   ``start``, ``move``, ``solve``, ``price``).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.sparse.linalg import cg

F4 = np.float32
HOPS: dict[float, tuple[int, ...]] = {
    5.0: (1, 2, 3, 3),
    6.0: (1, 2, 3, 4),
    8.0: (1, 2, 4, 5),
}

WRITTEN, BACK = 1, 2
STEPS = ((1, 0), (0, 1), (1, 1), (1, -1))

SCALE = 12
SURE, MAYBE, FREE, BOND = 120, 1, 1, 6
FULL = 6


# ---------------------------------------------------------------------------
# Layer flattening & orthogonal fibre orientation field (field.py)
# ---------------------------------------------------------------------------


def smooth(v: np.ndarray, s: Any) -> np.ndarray:
    return ndi.gaussian_filter(v, s, truncate=3.0)


def gradients(a: np.ndarray, s: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    orders = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    gz, gy, gx = (ndi.gaussian_filter(a, s, order=o, truncate=3.0) for o in orders)
    return gz, gy, gx


def slopes(
    a: np.ndarray,
    s: float = 1.5,
    window: tuple[float, float, float] = (8, 3, 8),
    floor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Local layer slopes ``(dy/dz, dy/dx)`` in ``(z, y, x)`` volume ``a``."""
    gz, gy, gx = gradients(a, s)
    denom = smooth(gy * gy, window) + floor
    return -smooth(gz * gy, window) / denom, -smooth(gx * gy, window) / denom


def height(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Zero-mean 2D height map whose finite differences best match ``(p, q)`` (Neumann DCT Poisson)."""
    n, m = p.shape
    f = np.zeros((n, m), dtype=float)
    a = (p[1:] + p[:-1]) / 2.0
    b = (q[:, 1:] + q[:, :-1]) / 2.0
    f[:-1] += a
    f[1:] -= a
    f[:, :-1] += b
    f[:, 1:] -= b
    k = (
        2.0 * np.cos(np.pi * np.arange(n) / n)[:, None]
        + 2.0 * np.cos(np.pi * np.arange(m) / m)[None, :]
        - 4.0
    )
    k[0, 0] = 1.0
    h = dctn(f, norm="ortho") / k
    h[0, 0] = 0.0
    return idctn(h, norm="ortho")


def carrier(
    a: np.ndarray,
    centre: float,
    half: int = 2,
    turns: int = 14,
    wide: float = 16.0,
) -> np.ndarray:
    """Smooth 2D carrier surface ``r[z, x]`` passing through ``centre`` at the box midpoint."""
    b = smooth(np.asarray(a, dtype=F4), (half / 2.0, 0.5, half / 2.0))[::half, :, ::half]
    p, q = slopes(b, 1.5, (6, 4, 6))
    n, depth, m = b.shape
    zz, xx = np.mgrid[:n, :m]
    r = np.full((n, m), float(centre))
    for _ in range(turns):
        at = [zz, np.clip(r, 0, depth - 1), xx]
        hp = smooth(ndi.map_coordinates(p, at, order=1), wide / half)
        hq = smooth(ndi.map_coordinates(q, at, order=1), wide / half)
        h = height(hp, hq)
        r = h + centre - h[n // 2, m // 2]
    grid = np.meshgrid(
        np.arange(a.shape[0]) / half,
        np.arange(a.shape[2]) / half,
        indexing="ij",
    )
    full = ndi.map_coordinates(r, grid, order=1, mode="nearest")
    return full.astype(F4)


def flatten(a: np.ndarray, r: np.ndarray, reach: int, outward: int) -> np.ndarray:
    """Resample ``(z, y, x)`` volume ``a`` around carrier ``r`` into ``(z, 2*reach+1, x)``."""
    n, depth, m = a.shape
    zz, xx = np.mgrid[:n, :m]
    f = np.empty((n, 2 * reach + 1, m), dtype=F4)
    for i in range(2 * reach + 1):
        y = r + outward * (i - reach)
        lo = np.clip(np.floor(y).astype(int), 0, max(depth - 2, 0))
        t = np.clip(y - lo, 0.0, 1.0)
        lo_next = np.minimum(lo + 1, depth - 1)
        f[:, i] = a[zz, lo, xx] * (1.0 - t) + a[zz, lo_next, xx] * t
        f[:, i][(y < 0) | (y > depth - 1)] = 0.0
    return f


def shifted(v: np.ndarray, move_d: np.ndarray) -> np.ndarray:
    """Linearly interpolate ``v[z, d + move_d, x]`` along depth axis 1."""
    n = v.shape[1]
    at = np.arange(n, dtype=F4)[None, :, None] + move_d
    np.clip(at, 0.0, max(n - 1.001, 0.0), out=at)
    lo = at.astype(np.int32)
    at -= lo
    hi = np.minimum(lo + 1, n - 1)
    return np.take_along_axis(v, lo, 1) * (1.0 - at) + np.take_along_axis(v, hi, 1) * at


def along_layers(
    v: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    hops: tuple[int, ...],
) -> np.ndarray:
    """Average ``v`` along local layer tangent slopes ``(p, q)`` using multi-hop binomial stencil."""
    for h in hops:
        for axis, s in ((0, p), (2, q)):
            v_m = np.moveaxis(v, axis, 0)
            t_m = np.moveaxis(s, axis, 0)
            w = np.moveaxis(v_m, 0, axis)
            up, down = (
                shifted(
                    np.moveaxis(
                        np.take(v_m, np.clip(np.arange(len(v_m)) + k, 0, len(v_m) - 1), 0),
                        0,
                        axis,
                    ),
                    k * np.moveaxis(t_m, 0, axis),
                )
                for k in (h, -h)
            )
            v = 0.5 * w + 0.25 * (up + down)
    return v


def fibres(
    f: np.ndarray,
    along: float = 6.0,
    across: float = 0.8,
    fine: float = 1.0,
    local: tuple[float, float, float] = (4, 2, 4),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure fibre direction ``(+1 written/roll, -1 back/axial)``, slopes ``(p, q)``, and smoothed grey ``g``."""
    arr = np.asarray(f, dtype=F4)
    gz, gd, gx = gradients(arr, fine)
    denom = smooth(gd * gd, local) + 1.0
    p_full, q_full = -smooth(gz * gd, local) / denom, -smooth(gx * gd, local) / denom
    tz, tx = gz + p_full * gd, gx + q_full * gd
    p = np.clip(p_full[::2, :, ::2], -1.5, 1.5)
    q = np.clip(q_full[::2, :, ::2], -1.5, 1.5)
    hops = HOPS[along]
    ez, ex = (
        along_layers(smooth(t * t, (1, across, 1))[::2, :, ::2], 2 * p, 2 * q, hops)
        for t in (tz, tx)
    )
    g = along_layers(smooth(arr, (0.7, 0.6, 0.7))[::2, :, ::2], 2 * p, 2 * q, (1,))
    return ((ez - ex) / (ez + ex + 2.0)).astype(F4), p.astype(F4), q.astype(F4), g.astype(F4)


def levels(f: np.ndarray) -> tuple[float, float]:
    """Estimate ``(air_grey, papyrus_grey)`` centres via 2-means histogram clustering on ``f > 0``."""
    v = f[f > 0]
    h, edges = np.histogram(v, 256, (0, float(max(256.0, float(v.max()) + 1.0))))
    x = (edges[1:] + edges[:-1]) / 2.0
    a, b = np.percentile(v, (10, 80))
    for _ in range(50):
        s = x < (a + b) / 2.0
        w_lo, w_hi = h[s].sum(), h[~s].sum()
        if w_lo == 0 or w_hi == 0:
            break
        a = float((h[s] * x[s]).sum() / w_lo)
        b = float((h[~s] * x[~s]).sum() / w_hi)
    return float(a), float(b)


# ---------------------------------------------------------------------------
# Fibre-direction depth-profile bands & cross-profile links (bands.py)
# ---------------------------------------------------------------------------


def classes(g: np.ndarray, t: np.ndarray, air: float, limit: float = 0.10) -> np.ndarray:
    """Classify voxels into ``0`` air, ``1`` written side, ``2`` back side, ``3`` ambiguous papyrus."""
    return np.where(
        g < air,
        0,
        np.where(t > limit, WRITTEN, np.where(t < -limit, BACK, 3)),
    ).astype(np.int8)


class Bands:
    """Fibre-orientation depth segments on an even-step ``(z, x)`` profile grid."""

    def __init__(
        self,
        c: np.ndarray,
        p: np.ndarray,
        q: np.ndarray,
        step: int = 4,
        first: int = 0,
        least: int = 3,
    ) -> None:
        if step % 2 or first % 2:
            raise ValueError("the grid needs even numbers")
        c_sub, p_sub, q_sub = (
            v[first // 2 :: step // 2, :, first // 2 :: step // 2].transpose(0, 2, 1)
            for v in (c, p, q)
        )
        self.shape = n, m, d = c_sub.shape
        self.step, self.first = step, first

        v = np.pad(np.where(c_sub == 3, 0, c_sub).reshape(-1, d), ((0, 0), (1, 1)))
        col, pos = np.nonzero(v[:, 1:] != v[:, :-1])
        i = np.flatnonzero(col[1:] == col[:-1])
        s, e, k, col_i = pos[i], pos[i + 1], v[col[i], pos[i] + 1], col[i]
        ok = (k > 0) & (e - s >= least)

        self.col = col_i[ok]
        self.s = s[ok]
        self.e = e[ok]
        self.kind = k[ok]
        self.n = len(self.s)
        self.size = size = self.e - self.s

        self.at = np.full((n * m, d), -1, dtype=np.int32)
        if self.n > 0:
            rep_i = np.repeat(np.arange(self.n), size)
            off = np.arange(int(size.sum())) - np.repeat(np.cumsum(size) - size, size)
            self.at[self.col[rep_i], self.s[rep_i] + off] = rep_i
        self.at = self.at.reshape(n, m, d)
        self.air = np.concatenate(
            (np.zeros((n * m, 1), dtype=int), np.cumsum((c_sub == 0).reshape(-1, d), axis=1)),
            axis=1,
        )
        self._link(p_sub, q_sub)
        self._order()

    def _link(self, p: np.ndarray, q: np.ndarray) -> None:
        n, m, d = self.shape
        size_f = (self.e - self.s).astype(float)
        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for dz, dx in STEPS:
            z0, z1, x0, x1 = 0, n - dz, max(0, -dx), m - max(0, dx)
            if z1 <= z0 or x1 <= x0 or self.n == 0:
                out.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
                continue
            zi, xi, di = np.nonzero(self.at[z0:z1, x0:x1] >= 0)
            xi = xi + x0
            a = self.at[zi, xi, di]
            move_d = np.clip((p[zi, xi, di] * dz + q[zi, xi, di] * dx) * self.step, -6.0, 6.0)
            to = np.rint(di + move_d).astype(int)
            ok = (to >= 0) & (to < d)
            a, b = a[ok], self.at[zi[ok] + dz, xi[ok] + dx, to[ok]]
            ok = b >= 0
            a, b = a[ok], b[ok]
            ok = self.kind[a] == self.kind[b]
            pair, count = np.unique(a[ok].astype(np.int64) * self.n + b[ok], return_counts=True)
            out.append((pair // self.n, pair % self.n, count))

        a_cat, b_cat, w_cat = (np.concatenate(v) for v in zip(*out))
        if len(a_cat) == 0:
            self.a = np.zeros(0, dtype=np.int64)
            self.b = np.zeros(0, dtype=np.int64)
            self.weight = np.zeros(0, dtype=float)
            return
        like = w_cat / np.sqrt(size_f[a_cat] * size_f[b_cat])
        ok = (w_cat >= 2) & (like > 0.45)
        self.a, self.b = a_cat[ok], b_cat[ok]
        self.weight = np.minimum(w_cat[ok], 8) * np.minimum(like[ok], 1.0) ** 4

    def _order(self) -> None:
        i = np.flatnonzero(self.col[1:] == self.col[:-1])
        self.u, self.v = i, i + 1
        ku, kv = self.kind[self.u], self.kind[self.v]
        air = self.air[self.col[self.u], self.s[self.v]] - self.air[self.col[self.u], self.e[self.u]]
        self.gap = self.s[self.v] - self.e[self.u]
        self.sure = (ku == BACK) & (kv == WRITTEN)
        self.maybe = (ku == kv) & (air >= 3)
        self.bond = (ku == WRITTEN) & (kv == BACK) & (self.gap <= 1)


# ---------------------------------------------------------------------------
# Convex integer sheet-number solver (number.py)
# ---------------------------------------------------------------------------


class Terms:
    """Convex piecewise-linear pairwise energy on integer band labels ``L``."""

    n: int
    links: int
    i: np.ndarray
    j: np.ndarray
    need: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def __init__(
        self,
        b: Bands,
        links: np.ndarray | None = None,
        maybe: int = MAYBE,
        full: int = FULL,
    ) -> None:
        w = np.maximum(1, np.rint(b.weight * SCALE)).astype(np.int64)
        a, c = b.a, b.b
        if links is not None:
            a, c, w = a[links], c[links], w[links]
        need = np.where(b.sure | b.maybe, 1, 0)
        thin = (
            np.minimum(1.0, np.minimum(b.size[b.u], b.size[b.v]) / full) ** 2
            if full
            else 1.0
        )
        low = np.where(b.maybe, maybe, np.rint(SURE * thin))
        high = np.where(b.bond, BOND, FREE)
        self.n, self.links = b.n, len(a)
        self.i = np.r_[a, b.u].astype(np.int64)
        self.j = np.r_[c, b.v].astype(np.int64)
        self.need = np.r_[np.zeros(len(a), dtype=int), need]
        self.low = np.r_[w, low].astype(np.int64)
        self.high = np.r_[w, high].astype(np.int64)

    def cost(self, d: np.ndarray) -> np.ndarray:
        r = d - self.need
        return np.where(r < 0, -self.low * r, self.high * r)

    def energy(self, n_labels: np.ndarray) -> int:
        return int(self.cost(n_labels[self.j] - n_labels[self.i]).sum())


def start(t: Terms, turns: int = 6) -> np.ndarray:
    """Warm-start integer labels via IRLS preconditioned conjugate gradient."""
    if t.n == 0:
        return np.zeros(0, dtype=int)
    x = np.zeros(t.n, dtype=float)
    w = np.maximum(t.low, t.high).astype(float) * 0.5
    for _ in range(turns):
        a_mat = (
            coo_matrix(
                (np.r_[w, w, -w, -w], (np.r_[t.i, t.j, t.i, t.j], np.r_[t.i, t.j, t.j, t.i])),
                shape=(t.n, t.n),
            ).tocsr()
            + diags(np.full(t.n, 1e-6))
        )
        g = np.bincount(t.j, w * t.need, t.n) - np.bincount(t.i, w * t.need, t.n)
        x, _ = cg(a_mat, g, x0=x, rtol=1e-4, maxiter=400, M=diags(1.0 / a_mat.diagonal()))
        r = x[t.j] - x[t.i] - t.need
        w = np.where(r < 0, t.low, t.high) / np.maximum(np.abs(r), 0.05)
    return np.rint(x).astype(int)


def move(t: Terms, n_labels: np.ndarray, step: int) -> np.ndarray:
    """Find optimal subset of bands to shift by ``step in {+1, -1}`` via s-t minimum cut."""
    if t.n == 0:
        return np.zeros(0, dtype=bool)
    d = n_labels[t.j] - n_labels[t.i]
    here, more, less = t.cost(d), t.cost(d + step), t.cost(d - step)
    one = np.zeros(t.n, dtype=np.int64)
    np.add.at(one, t.i, less - here)
    np.add.at(one, t.j, here - less)
    s, e = t.n, t.n + 1
    up, down = np.flatnonzero(one > 0), np.flatnonzero(one < 0)
    src = np.r_[t.i, np.full(len(up), s, dtype=np.int64), down]
    dst = np.r_[t.j, up, np.full(len(down), e, dtype=np.int64)]
    cap = np.r_[more + less - 2 * here, one[up], -one[down]]
    k = cap > 0
    g = csr_matrix((np.minimum(cap[k], 1_000_000_000).astype(np.int32), (src[k], dst[k])), shape=(t.n + 2, t.n + 2))
    g.sum_duplicates()
    g.data = np.minimum(g.data, 1_000_000_000).astype(np.int32)
    left = g - maximum_flow(g, s, e).flow
    left.data = np.maximum(left.data, 0)
    left.eliminate_zeros()
    seen = np.zeros(t.n + 2, dtype=bool)
    seen[breadth_first_order(left, s, return_predecessors=False)] = True
    return ~seen[: t.n]


def solve(
    t: Terms,
    n_labels: np.ndarray | None = None,
    most: int = 80,
    log: Any = None,
) -> tuple[np.ndarray, int]:
    """Find globally optimal integer band numbers ``(labels, min_energy)``."""
    n_curr = start(t) if n_labels is None else np.asarray(n_labels, dtype=int).copy()
    e = t.energy(n_curr)
    idle = 0
    step = 1
    for _ in range(most):
        new = n_curr + step * move(t, n_curr, step)
        g = t.energy(new)
        if log is not None:
            log(step, e, g)
        if g < e:
            n_curr, e, idle = new, g, 0
        else:
            idle, step = idle + 1, -step
            if idle == 2:
                return n_curr, e
    raise RuntimeError("no minimum within the allowed number of steps")


def price(
    t: Terms,
    n_labels: np.ndarray,
    group: np.ndarray | list[int],
    main: np.ndarray | list[int],
    number_val: int,
) -> int:
    """Energy increase when ``group`` is constrained to label ``number_val`` relative to fixed ``main``."""
    group_arr = np.asarray(group, dtype=int)
    main_arr = np.asarray(main, dtype=int)
    off = np.zeros(t.n, dtype=int)
    node = np.arange(t.n, dtype=int)
    for k, v in ((main_arr, n_labels[main_arr]), (group_arr, np.full(len(group_arr), number_val, dtype=int))):
        off[k] = v
        node[k] = main_arr[0]

    constrained = object.__new__(Terms)
    constrained.n, constrained.links = t.n, t.links
    constrained.low, constrained.high = t.low, t.high
    constrained.i = node[t.i]
    constrained.j = node[t.j]
    constrained.need = t.need - off[t.j] + off[t.i]

    first = n_labels - off
    first[main_arr[0]] = 0
    _, e = solve(constrained, first)
    return e - t.energy(n_labels)


# Sub-module compatibility views
field = SimpleNamespace(
    F4=F4,
    HOPS=HOPS,
    smooth=smooth,
    gradients=gradients,
    slopes=slopes,
    height=height,
    carrier=carrier,
    flatten=flatten,
    shifted=shifted,
    along_layers=along_layers,
    fibres=fibres,
    levels=levels,
)
bands = SimpleNamespace(
    WRITTEN=WRITTEN,
    BACK=BACK,
    STEPS=STEPS,
    classes=classes,
    Bands=Bands,
)
number = SimpleNamespace(
    SCALE=SCALE,
    SURE=SURE,
    MAYBE=MAYBE,
    FREE=FREE,
    BOND=BOND,
    FULL=FULL,
    Terms=Terms,
    start=start,
    move=move,
    solve=solve,
    price=price,
)
