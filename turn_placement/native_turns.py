"""Native-resolution winding cross-sections, seam verification, and banded turn solvers.

Provides:
- ``windings``: 3D winding-mesh plane slicing (pure-NumPy marching squares),
  arc-length resampling, angular coverage, and outward normal estimation.
- ``sheets``: cross-curve CT brightness profiling, bright-run support metrics,
  inter-turn sheet counting, and dynamic-programming continuous bright-line tracking.
- ``seams``: overlap/distance seam verification between consecutive windings,
  duplicate detection, spiral chain joining, and turn-ordering tables.
- ``banded`` & ``stacked``: exact s-t minimum-cut joint placement of spiral
  turns restricted to per-turn row bands at one or multiple axial heights,
  solved with ``scipy.sparse.csgraph.maximum_flow`` (zero ``ortools`` dependency).
- ``joint``: polar-flattened cross-section reward fields, structure-tensor
  lead tables, coarse-to-fine banded tracking, and full-turn path extraction.
"""
from __future__ import annotations

import glob
import itertools
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .ordered_turns import HARD, SCALE, _solve_min_cut

# Default affine axis transform (2.399 um axis control points -> 9.362 um voxel frame).
DEFAULT_AXIS_TRANSFORM = np.array([
    [-0.2569036650583705, -0.009715391643719536, 0.002790733227688403, 6677.364709056732],
    [0.009850885045974334, -0.25680016838938274, -0.0014215065457306453, 6689.120376657908],
    [0.0029113360690184954, -0.0014844301309079428, 0.257134581099402, 624.1652625002474],
])
M = DEFAULT_AXIS_TRANSFORM

BRIGHT = 85.0
OFF = np.arange(-12.0, 12.01, 0.5)
NEAR = 3.0
SIDE = np.arange(-8.0, 8.01, 0.5)
GAP_GREY = 70.0
LEAST = 3

SAME = 0.35
APART = 0.65
MIN_OVERLAP = 5.0
DROP = {42: 41, 46: 45}
MISSING = {(45, 47)}

AIR = 52.0
SHEET = 118.0
P0: dict[str, float] = dict(
    half=3.4,
    base=0.42,
    sharp=0.6,
    move=0.10,
    near=0.02,
    usual=12.0,
    least=4.5,
    step=3.0,
    along=8.0,
)


# ---------------------------------------------------------------------------
# Pure-NumPy 2D marching squares (replaces skimage.measure.find_contours)
# ---------------------------------------------------------------------------


def _find_contours_2d(Z: np.ndarray, level: float) -> list[np.ndarray]:
    """Extract 2D iso-contours ``Z == level`` as ordered ``(N, 2)`` ``(row, col)`` polylines."""
    arr = np.asarray(Z, dtype=float)
    H, W = arr.shape
    if H < 2 or W < 2:
        return []

    n_horiz = H * (W - 1)
    coords: dict[int, tuple[float, float]] = {}
    adj: dict[int, list[int]] = {}

    def _edge_point(r: int, c: int, side: int, z00: float, z01: float, z10: float, z11: float) -> int:
        if side == 0:
            eid = r * (W - 1) + c
            if eid not in coords:
                t = (level - z00) / (z01 - z00) if z01 != z00 else 0.5
                coords[eid] = (float(r), float(c + np.clip(t, 0.0, 1.0)))
        elif side == 2:
            eid = (r + 1) * (W - 1) + c
            if eid not in coords:
                t = (level - z10) / (z11 - z10) if z11 != z10 else 0.5
                coords[eid] = (float(r + 1), float(c + np.clip(t, 0.0, 1.0)))
        elif side == 3:
            eid = n_horiz + r * W + c
            if eid not in coords:
                t = (level - z00) / (z10 - z00) if z10 != z00 else 0.5
                coords[eid] = (float(r + np.clip(t, 0.0, 1.0)), float(c))
        else:
            eid = n_horiz + r * W + (c + 1)
            if eid not in coords:
                t = (level - z01) / (z11 - z01) if z11 != z01 else 0.5
                coords[eid] = (float(r + np.clip(t, 0.0, 1.0)), float(c + 1))
        return eid

    single_cases: dict[int, tuple[int, int]] = {
        1: (0, 3),
        14: (0, 3),
        2: (0, 1),
        13: (0, 1),
        4: (1, 2),
        11: (1, 2),
        8: (2, 3),
        7: (2, 3),
        3: (3, 1),
        12: (3, 1),
        6: (0, 2),
        9: (0, 2),
    }

    z00_arr, z01_arr = arr[:-1, :-1], arr[:-1, 1:]
    z10_arr, z11_arr = arr[1:, :-1], arr[1:, 1:]
    valid = np.isfinite(z00_arr) & np.isfinite(z01_arr) & np.isfinite(z10_arr) & np.isfinite(z11_arr)
    code_arr = (
        (z00_arr > level).astype(np.int8)
        | ((z01_arr > level).astype(np.int8) << 1)
        | ((z11_arr > level).astype(np.int8) << 2)
        | ((z10_arr > level).astype(np.int8) << 3)
    )
    rs, cs = np.nonzero(valid & (code_arr > 0) & (code_arr < 15))
    for r, c in zip(rs.tolist(), cs.tolist()):
        code = int(code_arr[r, c])
        z00, z01, z10, z11 = float(z00_arr[r, c]), float(z01_arr[r, c]), float(z10_arr[r, c]), float(z11_arr[r, c])
        if code in single_cases:
            segs = [single_cases[code]]
        else:
            high_center = 0.25 * (z00 + z01 + z10 + z11) > level
            if (code == 5 and high_center) or (code == 10 and not high_center):
                segs = [(0, 1), (2, 3)]
            else:
                segs = [(0, 3), (1, 2)]
        for s_a, s_b in segs:
            ea = _edge_point(r, c, s_a, z00, z01, z10, z11)
            eb = _edge_point(r, c, s_b, z00, z01, z10, z11)
            adj.setdefault(ea, []).append(eb)
            adj.setdefault(eb, []).append(ea)

    visited_edges: set[tuple[int, int]] = set()
    contours: list[np.ndarray] = []

    def _walk(start: int, close_cycle: bool) -> np.ndarray:
        pts = [coords[start]]
        curr = start
        while True:
            nxt = None
            for nb in adj.get(curr, ()):
                ekey = (curr, nb) if curr <= nb else (nb, curr)
                if ekey not in visited_edges:
                    visited_edges.add(ekey)
                    nxt = nb
                    break
            if nxt is None:
                break
            pts.append(coords[nxt])
            curr = nxt
            if close_cycle and curr == start:
                break
        return np.asarray(pts, dtype=float)

    # Trace open polylines from degree-1 endpoints first, then closed loops.
    for node in sorted(adj):
        if len(adj[node]) == 1:
            nb = adj[node][0]
            ekey = (node, nb) if node <= nb else (nb, node)
            if ekey not in visited_edges:
                contours.append(_walk(node, close_cycle=False))

    for node in sorted(adj):
        for nb in adj[node]:
            ekey = (node, nb) if node <= nb else (nb, node)
            if ekey not in visited_edges:
                contours.append(_walk(node, close_cycle=True))

    return contours


# ---------------------------------------------------------------------------
# Winding cross-sections (windings.py)
# ---------------------------------------------------------------------------


def axis_at(
    z: float,
    path: str | Path,
    transform: np.ndarray = DEFAULT_AXIS_TRANSFORM,
) -> tuple[float, float]:
    """Interpolate scroll axis ``(row_y, col_x)`` at height ``z`` from a JSON control-points file."""
    with open(path, encoding="utf-8") as fh:
        pts = json.load(fh)["control_points"]
    P = np.array([[p["x"], p["y"], p["z"]] for p in pts], dtype=float)
    Q = P @ transform[:, :3].T + transform[:, 3]
    Q = Q[np.argsort(Q[:, 2])]
    return float(np.interp(z, Q[:, 2], Q[:, 1])), float(np.interp(z, Q[:, 2], Q[:, 0]))


def load_windings(folder: str | Path, suffix: str = "_t2") -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load numbered ``wNNN<suffix>`` ``(X, Y, Z)`` coordinate grids from ``folder`` (NaN where ``<= 0``)."""
    import tifffile

    W_out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pattern = f"{folder}/w[0-9][0-9][0-9]{suffix}"
    for d in sorted(glob.glob(pattern)):
        X, Y, Z = (tifffile.imread(f"{d}/{a}.tif").astype(float) for a in "xyz")
        bad = (X <= 0) | (Y <= 0) | (Z <= 0)
        match = re.search(r"w(\d{3})" + re.escape(suffix) + r"$", d)
        if match is not None:
            W_out[int(match.group(1))] = tuple(np.where(bad, np.nan, a) for a in (X, Y, Z))  # type: ignore[assignment]
    return W_out


def cut_winding(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    z0: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Slice a 3D winding mesh ``(X, Y, Z)`` at plane ``z = z0``, ordered by grid column."""
    pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for c in _find_contours_2d(Z, z0):
        x, y = (ndi.map_coordinates(A, c.T, order=1) for A in (X, Y))
        ok = np.isfinite(x + y)
        xv, yv, kv = x[ok], y[ok], c[ok, 1]
        if len(xv) < 2 or np.hypot(np.diff(xv), np.diff(yv)).sum() < 30.0 or np.allclose(c[0], c[-1]):
            continue
        if kv[0] > kv[-1]:
            xv, yv, kv = xv[::-1], yv[::-1], kv[::-1]
        pieces.append((xv, yv, kv))

    keep: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for p in sorted(pieces, key=lambda item: -(item[2].max() - item[2].min())):
        span = p[2].max() - p[2].min()
        if not any(
            min(p[2].max(), q[2].max()) - max(p[2].min(), q[2].min()) > 0.5 * span
            for q in keep
        ):
            keep.append(p)
    return sorted(keep, key=lambda item: float(item[2][0]))


def curve(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    z0: float,
    cy: float,
    cx: float,
    step: float = 1.0,
) -> dict[str, np.ndarray] | None:
    """Resample a winding cross-section at ``z = z0`` at ~``step``-voxel arc-length spacing."""
    P = cut_winding(X, Y, Z, z0)
    if not P:
        return None
    R_out: dict[str, list[np.ndarray]] = dict(row=[], col=[], ang=[], s=[], new=[])
    last: float | None = None
    k_last = 0.0
    s0 = 0.0
    for x, y, k in P:
        d = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        g = d > np.r_[-1.0, d[:-1]]
        x, y, k, d = x[g], y[g], k[g], d[g]
        t = np.linspace(0.0, d[-1], max(2, int(round(d[-1] / step)) + 1))
        xs, ys = np.interp(t, d, x), np.interp(t, d, y)
        a = np.degrees(np.unwrap(np.arctan2(ys - cy, xs - cx)))
        if last is not None:
            exp = last + (k[0] - k_last) * 0.9
            a = a + 360.0 * round((exp - a[0]) / 360.0)
        last, k_last = float(a[-1]), float(k[-1])
        R_out["row"].append(ys)
        R_out["col"].append(xs)
        R_out["ang"].append(a)
        R_out["s"].append(t + s0)
        s0 += float(d[-1]) + 50.0
        f = np.zeros(len(t), dtype=bool)
        f[0] = True
        R_out["new"].append(f)
    return {key: np.concatenate(val) for key, val in R_out.items()}


def coverage(c: dict[str, np.ndarray], cell: float = 1.0) -> tuple[float, float]:
    """Angular coverage around the axis (in degrees, up to 360) and total unwrapped angular span."""
    bins = np.unique(np.floor(np.mod(c["ang"], 360.0) / cell).astype(int))
    return float(len(bins) * cell), float(c["ang"].max() - c["ang"].min())


def outward(
    c: dict[str, np.ndarray],
    cy: float,
    cx: float,
    h: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal ``(ny, nx)`` along curve ``c`` oriented outward from ``(cy, cx)``."""
    y, x = c["row"], c["col"]
    n = len(y)
    idx = np.arange(n)
    a, b = np.maximum(idx - h, 0), np.minimum(idx + h, n - 1)
    ty, tx = y[b] - y[a], x[b] - x[a]
    length = np.hypot(ty, tx) + 1e-9
    ny, nx = -tx / length, ty / length
    dot = ndi.uniform_filter1d(ny * (y - cy) + nx * (x - cx), min(201, max(n, 1)), mode="nearest")
    sign = np.where(dot >= 0.0, 1.0, -1.0)
    return ny * sign, nx * sign


# ---------------------------------------------------------------------------
# Brightness profiles & continuous sheet lines (sheets.py)
# ---------------------------------------------------------------------------


def profiles(
    I: np.ndarray,
    c: dict[str, np.ndarray],
    r0: float,
    c0: float,
    cy: float,
    cx: float,
    off: np.ndarray = OFF,
    along: int = 15,
    order: int = 1,
) -> np.ndarray:
    """Sample normal brightness profiles across curve ``c`` smoothed over ``along`` points."""
    ny, nx = outward(c, cy, cx)
    coords = [
        (c["row"] - r0)[:, None] + ny[:, None] * off,
        (c["col"] - c0)[:, None] + nx[:, None] * off,
    ]
    P = ndi.map_coordinates(I, coords, order=order, mode="constant")
    return ndi.uniform_filter1d(P.astype(np.float32), along, axis=0, mode="nearest")


def sheet_support(
    P: np.ndarray,
    off: np.ndarray = OFF,
    bright: float = BRIGHT,
    near: float = NEAR,
) -> dict[str, np.ndarray]:
    """Measure distance to nearest bright run, run centre, width, and ``ok`` mask along profiles ``P``."""
    B = P >= bright
    n, m = B.shape
    o = np.abs(off)[None, :]
    d = np.where(B, o, np.inf)
    j = d.argmin(1)
    gap = d[np.arange(n), j]
    hit = np.isfinite(gap)

    lo = np.where(~B, np.arange(m), -1)
    lo = np.maximum.accumulate(lo, axis=1)[np.arange(n), j]
    hi = np.where(~B, np.arange(m), m)
    hi = np.minimum.accumulate(hi[:, ::-1], axis=1)[:, ::-1][np.arange(n), j]

    whole = hit & (lo >= 0) & (hi < m)
    step = float(off[1] - off[0])
    a = np.where(whole, off[0] + (lo + 1) * step, np.nan)
    b = np.where(whole, off[0] + (hi - 1) * step, np.nan)
    return dict(
        gap=np.where(hit, gap, np.nan),
        centre=(a + b) / 2.0,
        width=b - a + step,
        ok=hit & (gap <= near),
        bright=P[np.arange(n), int(np.abs(off).argmin())],
    )


def further(
    I: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    step: int = 5,
    near: float = 5.0,
    edge: float = 6.0,
    wide: float = 2.0,
) -> np.ndarray:
    """Count intermediate papyrus sheets along chord segments connecting turn ``A`` to turn ``B``."""
    d = np.hypot(*(B - A).T)
    u = (B - A) / np.maximum(d[:, None], 1e-9)
    n_samples = int(2 * (float(d.max()) + 2 * edge)) + 1
    T = -edge + (d[:, None] + 2 * edge) * np.linspace(0.0, 1.0, n_samples)
    L = ndi.map_coordinates(I, [A[:, :1] + u[:, :1] * T, A[:, 1:] + u[:, 1:] * T], order=1)
    L = ndi.uniform_filter1d(L, max(1, 15 // step), axis=0, mode="nearest")
    out = np.full(len(A), -1, dtype=int)
    for k, (p, t) in enumerate(zip(L, T)):
        e = np.diff(np.r_[False, p >= BRIGHT, False].astype(int))
        a, b = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0] - 1
        if not len(a):
            continue
        lo, hi = t[a], t[b]
        da = np.maximum(np.maximum(lo, -hi), 0.0)
        db = np.maximum(np.maximum(lo - d[k], d[k] - hi), 0.0)
        x, y = int(da.argmin()), int(db.argmin())
        if da[x] <= near and db[y] <= near:
            out[k] = sum(
                hi[m] - lo[m] >= wide
                and p[b[m - 1] : a[m] + 1].min() < GAP_GREY
                and p[b[m] : a[m + 1] + 1].min() < GAP_GREY
                for m in range(x + 1, y)
            )
    return out


def share_near(
    F: dict[str, np.ndarray],
    p: np.ndarray,
    n: np.ndarray,
    window: float = 5.0,
    least: int = 5,
) -> np.ndarray:
    """Windowed share of chords reporting ``n > 0`` intermediate sheets within ``±window`` degrees."""
    out = np.full(len(F["w"]), np.nan)
    for w in np.unique(F["w"][p]):
        q = np.nonzero(F["w"][p] == w)[0]
        q = q[np.argsort(F["phi"][p[q]], kind="stable")]
        a = F["phi"][p[q]]
        c = np.r_[0, np.cumsum(n[q] >= 0)]
        v = np.r_[0, np.cumsum(n[q] > 0)]
        m = np.nonzero(F["w"] == w)[0]
        lo = np.searchsorted(a, F["phi"][m] - window)
        hi = np.searchsorted(a, F["phi"][m] + window)
        k = c[hi] - c[lo]
        out[m] = np.where(k >= least, (v[hi] - v[lo]) / np.maximum(k, 1), np.nan)
    return out


def bright_line(
    Ps: list[np.ndarray],
    off: np.ndarray = SIDE,
    air: float = 52.0,
    turn: float = 0.15,
    stay: float = 0.004,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact dynamic-programming trace of the most continuous bright line across profile stacks ``Ps``."""
    W_cnt = len(Ps)
    L_max = max(map(len, Ps))
    m = len(off)
    C = np.zeros((W_cnt, L_max, m), dtype=np.float32)
    rows = np.arange(W_cnt)
    for k, P in enumerate(Ps):
        C[k, : len(P)] = np.clip((BRIGHT - P) / (BRIGHT - air), 0.0, 1.5) + stay * np.abs(off)

    D = C[:, 0].copy()
    B = np.zeros((L_max, W_cnt, m), dtype=np.int8)
    for i in range(1, L_max):
        a = np.full((3, W_cnt, m), 1e9, dtype=np.float32)
        a[0] = D
        a[1, :, 1:] = D[:, :-1] + turn
        a[2, :, :-1] = D[:, 1:] + turn
        j = a.argmin(0)
        B[i] = j
        D = np.take_along_axis(a, j[None], 0)[0] + C[:, i]

    s = D.argmin(1)
    Q = np.zeros((W_cnt, L_max), dtype=int)
    Q[:, L_max - 1] = s
    for i in range(L_max - 1, 0, -1):
        j = B[i, rows, s]
        s = s - (j == 1) + (j == 2)
        Q[:, i - 1] = s

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k, P in enumerate(Ps):
        q = Q[k, : len(P)]
        d = np.r_[0, (P[np.arange(len(P)), q] < GAP_GREY).astype(int), 0]
        a_idx = np.nonzero(np.diff(d) == 1)[0]
        b_idx = np.nonzero(np.diff(d) == -1)[0]
        dark = np.zeros(len(P), dtype=bool)
        for x, y in zip(a_idx, b_idx):
            if y - x >= LEAST:
                dark[x:y] = True
        out.append((off[q], dark))
    return out


# ---------------------------------------------------------------------------
# Winding seam verification & spiral assembly (seams.py)
# ---------------------------------------------------------------------------


def _xy(c: dict[str, np.ndarray], q: Any = slice(None)) -> np.ndarray:
    return np.c_[c["row"][q], c["col"][q]]


def seam(cn: dict[str, np.ndarray], cm: dict[str, np.ndarray], pad: float = 8.0) -> dict[str, Any]:
    """Measure overlap and inter-curve distance at the seam from inner winding ``cn`` to outer ``cm``."""
    a0, b1 = float(cn["ang"].min()), float(cm["ang"].max())
    k = int(round((b1 - a0) / 360.0))
    ov = float(b1 - 360.0 * k - a0)
    res: dict[str, Any] = dict(
        k=k,
        at_deg=float((a0 + ov / 2.0) % 360.0),
        overlap_deg=ov,
        median=np.nan,
        p90=np.nan,
        inside=np.nan,
        outside=np.nan,
    )
    if ov <= 0:
        return res
    P = _xy(cn, (cn["ang"] >= a0) & (cn["ang"] <= a0 + ov))
    if len(P) == 0:
        return res

    def _dist(c: dict[str, np.ndarray], lo: float, hi: float) -> np.ndarray | None:
        q = (c["ang"] >= lo) & (c["ang"] <= hi)
        return cKDTree(_xy(c, q)).query(P)[0] if int(q.sum()) > 10 else None

    d = _dist(cm, b1 - ov - pad, b1)
    ins = _dist(cn, a0 + 360.0 - pad, a0 + ov + 360.0 + pad)
    outs = _dist(cm, b1 - ov - 360.0 - pad, b1 - 360.0 + pad)
    if d is not None:
        res["median"], res["p90"] = float(np.median(d)), float(np.percentile(d, 90))
    if ins is not None:
        res["inside"] = float(np.median(ins))
    if outs is not None:
        res["outside"] = float(np.median(outs))
    return res


def verdict(r: dict[str, Any]) -> str:
    """Classify a seam record ``r`` into ``'same sheet'``, ``'not the same sheet'``, ``'unclear'``, or ``'no overlap'``."""
    if not (r["overlap_deg"] >= MIN_OVERLAP) or not np.isfinite(r["median"]):
        return "no overlap"
    neighbors = [x for x in (r["inside"], r["outside"]) if np.isfinite(x)]
    if not neighbors:
        return "unclear"
    q = r["median"] / max(min(neighbors), 1e-9)
    if q <= SAME:
        return "same sheet"
    if q >= APART:
        return "not the same sheet"
    return "unclear"


def duplicate(cn: dict[str, np.ndarray], cm: dict[str, np.ndarray], near: float = 3.0) -> float:
    """Share of points of ``cn`` lying within ``near`` voxels of ``cm`` at the same unwrapped angle."""
    d, i = cKDTree(_xy(cm)).query(_xy(cn))
    return float(((d < near) & (np.abs(cn["ang"] - cm["ang"][i]) < 180.0)).mean())


def join(
    C: dict[int, dict[str, Any]],
    drop: dict[int, int] | set[int] = DROP,
    missing: set[tuple[int, int]] = MISSING,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Chain windings across verified ``'same sheet'`` seams and assign unwrapped spiral angle ``phi``."""
    keep = [n for n in sorted(C) if n not in drop]
    seams_out: list[dict[str, Any]] = []
    off = 0
    chain = 0
    C[keep[0]]["phi"] = C[keep[0]]["ang"].copy()
    C[keep[0]]["chain"] = 0
    for n, m in zip(keep, keep[1:]):
        r = seam(C[n], C[m])
        r.update(inner=n, outer=m, verdict=verdict(r))
        r["joined"] = int(r["verdict"] == "same sheet" and (n, m) not in missing)
        off -= r["k"]
        chain += 1 - r["joined"]
        C[m]["phi"] = C[m]["ang"] + 360.0 * off
        C[m]["chain"] = chain
        seams_out.append(r)
    return keep, seams_out


def spiral(C: dict[int, dict[str, Any]], keep: list[int]) -> dict[str, np.ndarray]:
    """Flatten kept windings into concatenated spiral point arrays."""
    keys = ("row", "col", "ang", "phi", "s", "new")
    F = {k: np.concatenate([C[n][k] for n in keep]) for k in keys}
    F["w"] = np.concatenate([np.full(len(C[n]["row"]), n, dtype=int) for n in keep])
    F["chain"] = np.concatenate([np.full(len(C[n]["row"]), C[n]["chain"], dtype=int) for n in keep])
    return F


def other_turn(F: dict[str, np.ndarray], reach: float = 60.0) -> np.ndarray:
    """Distance from each spiral point to the nearest point on a distinct turn within ``reach``."""
    P = np.c_[F["row"], F["col"]]
    tree = cKDTree(P)
    n = len(P)
    out = np.full(n, np.nan)
    todo = np.arange(n)
    for k in (32, 256, 2048):
        k_use = min(k, n)
        D, I = tree.query(P[todo], k=k_use, distance_upper_bound=reach)
        if k_use == 1:
            D, I = D[:, None], I[:, None]
        ok = I < n
        J = np.where(ok, I, 0)
        diff = ok & (
            (F["chain"][J] != F["chain"][todo][:, None])
            | (np.abs(F["phi"][J] - F["phi"][todo][:, None]) >= 180.0)
        )
        d = np.where(diff, D, np.inf).min(1)
        hit = np.isfinite(d)
        out[todo[hit]] = d[hit]
        todo = todo[~hit & ok.all(1)]
        if not len(todo):
            break
    return out


def gaps(
    F: dict[str, np.ndarray],
    cy: float,
    cx: float,
    step: int = 5,
    window: float = 12.0,
    reach: float = 300.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Signed radial distance from every ``step``-th point to the next outer turn (``phi - 360``)."""
    ny, nx = np.empty(len(F["row"])), np.empty(len(F["row"]))
    for n in np.unique(F["w"]):
        q = F["w"] == n
        ny[q], nx[q] = outward({k: F[k][q] for k in ("row", "col")}, cy, cx)
    P = np.c_[F["row"], F["col"]]
    idx = np.arange(0, len(P), step)
    out = np.full(len(idx), np.nan)
    order = np.argsort(F["phi"], kind="stable")
    ps = F["phi"][order]
    Q = P[order]
    lo = np.searchsorted(ps, F["phi"][idx] - 360.0 - window)
    hi = np.searchsorted(ps, F["phi"][idx] - 360.0 + window)
    for q_i, (p, a, b) in enumerate(zip(idx, lo, hi)):
        if b - a < 5 or np.abs(ps[a:b] - F["phi"][p] + 360.0).min() > 1.0:
            continue
        v = Q[a:b] - P[p]
        d = np.hypot(v[:, 0], v[:, 1])
        m = int(d.argmin())
        if d[m] < reach:
            out[q_i] = float(d[m]) if (v[m, 0] * ny[p] + v[m, 1] * nx[p] >= 0.0) else -float(d[m])
    return idx, out


def ends(
    F: dict[str, np.ndarray],
    i: np.ndarray,
    g: np.ndarray,
    limit: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chord endpoints between adjacent turns for points ``i[k]`` with gap ``1 < g <= limit``."""
    P = np.c_[F["row"], F["col"]]
    order = np.argsort(F["phi"], kind="stable")
    ps = F["phi"][order]
    Q = P[order]
    k = np.nonzero(np.isfinite(g) & (g > 1.0) & (g <= limit))[0]
    q = np.empty((len(k), 2), dtype=float)
    for a, j in enumerate(k):
        p = i[j]
        lo, hi = np.searchsorted(ps, [F["phi"][p] - 372.0, F["phi"][p] - 348.0])
        v = Q[lo:hi]
        q[a] = v[int(np.hypot(*(v - P[p]).T).argmin())]
    return k, P[i[k]], q


def order_table(F: dict[str, np.ndarray], i: np.ndarray, g: np.ndarray) -> list[dict[str, Any]]:
    """Per-winding summary of inter-turn gap quantiles, crossings, and order reversals."""
    rows_out: list[dict[str, Any]] = []
    for n in np.unique(F["w"]):
        q = F["w"][i] == n
        v = g[q]
        v = v[np.isfinite(v)]
        if len(v) < 5:
            continue
        t = np.sign(np.where(np.abs(v) >= 1.0, v, 0.0))
        t = t[t != 0]
        rows_out.append(dict(
            winding=int(n),
            points=int(len(v)),
            p05=float(np.percentile(v, 5)),
            median=float(np.median(v)),
            p95=float(np.percentile(v, 95)),
            smallest=float(np.abs(v).min()),
            crossings=int((np.diff(t) != 0).sum()) if len(t) > 1 else 0,
            reversed_share=float((v < -1.0).mean()),
        ))
    return rows_out


# ---------------------------------------------------------------------------
# Banded single-height turn solver (banded.py)
# ---------------------------------------------------------------------------


def banded_pairs(K: int, J: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Along-sheet neighbour relations ``(a, b, col)`` across ``K`` turns and ``J`` columns (seam included)."""
    idx = np.arange(K * J).reshape(K, J)
    a = np.r_[idx[:, :-1].ravel(), idx[:-1, -1]]
    b = np.r_[idx[:, 1:].ravel(), idx[1:, 0]]
    j = np.r_[np.broadcast_to(np.arange(J - 1), (K, J - 1)).ravel(), np.full(K - 1, J - 1)]
    return a, b, j


def look(M_tbl: np.ndarray | None, r: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Lookup ``M_tbl[r, j]`` extrapolated as identity beyond ``[0, len(M_tbl))``."""
    if M_tbl is None:
        return r
    n = len(M_tbl)
    clipped = M_tbl[np.clip(r, 0, n - 1), j]
    below = np.minimum(r, M_tbl[0][j])
    above = np.maximum(r, M_tbl[n - 1][j])
    return np.where((r >= 0) & (r < n), clipped, np.where(r < 0, below, above))


def solve_banded(
    cost: np.ndarray,
    base: np.ndarray,
    least: Any,
    step: int,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Exact s-t minimum-cut placement of ``K`` spiral turns within per-turn row bands ``[base, base + B)``."""
    K, J, B = cost.shape
    n = K * J * B
    c = np.rint(np.asarray(cost, dtype=float) * SCALE).astype(np.int64)

    def _col(v: Any) -> np.ndarray:
        return np.broadcast_to(np.asarray(v), (J,))

    least_c = _col(least).astype(int)
    move_c = _col(move)
    base_i = np.asarray(base, dtype=int)
    bf = base_i.ravel()
    r = np.arange(B)
    T: list[np.ndarray] = []
    H: list[np.ndarray] = []
    P: list[np.ndarray] = []
    src, snk = n, n + 1

    w = np.empty_like(c)
    w[..., 1:] = c[..., 1:] - c[..., :-1]
    w[..., 0] = 0

    def _out(t: np.ndarray, h: np.ndarray, p: np.ndarray) -> None:
        tf = t.ravel().astype(np.int64)
        if len(tf):
            T.append(tf)
            H.append(h.ravel().astype(np.int64))
            P.append(p.ravel().astype(np.int64))

    def _relate(a: np.ndarray, b: np.ndarray, to_fn: Any, cap: np.ndarray, is_hard: bool) -> None:
        q = to_fn(bf[a][:, None] + r) - bf[b][:, None]
        ia = a[:, None] * B + r
        v = np.broadcast_to(cap[:, None], q.shape)
        m = v > 0
        g = (q > 0) & (q < B) & m
        over = (q >= B) & m
        _out(ia[g], (b[:, None] * B + q)[g], v[g])
        _out(ia[over], np.full(int(over.sum()), snk, dtype=np.int64), v[over])
        if is_hard:
            return
        e = 0
        while True:
            e += 1
            q2 = to_fn(bf[a][:, None] - e) - bf[b][:, None]
            g2 = (q2 > 0) & m[:, :1]
            if not g2.any():
                break
            h2 = g2 & (q2 < B)
            k2 = np.nonzero(h2[:, 0])[0]
            _out(np.full(len(k2), src, dtype=np.int64), b[k2] * B + q2[k2, 0], v[k2, 0])

    nodes = np.arange(n).reshape(K * J, B)
    _out(np.full(K * J, src, dtype=np.int64), nodes[:, 0], np.full(K * J, HARD, dtype=np.int64))
    if B > 1:
        _out(nodes[:, 1:], nodes[:, :-1], np.full((K * J, B - 1), HARD, dtype=np.int64))

    a, b, j = banded_pairs(K, J)
    if len(a):
        one = np.full(len(a), HARD, dtype=np.int64)
        v_move = np.rint(move_c[j] * SCALE).astype(np.int64)
        jj = j[:, None]
        f_go = lambda x: look(go, x, jj)
        g_bk = lambda x: look(back, x, jj)
        _relate(a, b, lambda x: f_go(x) - step, one, True)
        _relate(b, a, lambda x: g_bk(x) - step, one, True)
        _relate(a, b, f_go, v_move, False)
        _relate(b, a, g_bk, v_move, False)

    if K > 1:
        ij = np.arange(K * J).reshape(K, J)
        ta, tb = ij[:-1].ravel(), ij[1:].ravel()
        tj = np.tile(np.arange(J), K - 1)
        _relate(ta, tb, lambda x: x + least_c[tj][:, None], np.full(len(ta), HARD, dtype=np.int64), True)
        for v_raw, t_raw, kind in soft:
            v_s = np.rint(_col(v_raw)[tj] * SCALE).astype(np.int64)
            t_s = _col(t_raw).astype(int)[tj][:, None]
            if kind == "lo":
                _relate(ta, tb, lambda x, ts=t_s: x + ts, v_s * (t_s[:, 0] > least_c[tj]), False)
            else:
                _relate(tb, ta, lambda x, ts=t_s: x - ts, v_s, False)

    wf = w.ravel()
    neg = np.nonzero(wf < 0)[0]
    _out(np.full(len(neg), src, dtype=np.int64), neg, -wf[neg])
    pos = np.nonzero(wf > 0)[0]
    _out(pos, np.full(len(pos), snk, dtype=np.int64), wf[pos])

    side = _solve_min_cut(n, np.concatenate(T), np.concatenate(H), np.concatenate(P), hard_cap=HARD)
    S_rel = side.reshape(K, J, B).sum(2) - 1
    if (S_rel < 0).any():
        raise ValueError("no placement inside the bands")
    S = S_rel + base_i
    if not check_banded(S, least, step, go, back):
        raise ValueError("no placement inside the bands")
    return S, energy_banded(cost, base_i, S, move, soft, go, back)


def check_banded(
    S: np.ndarray,
    least: Any,
    step: int,
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> bool:
    """Verify hard slope and inter-turn distance constraints for ``S`` (``K x J``)."""
    K, J = S.shape
    a, b, j = banded_pairs(K, J)
    s = S.ravel()
    along_ok = True
    if len(a):
        along_ok = bool(
            (s[b] >= look(go, s[a], j) - step).all()
            and (s[a] >= look(back, s[b], j) - step).all()
        )
    order_ok = True if K <= 1 else bool((np.diff(S, axis=0) >= np.broadcast_to(least, (J,))).all())
    return along_ok and order_ok


def banded_miss(
    sa: np.ndarray,
    sb: np.ndarray,
    j: np.ndarray,
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> np.ndarray:
    """Count rows by which transitions ``(sa -> sb)`` at columns ``j`` depart from ``(go, back)``."""
    n = np.zeros_like(np.asarray(sa), dtype=int)
    x = np.asarray(sa).copy()
    while True:
        bad = look(go, x, j) > sb
        if not bad.any():
            break
        n = n + bad
        x = np.where(bad, x - 1, x)
    x = np.asarray(sb).copy()
    while True:
        bad = look(back, x, j) > sa
        if not bad.any():
            return n
        n = n + bad
        x = np.where(bad, x - 1, x)


def energy_banded(
    cost: np.ndarray,
    base: np.ndarray,
    S: np.ndarray,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> float:
    """Evaluate exact banded objective for placement ``S``."""
    K, J = S.shape
    a, b, j = banded_pairs(K, J)
    s = S.ravel()
    unary_e = float(np.take_along_axis(np.asarray(cost, float), (S - base)[..., None], 2).sum())
    move_e = (
        float((np.broadcast_to(move, (J,))[j] * banded_miss(s[a], s[b], j, go, back)).sum())
        if len(a)
        else 0.0
    )
    soft_e = 0.0
    if K > 1:
        diffs = np.diff(S, axis=0)
        soft_e = float(sum(
            (
                np.broadcast_to(v, (J,))
                * np.clip((np.broadcast_to(t, (J,)) - diffs) * (1 if kind == "lo" else -1), 0, None)
            ).sum()
            for v, t, kind in soft
        ))
    return unary_e + move_e + soft_e


def brute_banded(
    cost: np.ndarray,
    base: np.ndarray,
    least: Any,
    step: int,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exhaustive reference solver for small banded problems."""
    K, J, B = cost.shape
    base_i = np.asarray(base, dtype=int)
    best: tuple[float, np.ndarray | None] = (np.inf, None)
    for tup in itertools.product(range(B), repeat=K * J):
        S = np.array(tup).reshape(K, J) + base_i
        if check_banded(S, least, step, go, back):
            e = energy_banded(cost, base_i, S, move, soft, go, back)
            if e < best[0] - 1e-12:
                best = (e, S)
    return best


# ---------------------------------------------------------------------------
# Multi-height stacked banded turn solver (stacked.py)
# ---------------------------------------------------------------------------


def relations(
    Z: int,
    K: int,
    J: int,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Index triples ``(along, between_turns, between_heights)`` for ``(Z, K, J)`` stacked bands."""
    a, b, j = banded_pairs(K, J)
    N = K * J
    at = np.arange(Z)[:, None]
    along = ((a + at * N).ravel(), (b + at * N).ravel(), (j + at * J).ravel())
    idx = np.arange(Z * N).reshape(Z, K, J)
    c = np.broadcast_to(np.arange(Z * J).reshape(Z, 1, J), (Z, K, J))
    turns_rel = (idx[:, :-1].ravel(), idx[:, 1:].ravel(), c[:, :-1].ravel())
    heights_rel = (idx[:-1].ravel(), idx[1:].ravel(), c[:-1].ravel())
    return along, turns_rel, heights_rel


def stacked_part(M_tbl: np.ndarray | None, z: int, J: int) -> np.ndarray | None:
    return None if M_tbl is None else M_tbl[:, z * J : (z + 1) * J]


def solve_stacked(
    cost: np.ndarray,
    base: np.ndarray,
    least: Any,
    step: int,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
    across: Any = 0.0,
    up: np.ndarray | None = None,
    down: np.ndarray | None = None,
    log: Any = None,
) -> tuple[np.ndarray, float]:
    """Exact joint s-t minimum-cut placement of ``K`` banded turns across ``Z`` heights."""
    Z, K, J, B = cost.shape
    N = Z * K * J
    n = N * B
    c = np.rint(np.asarray(cost, dtype=float) * SCALE).astype(np.int64)

    def _col(v: Any) -> np.ndarray:
        return np.broadcast_to(np.asarray(v), (Z, J)).ravel()

    least_c = _col(least).astype(int)
    base_i = np.asarray(base, dtype=int)
    bf = base_i.ravel()
    r = np.arange(B)
    T: list[np.ndarray] = []
    H: list[np.ndarray] = []
    P: list[np.ndarray] = []
    src, snk = n, n + 1

    w = np.empty_like(c)
    w[..., 1:] = c[..., 1:] - c[..., :-1]
    w[..., 0] = 0

    def _out(t: np.ndarray, h: np.ndarray, p: np.ndarray) -> None:
        tf = t.ravel().astype(np.int64)
        if len(tf):
            T.append(tf)
            H.append(h.ravel().astype(np.int64))
            P.append(p.ravel().astype(np.int64))

    def _relate(a: np.ndarray, b: np.ndarray, to_fn: Any, cap: np.ndarray, is_hard: bool) -> None:
        k = cap > 0
        if not k.any():
            return
        ak, bk, capk = a[k], b[k], cap[k]
        q = to_fn(bf[ak][:, None] + r, k) - bf[bk][:, None]
        ia = ak[:, None] * B + r
        v = np.broadcast_to(capk[:, None], q.shape)
        g = (q > 0) & (q < B)
        over = q >= B
        _out(ia[g], (bk[:, None] * B + q)[g], v[g])
        _out(ia[over], np.full(int(over.sum()), snk, dtype=np.int64), v[over])
        if is_hard:
            return
        e = 0
        while True:
            e += 1
            q2 = to_fn(bf[ak][:, None] - e, k) - bf[bk][:, None]
            g2 = q2 > 0
            if not g2.any():
                break
            k2 = np.nonzero((g2 & (q2 < B))[:, 0])[0]
            _out(np.full(len(k2), src, dtype=np.int64), bk[k2] * B + q2[k2, 0], capk[k2])

    nodes = np.arange(n).reshape(N, B)
    _out(np.full(N, src, dtype=np.int64), nodes[:, 0], np.full(N, HARD, dtype=np.int64))
    if B > 1:
        _out(nodes[:, 1:], nodes[:, :-1], np.full((N, B - 1), HARD, dtype=np.int64))

    (a, b, j), (ta, tb, tj), (ha, hb, hj) = relations(Z, K, J)

    def _price(v: Any, q_idx: np.ndarray) -> np.ndarray:
        return np.rint(_col(v)[q_idx] * SCALE).astype(np.int64)

    if len(a):
        f_go = lambda x, k: look(go, x, j[k][:, None])
        g_bk = lambda x, k: look(back, x, j[k][:, None])
        one = np.full(len(a), HARD, dtype=np.int64)
        _relate(a, b, lambda x, k: f_go(x, k) - step, one, True)
        _relate(b, a, lambda x, k: g_bk(x, k) - step, one, True)
        _relate(a, b, f_go, _price(move, j), False)
        _relate(b, a, g_bk, _price(move, j), False)

    if K > 1:
        _relate(ta, tb, lambda x, k: x + least_c[tj[k]][:, None], np.full(len(ta), HARD, dtype=np.int64), True)
        for v_raw, t_raw, kind in soft:
            t_col = _col(t_raw).astype(int)
            if kind == "lo":
                _relate(
                    ta,
                    tb,
                    lambda x, k, tc=t_col: x + tc[tj[k]][:, None],
                    _price(v_raw, tj) * (t_col[tj] > least_c[tj]),
                    False,
                )
            else:
                _relate(
                    tb,
                    ta,
                    lambda x, k, tc=t_col: x - tc[tj[k]][:, None],
                    _price(v_raw, tj),
                    False,
                )

    if Z > 1:
        _relate(ha, hb, lambda x, k: look(up, x, hj[k][:, None]), _price(across, hj), False)
        _relate(hb, ha, lambda x, k: look(down, x, hj[k][:, None]), _price(across, hj), False)

    wf = w.ravel()
    neg = np.nonzero(wf < 0)[0]
    _out(np.full(len(neg), src, dtype=np.int64), neg, -wf[neg])
    pos = np.nonzero(wf > 0)[0]
    _out(pos, np.full(len(pos), snk, dtype=np.int64), wf[pos])

    T_cat, H_cat, P_cat = np.concatenate(T), np.concatenate(H), np.concatenate(P)
    if log is not None:
        log("nodes", n, "arcs", len(T_cat))

    side = _solve_min_cut(n, T_cat, H_cat, P_cat, hard_cap=HARD)
    S_rel = side.reshape(Z, K, J, B).sum(3) - 1
    if (S_rel < 0).any():
        raise ValueError("no placement inside the bands")
    S = S_rel + base_i
    if not check_stacked(S, least_c.reshape(Z, J), step, go, back):
        raise ValueError("no placement inside the bands")
    return S, energy_stacked(cost, base_i, S, move, soft, go, back, across, up, down)


def check_stacked(
    S: np.ndarray,
    least: Any,
    step: int,
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
) -> bool:
    Z, _, J = S.shape
    l_arr = np.broadcast_to(np.asarray(least), (Z, J))
    return all(
        check_banded(S[z], l_arr[z], step, stacked_part(go, z, J), stacked_part(back, z, J))
        for z in range(Z)
    )


def energy_stacked(
    cost: np.ndarray,
    base: np.ndarray,
    S: np.ndarray,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
    across: Any = 0.0,
    up: np.ndarray | None = None,
    down: np.ndarray | None = None,
) -> float:
    Z, _, J = S.shape
    base_arr = np.asarray(base)

    def _col(v: Any) -> np.ndarray:
        return np.broadcast_to(np.asarray(v), (Z, J))

    e = sum(
        energy_banded(
            cost[z],
            base_arr[z],
            S[z],
            _col(move)[z],
            [(_col(v)[z], _col(t)[z], k) for v, t, k in soft],
            stacked_part(go, z, J),
            stacked_part(back, z, J),
        )
        for z in range(Z)
    )
    if Z <= 1:
        return float(e)
    _, _, (a, b, j) = relations(Z, S.shape[1], J)
    s = S.ravel()
    return float(e + (_col(across).ravel()[j] * banded_miss(s[a], s[b], j, up, down)).sum())


def brute_stacked(
    cost: np.ndarray,
    base: np.ndarray,
    least: Any,
    step: int,
    move: Any = 0.0,
    soft: Any = (),
    go: np.ndarray | None = None,
    back: np.ndarray | None = None,
    across: Any = 0.0,
    up: np.ndarray | None = None,
    down: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exhaustive reference solver for tiny stacked banded problems."""
    Z, K, J, B = cost.shape
    base_i = np.asarray(base, dtype=int)
    best: tuple[float, np.ndarray | None] = (np.inf, None)
    for tup in itertools.product(range(B), repeat=Z * K * J):
        S = np.array(tup).reshape(Z, K, J) + base_i
        if check_stacked(S, least, step, go, back):
            e = energy_stacked(cost, base_i, S, move, soft, go, back, across, up, down)
            if e < best[0] - 1e-12:
                best = (e, S)
    return best


# ---------------------------------------------------------------------------
# Polar flattening & joint cross-section tracker (joint.py, pure SciPy)
# ---------------------------------------------------------------------------


def blur(m: np.ndarray, sigma: float) -> np.ndarray:
    """Isotropic Gaussian smoothing in float32."""
    return ndi.gaussian_filter(np.asarray(m, dtype=np.float32), float(sigma), mode="nearest")


def radial_field(
    m: np.ndarray,
    cy: float,
    cx: float,
    sense: int = -1,
    air_thresh: float = 12.0,
    r_min: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute polar radius ``R``, monotonous radial potential ``U``, angle ``th``, and scroll mask ``inside``."""
    H, W = m.shape
    yy, xx = np.mgrid[:H, :W]
    dy = (yy - cy).astype(np.float32)
    dx = (xx - cx).astype(np.float32)
    R = np.hypot(dy, dx).astype(np.float32)
    th = np.mod(sense * np.arctan2(dy, dx), 2.0 * np.pi).astype(np.float32)
    inside = (blur(m, 6.0) > air_thresh) & (R >= r_min)
    U = R.copy()
    return U, R, th, inside


def radial_levels(
    U: np.ndarray,
    R: np.ndarray,
    u: np.ndarray,
    J: int,
    cy: float | None = None,
    cx: float | None = None,
    sense: int = -1,
) -> np.ndarray:
    """Invert ``U(r, ang) = u`` along ``J`` angular rays to return radii ``r`` of shape ``(len(u), J)``."""
    H, W = U.shape
    if cy is None or cx is None:
        idx_min = int(np.argmin(R))
        r0, c0 = divmod(idx_min, W)
        cy = float(r0) if cy is None else cy
        cx = float(c0) if cx is None else cx
    r_max = float(np.hypot(max(cy, H - cy), max(cx, W - cx)))
    r_grid = np.linspace(0.0, max(r_max, float(u[-1]) + 2.0), int(max(r_max, float(u[-1])) * 2) + 4)
    ang = sense * np.arange(J) * 2.0 * np.pi / J
    ys = cy + r_grid[:, None] * np.sin(ang)[None, :]
    xs = cx + r_grid[:, None] * np.cos(ang)[None, :]
    u_rays = ndi.map_coordinates(U, [ys, xs], order=1, mode="nearest")
    u_mono = np.maximum.accumulate(u_rays, axis=0)
    out = np.empty((len(u), J), dtype=np.float32)
    for j in range(J):
        out[:, j] = np.interp(u, u_mono[:, j], r_grid)
    return out


def flat_picture(
    planes: np.ndarray,
    cy: float,
    cx: float,
    lo: float = 300.0,
    du: float = 1.0,
    J: int = 1024,
    sense: int = -1,
    **kw: Any,
) -> dict[str, np.ndarray]:
    """Resample axial cross-section ``planes`` onto polar-flattened ``(u, ang)`` coordinates."""
    arr = np.asarray(planes, dtype=np.float32)
    m = arr.mean(0) if arr.ndim == 3 else arr
    U, R, _, inside = radial_field(m, cy, cx, sense=sense, **kw)
    hi = float(np.percentile(U[inside], 99.5)) if inside.any() else float(U.max())
    if hi <= lo + du:
        hi = lo + max(8.0 * du, 2.0 * du)
    u = np.arange(lo, hi, du, dtype=np.float32)
    r = radial_levels(U, R, u, J, cy=cy, cx=cx, sense=sense)
    ang = (sense * np.arange(J) * 2.0 * np.pi / J).astype(np.float32)
    x = (cx + r * np.cos(ang)).astype(np.float32)
    y = (cy + r * np.sin(ang)).astype(np.float32)
    P = ndi.map_coordinates(m, [y, x], order=1, mode="constant", cval=0.0)
    mask_src = (blur(m, 6.0) > 12.0).astype(np.float32)
    M_mask = ndi.map_coordinates(mask_src, [y, x], order=1, mode="constant", cval=0.0) > 0.5
    b = np.clip((P - AIR) / (SHEET - AIR), -0.2, 1.5) * M_mask
    return dict(b=b.astype(np.float32), r=r, u=u, ang=ang, mask=M_mask)


def reward(f: dict[str, np.ndarray], p: dict[str, float] = P0) -> np.ndarray:
    """Compute per-cell sheet centreline reward from flattened brightness ``f['b']`` and radii ``f['r']``."""
    b, r = f["b"], f["r"]
    J = b.shape[1]
    pad = min(16, J)
    arc = max(float(np.median(r)) * 2.0 * np.pi / J, 1e-3)
    wrapped = np.concatenate([b[:, -pad:], b, b[:, :pad]], axis=1).astype(np.float32)
    sigma_x = max(0.3, p["along"] / arc)
    smoothed = ndi.gaussian_filter(wrapped, (0.3, sigma_x), mode="nearest")
    b_s = smoothed[:, pad:-pad] if pad > 0 else smoothed

    dr = np.diff(r, axis=0, prepend=2 * r[:1] - r[1:2])
    A = np.cumsum(b_s * dr, axis=0)
    h = p["half"]
    F_band = np.empty_like(b_s)
    S_side = np.empty_like(b_s)
    for j in range(J):
        rj, aj = r[:, j], A[:, j]
        a_lo = np.interp(rj - h, rj, aj)
        c_hi = np.interp(rj + h, rj, aj)
        F_band[:, j] = (c_hi - a_lo) / (2.0 * h)
        S_side[:, j] = (np.interp(rj + 2.0 * h, rj, aj) - c_hi + a_lo - np.interp(rj - 2.0 * h, rj, aj)) / (
            2.0 * h
        )
    return np.where(f["mask"], F_band + p["sharp"] * (F_band - S_side) - p["base"], 0.0)


def flat_slopes(
    f: dict[str, np.ndarray],
    rows: float = 2.5,
    cols: float = 4.0,
    far: float = 0.05,
) -> np.ndarray:
    """Structure-tensor local sheet slope (rows per column) in polar-flattened coordinates."""
    b = f["b"].astype(np.float32)
    pad = min(32, b.shape[1])
    wrapped = np.concatenate([b[:, -pad:], b, b[:, :pad]], axis=1)
    g = ndi.gaussian_filter(wrapped, 1.0, mode="nearest")
    gx = ndi.sobel(g, axis=1, mode="nearest") / 8.0
    gy = ndi.sobel(g, axis=0, mode="nearest") / 8.0

    def _smooth(arr: np.ndarray, q: float) -> np.ndarray:
        return ndi.gaussian_filter(arr, (rows * q, cols * q), mode="nearest")

    A_raw, B_raw = gx * gy, gy * gy
    A = _smooth(A_raw, 1) + far * _smooth(A_raw, 3) + 1e-3 * _smooth(A_raw, 8)
    B = _smooth(B_raw, 1) + far * _smooth(B_raw, 3) + 1e-3 * _smooth(B_raw, 8)
    clipped = np.clip(-A / (B + 1e-7), -2.5, 2.5)
    return clipped[:, pad:-pad] if pad > 0 else clipped


def flat_lead(
    m: np.ndarray,
    a_: int,
    b: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Monotone ``(go, back)`` row tables on ``(a_ x b)`` cells from flattened slope field ``m``."""
    n, J = m.shape
    out = []
    for sign in (1, -1):
        r = np.repeat((np.arange(rows) * a_ + (a_ - 1) / 2.0)[:, None], cols, axis=1)
        c = np.arange(cols) * b + (b - 1) / 2.0
        for t in range(b):
            j = np.rint(c + sign * (t + 0.5)).astype(int) % J
            i = np.clip(r, 0, n - 1)
            k = np.floor(i).astype(int)
            q = i - k
            r = r + sign * ((1.0 - q) * m[k, j] + q * m[np.minimum(k + 1, n - 1), j])
        out.append(np.maximum.accumulate(np.rint((r - (a_ - 1) / 2.0) / a_).astype(int), axis=0))
    return out[0], np.roll(out[1], -1, axis=1)


def track_joint(
    f: dict[str, np.ndarray],
    p: dict[str, float] = P0,
    gap: float = 14.3,
    rows: int = 4,
    cols: int = 8,
    band: int = 40,
    finer: tuple[tuple[int, int, int], ...] = ((2, 4, 10),),
    extra: int = 4,
    lean: bool = True,
) -> tuple[np.ndarray, int, list[tuple[int, float, float, int]]]:
    """Coarse-to-fine banded joint turn placement on polar-flattened picture ``f``."""
    W = reward(f, p)
    n, J = W.shape
    M_sl = flat_slopes(f) if lean else None
    du = float(f["u"][1] - f["u"][0]) if len(f["u"]) > 1 else 1.0
    hr = np.median(np.diff(f["r"], axis=0), axis=0) / du
    K = int(np.ceil((n * du) / gap)) + extra
    out: list[tuple[int, float, float, int]] = []
    S: np.ndarray | None = None
    Q0 = np.empty((0, 0), dtype=float)
    b0 = cols

    for a, b, B in ((rows, cols, band), *finer):
        a_ = max(1, int(round(a / du)))
        m_rows, c_cols = n // a_, J // b
        w_blk = W[: m_rows * a_, : c_cols * b].reshape(m_rows, a_, c_cols, b)
        w = 0.5 * w_blk.mean(1).mean(-1) + 0.5 * w_blk.mean(-1).max(1)
        m, c = w.shape
        arc = float(np.median(f["r"])) * 2.0 * np.pi / c
        q = arc / 14.0
        cell = np.maximum(hr[: c * b].reshape(c, b).mean(1) * a_ * du, 1e-3)
        if S is None:
            centre = (np.arange(K)[:, None] + (np.arange(c) + 0.5) / c - extra / 2.0) * gap / du / a_
            lo = np.rint(centre).astype(int) - B // 2
        else:
            x = (np.arange(c) + 0.5) * b / b0 - 0.5
            i = np.floor(x).astype(int)
            t = x - i
            Q_pad = np.concatenate(
                [
                    np.r_[Q0[:1, :1], Q0[:-1, -1:]],
                    Q0,
                    np.r_[Q0[1:, :1], Q0[-1:, -1:]],
                ],
                axis=1,
            )
            lo = np.rint(((1.0 - t) * Q_pad[:, i + 1] + t * Q_pad[:, i + 2] - (a_ - 1) / 2.0) / a_).astype(int) - B // 2

        r_band = lo[..., None] + np.arange(B)
        cost = np.where(
            (r_band >= 0) & (r_band < m),
            -q * w[np.clip(r_band, 0, m - 1), np.arange(c)[None, :, None]],
            0.0,
        )
        st = max(1, int(np.ceil(p["step"] * arc / 14.0 * 4.0 / float(np.median(cell)))))
        least = np.maximum(1, np.floor(p["least"] / cell)).astype(int)
        go, bk = flat_lead(M_sl, a_, b, m, c) if (lean and M_sl is not None) else (None, None)
        t0 = time.time()
        S, e = solve_banded(
            cost,
            lo,
            least,
            st,
            move=p["move"] * cell / 4.0,
            soft=[(p["near"] * cell / 4.0 * q, np.maximum(least, np.rint(p["usual"] / cell)).astype(int), "lo")],
            go=go,
            back=bk,
        )
        border_hits = int(((S - lo <= 0) | (S - lo >= B - 1)).sum())
        out.append((K, round(e, 1), round(time.time() - t0, 3), border_hits))
        Q0 = S * a_ + (a_ - 1) / 2.0
        b0 = b
    return Q0, b0, out


def paths(
    f: dict[str, np.ndarray],
    Q: np.ndarray,
    b: int,
    starts: list[tuple[float, float]] | np.ndarray,
    cy: float,
    cx: float,
    turn: float = 363.0,
    reach: float = 8.0,
) -> list[np.ndarray]:
    """Trace Cartesian ``(row, col)`` one-turn paths starting near ``starts`` along placed turns ``Q``."""
    K, c = Q.shape
    n, J = f["r"].shape
    s = float(np.sign(f["ang"][1])) if len(f["ang"]) > 1 and f["ang"][1] != 0 else 1.0
    q = Q.ravel()
    jj = np.tile((np.arange(c) + 0.5) * b - 0.5, K)
    ok = (q >= 0) & (q <= n - 1)
    i = np.clip(np.floor(q).astype(int), 0, max(n - 2, 0))
    t = np.clip(q - i, 0.0, 1.0)
    j = np.clip(np.rint(jj).astype(int), 0, J - 1)
    i_next = np.minimum(i + 1, n - 1)
    rad = (1.0 - t) * f["r"][i, j] + t * f["r"][i_next, j]
    pos = (np.arange(K * c) + 0.5) / c
    out: list[np.ndarray] = []

    for y, x in starts:
        a = float((s * np.arctan2(y - cy, x - cx) / (2.0 * np.pi)) % 1.0)
        R0 = float(np.hypot(y - cy, x - cx))
        g = a + np.arange(K)
        v = np.interp(g, pos, rad, left=np.nan, right=np.nan)
        g2 = np.interp(g, pos, ok * 1.0) > 0.99
        d = np.where(np.isfinite(v) & g2, np.abs(v - R0), np.inf)
        k = int(d.argmin())
        if d[k] > reach:
            out.append(np.zeros((0, 2), dtype=float))
            continue
        z = np.arange(g[k], min(g[k] + turn / 360.0, float(pos[-1])), 1.0 / 720.0)
        vz = np.interp(z, pos, rad)
        oz = np.interp(z, pos, ok * 1.0) > 0.5
        m = len(z) if oz.all() else int(np.argmin(oz))
        z, vz = z[:m], vz[:m]
        th = s * 2.0 * np.pi * z
        out.append(np.c_[cy + vz * np.sin(th), cx + vz * np.cos(th)])
    return out


# Sub-module compatibility views
windings = SimpleNamespace(
    M=DEFAULT_AXIS_TRANSFORM,
    axis_at=axis_at,
    load=load_windings,
    cut=cut_winding,
    curve=curve,
    coverage=coverage,
    outward=outward,
)
sheets = SimpleNamespace(
    BRIGHT=BRIGHT,
    OFF=OFF,
    NEAR=NEAR,
    SIDE=SIDE,
    GAP_GREY=GAP_GREY,
    LEAST=LEAST,
    profiles=profiles,
    support=sheet_support,
    further=further,
    share_near=share_near,
    bright_line=bright_line,
)
seams = SimpleNamespace(
    SAME=SAME,
    APART=APART,
    MIN_OVERLAP=MIN_OVERLAP,
    DROP=DROP,
    MISSING=MISSING,
    seam=seam,
    verdict=verdict,
    duplicate=duplicate,
    join=join,
    spiral=spiral,
    other_turn=other_turn,
    gaps=gaps,
    ends=ends,
    order_table=order_table,
)
banded = SimpleNamespace(
    SCALE=SCALE,
    HARD=HARD,
    pairs=banded_pairs,
    look=look,
    solve=solve_banded,
    check=check_banded,
    miss=banded_miss,
    energy=energy_banded,
    brute=brute_banded,
)
stacked = SimpleNamespace(
    relations=relations,
    solve=solve_stacked,
    part=stacked_part,
    check=check_stacked,
    energy=energy_stacked,
    brute=brute_stacked,
)
joint = SimpleNamespace(
    AIR=AIR,
    SHEET=SHEET,
    P0=P0,
    flat_picture=flat_picture,
    reward=reward,
    slopes=flat_slopes,
    lead=flat_lead,
    track=track_joint,
    paths=paths,
)
