"""Deterministic 3-D cube pair-constraint builder (`REL` and `SAME`) with A1/A2 guards.

Constructs relative-winding (`REL`) and same-winding (`SAME`) voxel pair
constraints from a 3-D non-negative integer sheet-instance map `L`, a boolean
or `{0, 1}` uncertainty mask `U`, a dominant radial direction `e_c`, and an
umbilicus axis line `umbilicus_point + t * umbilicus_direction`:
- **Step 0 (A2)**: exact piecewise-quadratic line-to-box distance check
  excluding cubes within `rho_u` of the umbilicus axis.
- **Steps 1-6**: 26-neighbor interior eligibility, `g`-strided scan lines,
  maximal runs of length `>= r_min`, refold line rejection, gap-clean `REL`
  pair emission, and ordered `SAME` midpoint chaining.
- **A1 integrability**: directed `+1` potential consistency check over the
  induced `REL` instance graph.

Pure stdlib + NumPy.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

KIND_REL = "rel"
KIND_SAME = "same"
EXCLUDED_UMBILICUS = "umbilicus"
EXCLUDED_A1 = "a1_inconsistent"
EXCLUSION_REASONS = (EXCLUDED_UMBILICUS, EXCLUDED_A1)

COUNT_KEYS = (
    "lines_total",
    "lines_dropped_refold",
    "pairs_dropped_gap",
    "n_rel",
    "n_same",
    "n_components",
    "n_instances_with_runs",
)

__all__ = [
    "COUNT_KEYS",
    "CubeConstraints",
    "EXCLUDED_A1",
    "EXCLUDED_UMBILICUS",
    "EXCLUSION_REASONS",
    "KIND_REL",
    "KIND_SAME",
    "PairConstraint",
    "build_cube_constraints",
    "line_box_distance",
]


@dataclass(frozen=True)
class PairConstraint:
    """One `REL` or `SAME` pair constraint between cube-local `(z, y, x)` voxels `p` and `q`."""

    kind: str
    p: Tuple[int, int, int]
    q: Tuple[int, int, int]


@dataclass(frozen=True)
class CubeConstraints:
    """Admitted or excluded constraint set and diagnostic counts for one 3-D cube."""

    cube_id: str
    group_id: str
    shape: Tuple[int, int, int]
    admitted: bool
    exclusion_reason: Optional[str]
    constraints: Tuple[PairConstraint, ...]
    counts: Mapping[str, int]


def _frozen(mapping: Dict[str, int]) -> types.MappingProxyType:
    return types.MappingProxyType(dict(mapping))


def _vec3(name: str, value, *, nonzero: bool) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a length-3 real vector, got {value!r}"
        ) from None
    if arr.shape != (3,):
        raise ValueError(
            f"{name} must be a length-3 real vector, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if nonzero and not np.any(arr != 0.0):
        raise ValueError(f"{name} must be non-zero")
    return arr


def _positive_int(name: str, value) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return int(value)


def _validate_arrays(L, U) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(L, np.ndarray) or L.ndim != 3:
        raise ValueError("L must be a 3-D numpy array")
    if L.dtype == np.bool_ or not np.issubdtype(L.dtype, np.integer):
        raise ValueError(f"L must have an integer dtype, got {L.dtype}")
    if L.size and int(L.min()) < 0:
        raise ValueError("L must hold no negative instance ids")
    if L.size and int(L.max()) > int(np.iinfo(np.int64).max):
        raise ValueError("L must hold no instance id above the int64 maximum")
    if not isinstance(U, np.ndarray) or U.shape != L.shape:
        raise ValueError(f"U must be a numpy array of shape {L.shape}")
    if U.dtype != np.bool_:
        if not np.issubdtype(U.dtype, np.integer):
            raise ValueError(
                f"U must be boolean or 0/1 integer, got dtype {U.dtype}"
            )
        if not np.all((U == 0) | (U == 1)):
            raise ValueError("U must hold only 0 and 1")
    return np.ascontiguousarray(L, dtype=np.int64), np.ascontiguousarray(U != 0)


def _line_box_distance_sq(
    a: np.ndarray, d: np.ndarray, shape: Sequence[int]
) -> float:
    lo = np.zeros(3)
    hi = np.asarray(shape, dtype=np.float64) - 1.0
    breaks = []
    for i in range(3):
        if d[i] != 0.0:
            breaks.append((lo[i] - a[i]) / d[i])
            breaks.append((hi[i] - a[i]) / d[i])
    breaks = sorted(set(breaks))

    def f(t: float) -> float:
        x = a + t * d
        below = np.where(x < lo, lo - x, 0.0)
        above = np.where(x > hi, x - hi, 0.0)
        return float(np.sum(below * below + above * above))

    candidates = list(breaks)
    edges = [breaks[0] - 1.0] + breaks + [breaks[-1] + 1.0]
    for k in range(len(edges) - 1):
        t_lo, t_hi = edges[k], edges[k + 1]
        unbounded_lo, unbounded_hi = k == 0, k == len(edges) - 2
        mid = 0.5 * (t_lo + t_hi)
        x = a + mid * d
        qa = 0.0
        qb = 0.0
        for i in range(3):
            if x[i] < lo[i]:
                c = a[i] - lo[i]
            elif x[i] > hi[i]:
                c = a[i] - hi[i]
            else:
                continue
            qa += d[i] * d[i]
            qb += 2.0 * c * d[i]
        if qa > 0.0:
            t_star = -qb / (2.0 * qa)
            if (unbounded_lo or t_star >= t_lo) and (
                unbounded_hi or t_star <= t_hi
            ):
                candidates.append(t_star)
    return min(f(t) for t in candidates)


def line_box_distance(point, direction, shape) -> float:
    """Exact Euclidean distance between infinite line `point + t * direction` and voxel-center box."""
    a = _vec3("point", point, nonzero=False)
    d = _vec3("direction", direction, nonzero=True)
    return math.sqrt(_line_box_distance_sq(a, d, tuple(int(n) for n in shape)))


def _eligible(ids: np.ndarray, unc: np.ndarray) -> np.ndarray:
    out = np.zeros(ids.shape, dtype=bool)
    if min(ids.shape) < 3:
        return out
    core = ids[1:-1, 1:-1, 1:-1]
    ok = (core > 0) & ~unc[1:-1, 1:-1, 1:-1]
    z_dim, y_dim, x_dim = ids.shape
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                shifted = ids[
                    1 + dz : z_dim - 1 + dz,
                    1 + dy : y_dim - 1 + dy,
                    1 + dx : x_dim - 1 + dx,
                ]
                ok &= shifted == core
    out[1:-1, 1:-1, 1:-1] = ok
    return out


def _runs(
    ids_line: np.ndarray, elig_line: np.ndarray, r_min: int
) -> List[Tuple[int, int, int]]:
    runs = []
    n = ids_line.shape[0]
    t = 0
    while t < n:
        if not elig_line[t]:
            t += 1
            continue
        ident = int(ids_line[t])
        t0 = t
        while (
            t + 1 < n and elig_line[t + 1] and int(ids_line[t + 1]) == ident
        ):
            t += 1
        if t - t0 + 1 >= r_min:
            runs.append((t0, t, ident))
        t += 1
    return runs


def _a1_check(edges: List[Tuple[int, int]]) -> Tuple[bool, int]:
    adj: Dict[int, List[Tuple[int, int]]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append((b, 1))
        adj.setdefault(b, []).append((a, -1))
    phi: Dict[int, int] = {}
    components = 0
    consistent = True
    for start in sorted(adj):
        if start in phi:
            continue
        components += 1
        phi[start] = 0
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt, w in adj[node]:
                want = phi[node] + w
                if nxt not in phi:
                    phi[nxt] = want
                    stack.append(nxt)
                elif phi[nxt] != want:
                    consistent = False
    return consistent, components


def build_cube_constraints(
    L: np.ndarray,
    U: np.ndarray,
    *,
    e_c,
    umbilicus_point,
    umbilicus_direction,
    rho_u: float,
    g: int,
    r_min: int,
    cube_id: str,
    group_id: str,
) -> CubeConstraints:
    """Build `REL` and `SAME` pair constraints for one 3-D instance-labeled cube."""
    ids, unc = _validate_arrays(L, U)
    e = _vec3("e_c", e_c, nonzero=True)
    point = _vec3("umbilicus_point", umbilicus_point, nonzero=False)
    direction = _vec3("umbilicus_direction", umbilicus_direction, nonzero=True)
    if (
        isinstance(rho_u, (bool, np.bool_))
        or not isinstance(rho_u, Real)
        or not math.isfinite(float(rho_u))
        or float(rho_u) < 0.0
    ):
        raise ValueError(f"rho_u must be a finite real >= 0, got {rho_u!r}")
    g_int = _positive_int("g", g)
    r_min_int = _positive_int("r_min", r_min)
    shape = (int(ids.shape[0]), int(ids.shape[1]), int(ids.shape[2]))

    if _line_box_distance_sq(point, direction, shape) <= float(rho_u) ** 2:
        return CubeConstraints(
            cube_id=cube_id,
            group_id=group_id,
            shape=shape,
            admitted=False,
            exclusion_reason=EXCLUDED_UMBILICUS,
            constraints=(),
            counts=_frozen({}),
        )

    a_c = int(np.argmax(np.abs(e)))
    s_c = 1 if e[a_c] > 0 else -1
    u_ax, v_ax = [ax for ax in range(3) if ax != a_c]
    n = shape[a_c]

    elig = _eligible(ids, unc)
    order = (u_ax, v_ax, a_c)
    ids_t = np.transpose(ids, order)
    elig_t = np.transpose(elig, order)
    unc_t = np.transpose(unc, order)
    if s_c < 0:
        ids_t, elig_t, unc_t = ids_t[..., ::-1], elig_t[..., ::-1], unc_t[..., ::-1]

    def voxel(u: int, v: int, t: int) -> Tuple[int, int, int]:
        c = [0, 0, 0]
        c[u_ax], c[v_ax] = u, v
        c[a_c] = t if s_c > 0 else n - 1 - t
        return (int(c[0]), int(c[1]), int(c[2]))

    lines_total = 0
    dropped_refold = 0
    dropped_gap = 0
    rel_constraints: List[PairConstraint] = []
    rel_edges: List[Tuple[int, int]] = []
    midpoints: Dict[int, List[Tuple[int, int, int]]] = {}

    for u in range(0, shape[u_ax], g_int):
        for v in range(0, shape[v_ax], g_int):
            lines_total += 1
            line_ids = ids_t[u, v]
            line_unc = unc_t[u, v]
            runs = _runs(line_ids, elig_t[u, v], r_min_int)
            owners = [r[2] for r in runs]
            if len(owners) != len(set(owners)):
                dropped_refold += 1
                continue
            mids = [voxel(u, v, (t0 + t1) // 2) for t0, t1, _ in runs]
            for (_t0, _t1, ident), mid in zip(runs, mids):
                midpoints.setdefault(ident, []).append(mid)
            for i in range(len(runs) - 1):
                left, right = runs[i], runs[i + 1]
                gap_ids = line_ids[left[1] + 1 : right[0]]
                gap_unc = line_unc[left[1] + 1 : right[0]]
                allowed = (
                    (gap_ids == 0)
                    | (gap_ids == left[2])
                    | (gap_ids == right[2])
                )
                if np.any(gap_unc) or not np.all(allowed):
                    dropped_gap += 1
                    continue
                rel_constraints.append(
                    PairConstraint(KIND_REL, mids[i], mids[i + 1])
                )
                rel_edges.append((left[2], right[2]))

    same_constraints: List[PairConstraint] = []
    for ident in sorted(midpoints):
        pts = midpoints[ident]
        for p, q in zip(pts[:-1], pts[1:]):
            same_constraints.append(PairConstraint(KIND_SAME, p, q))

    consistent, n_components = _a1_check(rel_edges)
    counts = {
        "lines_total": lines_total,
        "lines_dropped_refold": dropped_refold,
        "pairs_dropped_gap": dropped_gap,
        "n_rel": len(rel_constraints),
        "n_same": len(same_constraints),
        "n_components": n_components,
        "n_instances_with_runs": len(midpoints),
    }
    if not consistent:
        counts["n_rel"] = 0
        counts["n_same"] = 0
        return CubeConstraints(
            cube_id=cube_id,
            group_id=group_id,
            shape=shape,
            admitted=False,
            exclusion_reason=EXCLUDED_A1,
            constraints=(),
            counts=_frozen(counts),
        )
    return CubeConstraints(
        cube_id=cube_id,
        group_id=group_id,
        shape=shape,
        admitted=True,
        exclusion_reason=None,
        constraints=tuple(rel_constraints + same_constraints),
        counts=_frozen(counts),
    )
