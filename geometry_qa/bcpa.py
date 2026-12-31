"""Balanced Constraint-Pair Agreement (BCPA) paired-arm reducer.

Scores two winding-field solver arms `(X, Y)` over admitted `CubeConstraints`
on their paired non-abstained intersection, computing per-group balanced
relative/same agreement `BCPA_G = 0.5 * (A_rel + A_same)`, the mean of
per-group differences `delta = mean_G(BCPA_G^X - BCPA_G^Y)`, per-arm and
intersection coverage, mirror-sign rates, and explicit non-finite and
int64-unrepresentable (`|w| >= 2**62`) abstention counters.

Pure stdlib + NumPy.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from geometry_qa.constraints import (
    CubeConstraints,
    EXCLUSION_REASONS,
    KIND_REL,
    KIND_SAME,
)

UNREPRESENTABLE_ABS = float(2**62)

__all__ = [
    "BcpaPairResult",
    "UNREPRESENTABLE_ABS",
    "quantize_half_even",
    "score_pair",
]


def quantize_half_even(w: np.ndarray) -> np.ndarray:
    """Round half-to-even (`np.rint`) and cast finite `|w| < 2**62` values to `int64`."""
    return np.rint(np.asarray(w, dtype=np.float64)).astype(np.int64)


@dataclass(frozen=True)
class BcpaPairResult:
    """Paired BCPA difference summary and diagnostics for arms `(X, Y)`."""

    available: bool
    delta: Optional[float]
    delta_by_group: Mapping[str, float]
    bcpa_by_group_x: Mapping[str, float]
    bcpa_by_group_y: Mapping[str, float]
    n_groups_defined: int
    groups_excluded_missing_class: int
    min_groups: int
    sigma: int
    n_constructed: int
    n_intersection_rel: int
    n_intersection_same: int
    coverage_x: Optional[float]
    coverage_y: Optional[float]
    coverage_intersection: Optional[float]
    only_x_rel: int
    only_y_rel: int
    only_x_same: int
    only_y_same: int
    a_rel_x: Optional[float]
    a_same_x: Optional[float]
    bcpa_x: Optional[float]
    mirror_rate_x: Optional[float]
    a_rel_y: Optional[float]
    a_same_y: Optional[float]
    bcpa_y: Optional[float]
    mirror_rate_y: Optional[float]
    cubes_excluded_by_reason: Mapping[str, int]
    nonfinite_abstained_x: int
    nonfinite_abstained_y: int
    unrepresentable_abstained_x: int
    unrepresentable_abstained_y: int

    def as_dict(self) -> Dict[str, Any]:
        """Serialize every field to JSON-ready Python builtins."""
        out: Dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            v = getattr(self, name)
            if isinstance(v, Mapping):
                out[name] = {str(k): _plain(x) for k, x in v.items()}
            else:
                out[name] = _plain(v)
        return out


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    raise TypeError(f"unexpected result value of type {type(v).__name__}")


def _frozen(d: Mapping) -> Mapping:
    return types.MappingProxyType(dict(d))


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(
        v, (bool, np.bool_)
    )


def _ratio(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def _balanced(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else (a + b) / 2.0


def _check_output(
    name: str, cube: CubeConstraints, out: Any
) -> Tuple[np.ndarray, np.ndarray]:
    if not (hasattr(out, "w") and hasattr(out, "mask")):
        raise ValueError(
            f"{name} output for cube {cube.cube_id!r} has no .w/.mask"
        )
    for field_name, arr in (("w", out.w), ("mask", out.mask)):
        if isinstance(arr, np.ma.MaskedArray):
            raise ValueError(
                f"arm {name} output for cube {cube.cube_id!r}: {field_name} is a numpy MaskedArray; "
                "pass a plain array and put abstentions in mask"
            )
    w = np.asarray(out.w)
    if w.dtype.kind != "f":
        raise ValueError(
            f"arm {name} output for cube {cube.cube_id!r}: w must be a real floating array, got dtype {w.dtype}"
        )
    w = w.astype(np.float64, copy=False)
    mask = np.asarray(out.mask)
    if mask.dtype != np.bool_:
        raise ValueError(
            f"{name} output for cube {cube.cube_id!r}: mask must be boolean, got {mask.dtype}"
        )
    if tuple(w.shape) != tuple(cube.shape) or tuple(mask.shape) != tuple(
        cube.shape
    ):
        raise ValueError(
            f"{name} output for cube {cube.cube_id!r}: w {w.shape} / mask {mask.shape} "
            f"!= cube shape {tuple(cube.shape)}"
        )
    return w, mask


def _check_point(cube: CubeConstraints, p: Tuple[int, int, int]) -> None:
    if not all(0 <= c < s for c, s in zip(p, cube.shape)):
        raise ValueError(
            f"cube {cube.cube_id!r}: constraint point {p} outside shape {tuple(cube.shape)}"
        )


def score_pair(
    cubes: Iterable[CubeConstraints],
    outputs_x: Mapping[str, Any],
    outputs_y: Mapping[str, Any],
    *,
    sigma: int = 1,
    min_groups: int = 2,
) -> BcpaPairResult:
    """Score paired arms `(X, Y)` against `CubeConstraints` with winding sign `sigma` (`+1` or `-1`)."""
    if not _is_strict_int(sigma) or int(sigma) not in (1, -1):
        raise ValueError(f"sigma must be the int +1 or -1, got {sigma!r}")
    if not _is_strict_int(min_groups) or int(min_groups) < 2:
        raise ValueError(
            f"min_groups must be an int >= 2, got {min_groups!r}"
        )
    sigma_int = int(sigma)
    min_groups_int = int(min_groups)
    cubes_tup = tuple(cubes)

    seen = set()
    for c in cubes_tup:
        if not isinstance(c, CubeConstraints):
            raise ValueError(
                f"cubes must hold CubeConstraints, got {type(c).__name__}"
            )
        if c.cube_id in seen:
            raise ValueError(f"duplicate cube_id {c.cube_id!r}")
        if not isinstance(c.constraints, tuple):
            raise ValueError(
                f"cube {c.cube_id!r}: constraints must be a tuple, got {type(c.constraints).__name__}"
            )
        seen.add(c.cube_id)

    excluded_by_reason = {r: 0 for r in EXCLUSION_REASONS}
    per_group: Dict[str, list[int]] = {}
    n_constructed = 0
    own_x = own_y = 0
    inter = {KIND_REL: 0, KIND_SAME: 0}
    only = {
        ("x", KIND_REL): 0,
        ("y", KIND_REL): 0,
        ("x", KIND_SAME): 0,
        ("y", KIND_SAME): 0,
    }
    sat = {
        ("x", KIND_REL): 0,
        ("y", KIND_REL): 0,
        ("x", KIND_SAME): 0,
        ("y", KIND_SAME): 0,
    }
    mirrored = {"x": 0, "y": 0}
    nonfinite = {"x": 0, "y": 0}
    unrepresentable = {"x": 0, "y": 0}

    for cube in cubes_tup:
        if not cube.admitted:
            reason_key = str(cube.exclusion_reason)
            excluded_by_reason[reason_key] = (
                excluded_by_reason.get(reason_key, 0) + 1
            )
            continue
        for name, mapping in (("X", outputs_x), ("Y", outputs_y)):
            if cube.cube_id not in mapping:
                raise ValueError(
                    f"admitted cube {cube.cube_id!r} has no arm {name} output"
                )
        wx, mx = _check_output("X", cube, outputs_x[cube.cube_id])
        wy, my = _check_output("Y", cube, outputs_y[cube.cube_id])
        g = per_group.setdefault(cube.group_id, [0, 0, 0, 0, 0, 0])

        for con in cube.constraints:
            _check_point(cube, con.p)
            _check_point(cube, con.q)
            n_constructed += 1
            state: Dict[str, Optional[int]] = {}
            for arm, w, m in (("x", wx, mx), ("y", wy, my)):
                masked = bool(m[con.p] or m[con.q])
                vp, vq = float(w[con.p]), float(w[con.q])
                finite = np.isfinite(vp) and np.isfinite(vq)
                if masked:
                    state[arm] = None
                elif not finite:
                    nonfinite[arm] += 1
                    state[arm] = None
                elif (
                    abs(vp) >= UNREPRESENTABLE_ABS
                    or abs(vq) >= UNREPRESENTABLE_ABS
                ):
                    unrepresentable[arm] += 1
                    state[arm] = None
                else:
                    qp, qq = quantize_half_even(np.array([vp, vq]))
                    state[arm] = int(qq) - int(qp)
            dx, dy = state["x"], state["y"]
            if dx is not None:
                own_x += 1
            if dy is not None:
                own_y += 1
            if dx is not None and dy is None:
                only[("x", con.kind)] += 1
            if dy is not None and dx is None:
                only[("y", con.kind)] += 1
            if dx is None or dy is None:
                continue
            inter[con.kind] += 1
            if con.kind == KIND_REL:
                g[0] += 1
                for arm, d, idx in (("x", dx, 2), ("y", dy, 4)):
                    if d == sigma_int:
                        sat[(arm, KIND_REL)] += 1
                        g[idx] += 1
                    elif d == -sigma_int:
                        mirrored[arm] += 1
            else:
                g[1] += 1
                for arm, d, idx in (("x", dx, 3), ("y", dy, 5)):
                    if d == 0:
                        sat[(arm, KIND_SAME)] += 1
                        g[idx] += 1

    delta_by_group: Dict[str, float] = {}
    bx: Dict[str, float] = {}
    by: Dict[str, float] = {}
    missing = 0
    for gid in sorted(per_group):
        n_rel, n_same, srx, ssx, sry, ssy = per_group[gid]
        if n_rel == 0 or n_same == 0:
            missing += 1
            continue
        bx[gid] = (srx / n_rel + ssx / n_same) / 2.0
        by[gid] = (sry / n_rel + ssy / n_same) / 2.0
        delta_by_group[gid] = bx[gid] - by[gid]

    n_def = len(delta_by_group)
    available = n_def >= min_groups_int
    delta = (sum(delta_by_group.values()) / n_def) if available else None

    n_ir, n_is = inter[KIND_REL], inter[KIND_SAME]
    a_rel_x, a_same_x = _ratio(sat[("x", KIND_REL)], n_ir), _ratio(
        sat[("x", KIND_SAME)], n_is
    )
    a_rel_y, a_same_y = _ratio(sat[("y", KIND_REL)], n_ir), _ratio(
        sat[("y", KIND_SAME)], n_is
    )

    return BcpaPairResult(
        available=available,
        delta=delta,
        delta_by_group=_frozen(delta_by_group),
        bcpa_by_group_x=_frozen(bx),
        bcpa_by_group_y=_frozen(by),
        n_groups_defined=n_def,
        groups_excluded_missing_class=missing,
        min_groups=min_groups_int,
        sigma=sigma_int,
        n_constructed=n_constructed,
        n_intersection_rel=n_ir,
        n_intersection_same=n_is,
        coverage_x=_ratio(own_x, n_constructed),
        coverage_y=_ratio(own_y, n_constructed),
        coverage_intersection=_ratio(n_ir + n_is, n_constructed),
        only_x_rel=only[("x", KIND_REL)],
        only_y_rel=only[("y", KIND_REL)],
        only_x_same=only[("x", KIND_SAME)],
        only_y_same=only[("y", KIND_SAME)],
        a_rel_x=a_rel_x,
        a_same_x=a_same_x,
        bcpa_x=_balanced(a_rel_x, a_same_x),
        mirror_rate_x=_ratio(mirrored["x"], n_ir),
        a_rel_y=a_rel_y,
        a_same_y=a_same_y,
        bcpa_y=_balanced(a_rel_y, a_same_y),
        mirror_rate_y=_ratio(mirrored["y"], n_ir),
        cubes_excluded_by_reason=_frozen(excluded_by_reason),
        nonfinite_abstained_x=nonfinite["x"],
        nonfinite_abstained_y=nonfinite["y"],
        unrepresentable_abstained_x=unrepresentable["x"],
        unrepresentable_abstained_y=unrepresentable["y"],
    )
