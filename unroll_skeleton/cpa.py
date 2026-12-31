"""Constraint parser, synthetic constraint generator, CPA curve reducer, and consistency guard.

Evaluates a winding solver's `(W, M)` output (`UnrollOutput`) against winding
constraints (`Constraint`):
- **abstained** if any constraint point falls in `M`;
- **satisfied** if half-to-even quantized `W` (`solver_s.quantize_field`)
  reproduces the constraint's integer winding relation;
- **violated** otherwise.

Also computes confidence-ranked agreement-coverage curves (`agreement_coverage_curve`)
and 2-D/3-D winding-jump internal-consistency guard statistics (`consistency_guard`).

Pure NumPy. Zero accelerator or network dependencies.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, NamedTuple, Sequence

import numpy as np

from unroll_skeleton.contract import (
    CPAPoint,
    Constraint,
    ConstraintKind,
    GuardResult,
    UnrollOutput,
    Verdict,
)
from unroll_skeleton.solver_s import quantize_field as _quantize_field

__all__ = [
    "NON_CROSSING_UNDERIVABLE",
    "SENTINEL",
    "ConstraintVerdict",
    "agreement_coverage_curve",
    "compute_wjf_3d",
    "consistency_guard",
    "parse_wrap_labels",
    "score_constraints",
    "synthesize_constraints",
    "winding_jump_pair_stats",
]

NON_CROSSING_UNDERIVABLE = -1
SENTINEL = int(np.iinfo(np.int64).min)

_DEFAULT_KINDS: tuple[ConstraintKind, ...] = (
    "same_winding",
    "relative_winding",
    "absolute_winding",
)


class ConstraintVerdict(NamedTuple):
    """Resolution of one `Constraint` against a scored winding field."""

    constraint: Constraint
    verdict: Verdict


def _require_finite_unmasked(w: np.ndarray, mask: np.ndarray) -> None:
    """Fail loudly if any non-abstained voxel of `w` is NaN or infinite."""
    unmasked = w[~mask]
    if unmasked.size and not np.isfinite(unmasked).all():
        raise ValueError(
            "unroll_output.w has a non-finite value (NaN/inf) at a voxel "
            "not marked abstained in mask; refusing to quantize or score"
        )


def _quantize_masked(w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    safe_w = np.where(mask, 0.0, np.asarray(w, dtype=np.float64))
    return np.array(_quantize_field(safe_w), dtype=np.int64, copy=True)


def winding_jump_pair_stats(
    labels_2d: np.ndarray, *, col_periodic: bool = True
) -> dict[str, int]:
    """Count 2-D adjacent-voxel winding jumps (`|a - b| > 1`), skipping `SENTINEL`."""
    arr = np.asarray(labels_2d, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D labels array, got ndim={arr.ndim}")

    evaluated = 0
    unexpected = 0

    def _accum(lhs: np.ndarray, rhs: np.ndarray) -> None:
        nonlocal evaluated, unexpected
        valid = (lhs != SENTINEL) & (rhs != SENTINEL)
        if not np.any(valid):
            return
        evaluated += int(np.count_nonzero(valid))
        diffs = np.abs(lhs[valid] - rhs[valid])
        unexpected += int(np.count_nonzero(diffs > 1))

    if arr.shape[0] >= 2:
        _accum(arr[:-1, :], arr[1:, :])
    if arr.shape[1] >= 2:
        _accum(arr[:, :-1], arr[:, 1:])
        if col_periodic:
            _accum(arr[:, -1], arr[:, 0])

    return {"evaluated_pairs": evaluated, "unexpected": unexpected}


def compute_wjf_3d(labels_3d: np.ndarray) -> dict[str, float | int]:
    """Count 3-D non-periodic adjacent-voxel winding jumps (`|a - b| > 1`), skipping `SENTINEL`."""
    arr = np.asarray(labels_3d, dtype=np.int64)
    if arr.ndim != 3:
        raise ValueError(f"expected 3-D labels array, got ndim={arr.ndim}")

    evaluated = 0
    unexpected = 0
    for axis in range(3):
        if arr.shape[axis] < 2:
            continue
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[axis] = slice(0, arr.shape[axis] - 1)
        sl_b[axis] = slice(1, arr.shape[axis])
        lhs = arr[tuple(sl_a)]
        rhs = arr[tuple(sl_b)]
        valid = (lhs != SENTINEL) & (rhs != SENTINEL)
        if not np.any(valid):
            continue
        evaluated += int(np.count_nonzero(valid))
        unexpected += int(np.count_nonzero(np.abs(lhs[valid] - rhs[valid]) > 1))

    wjf = float(unexpected / evaluated) if evaluated > 0 else 0.0
    return {
        "evaluated_pairs": evaluated,
        "unexpected": unexpected,
        "wjf": wjf,
    }


def synthesize_constraints(
    true_winding: np.ndarray,
    *,
    n_collections: int,
    points_per_collection: int,
    seed: int,
    kinds: tuple[ConstraintKind, ...] = _DEFAULT_KINDS,
) -> tuple[Constraint, ...]:
    """Generate deterministic synthetic constraints satisfied by `true_winding`."""
    if n_collections < 1:
        raise ValueError(f"n_collections must be >= 1, got {n_collections}")
    if points_per_collection < 1:
        raise ValueError(
            f"points_per_collection must be >= 1, got {points_per_collection}"
        )
    for kind in kinds:
        if kind not in _DEFAULT_KINDS:
            raise ValueError(f"unknown constraint kind {kind!r}")

    truth = np.asarray(true_winding)
    unique_values = [int(v) for v in np.unique(truth)]
    coords_by_value: dict[int, np.ndarray] = {
        v: np.argwhere(truth == v) for v in unique_values
    }

    eligible_same: list[int] = []
    if "same_winding" in kinds:
        eligible_same = [
            v for v in unique_values if coords_by_value[v].shape[0] >= 2
        ]
        if not eligible_same:
            raise ValueError(
                "no truth value has >= 2 voxels; cannot build any "
                "same_winding constraint"
            )
    if "relative_winding" in kinds and len(unique_values) < 2:
        raise ValueError(
            "true_winding has < 2 distinct values; cannot build a "
            "nonzero-offset relative_winding constraint"
        )

    all_coords = np.argwhere(np.ones(truth.shape, dtype=bool))
    rng = np.random.default_rng(seed)
    constraints: list[Constraint] = []

    for i in range(n_collections):
        collection_id = f"synthetic-col-{i:05d}"
        for _draw in range(points_per_collection):
            for kind in kinds:
                if kind == "absolute_winding":
                    idx = int(rng.integers(0, all_coords.shape[0]))
                    p = tuple(int(c) for c in all_coords[idx])
                    constraints.append(
                        Constraint(
                            kind="absolute_winding",
                            points=(p,),
                            collection_id=collection_id,
                            offset=int(truth[p]),
                        )
                    )
                elif kind == "same_winding":
                    v = eligible_same[int(rng.integers(0, len(eligible_same)))]
                    coords_v = coords_by_value[v]
                    two = rng.choice(coords_v.shape[0], size=2, replace=False)
                    p1 = tuple(int(c) for c in coords_v[int(two[0])])
                    p2 = tuple(int(c) for c in coords_v[int(two[1])])
                    constraints.append(
                        Constraint(
                            kind="same_winding",
                            points=(p1, p2),
                            collection_id=collection_id,
                            offset=0,
                        )
                    )
                elif kind == "relative_winding":
                    v1_i, v2_i = (
                        int(x)
                        for x in rng.choice(
                            len(unique_values), size=2, replace=False
                        )
                    )
                    v1, v2 = unique_values[v1_i], unique_values[v2_i]
                    p1 = tuple(
                        int(c)
                        for c in coords_by_value[v1][
                            int(rng.integers(0, coords_by_value[v1].shape[0]))
                        ]
                    )
                    p2 = tuple(
                        int(c)
                        for c in coords_by_value[v2][
                            int(rng.integers(0, coords_by_value[v2].shape[0]))
                        ]
                    )
                    constraints.append(
                        Constraint(
                            kind="relative_winding",
                            points=(p1, p2),
                            collection_id=collection_id,
                            offset=v2 - v1,
                        )
                    )
    return tuple(constraints)


def _records_from_json_obj(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        list_values = [v for v in obj.values() if isinstance(v, list)]
        if len(list_values) == 1:
            return list_values[0]
        raise ValueError(
            "parse_wrap_labels expected a list of record dicts or a dict with "
            f"exactly one list-valued key; got keys {sorted(obj)!r}"
        )
    raise TypeError(
        f"expected a list or dict JSON object, got {type(obj).__name__}"
    )


def parse_wrap_labels(
    obj: Any,
    *,
    collection_key: str,
    point_key: str = "p",
    winding_key: str = "wind_a",
) -> tuple[Constraint, ...]:
    """Parse pairwise `same_winding` and `relative_winding` constraints from loaded JSON records."""
    records = _records_from_json_obj(obj)
    for i, rec in enumerate(records):
        if collection_key not in rec:
            raise KeyError(
                f"record {i} has no {collection_key!r} key; keys were {sorted(rec)!r}"
            )
        if point_key not in rec:
            raise KeyError(
                f"record {i} has no {point_key!r} key; keys were {sorted(rec)!r}"
            )
        if winding_key not in rec:
            raise KeyError(
                f"record {i} has no {winding_key!r} key; keys were {sorted(rec)!r}"
            )

    by_collection: dict[Any, list[tuple[tuple[int, ...], int]]] = {}
    for rec in records:
        cid = rec[collection_key]
        point = tuple(int(round(float(c))) for c in rec[point_key])
        wind = int(round(float(rec[winding_key])))
        by_collection.setdefault(cid, []).append((point, wind))

    constraints: list[Constraint] = []
    for cid, entries in by_collection.items():
        for (p1, w1), (p2, w2) in combinations(entries, 2):
            if p1 == p2:
                continue
            if w1 == w2:
                constraints.append(
                    Constraint(
                        kind="same_winding",
                        points=(p1, p2),
                        collection_id=str(cid),
                        offset=0,
                    )
                )
            else:
                constraints.append(
                    Constraint(
                        kind="relative_winding",
                        points=(p1, p2),
                        collection_id=str(cid),
                        offset=w2 - w1,
                    )
                )
    return tuple(constraints)


def score_constraints(
    unroll_output: UnrollOutput, constraints: Sequence[Constraint]
) -> tuple[ConstraintVerdict, ...]:
    """Score `constraints` against `unroll_output` using half-to-even quantization."""
    _require_finite_unmasked(unroll_output.w, unroll_output.mask)
    mask = unroll_output.mask
    quantized = _quantize_masked(unroll_output.w, mask)

    verdicts: list[ConstraintVerdict] = []
    for c in constraints:
        if any(bool(mask[p]) for p in c.points):
            verdicts.append(ConstraintVerdict(c, "abstained"))
            continue
        values = [int(quantized[p]) for p in c.points]
        if c.kind == "same_winding":
            ok = values[0] == values[1]
        elif c.kind == "relative_winding":
            ok = (values[1] - values[0]) == c.offset
        else:
            ok = values[0] == c.offset
        verdicts.append(ConstraintVerdict(c, "satisfied" if ok else "violated"))
    return tuple(verdicts)


def agreement_coverage_curve(
    unroll_output: UnrollOutput,
    constraints: Sequence[Constraint],
    *,
    coverage_grid: Sequence[float],
) -> tuple[CPAPoint, ...]:
    """Sweep the agreement-coverage curve ordered by worst-point quantization ambiguity."""
    _require_finite_unmasked(unroll_output.w, unroll_output.mask)
    total = len(constraints)
    verdicts = score_constraints(unroll_output, constraints)
    quantized = _quantize_masked(unroll_output.w, unroll_output.mask)

    ambiguity = np.empty(total, dtype=np.float64)
    for i, c in enumerate(constraints):
        if any(bool(unroll_output.mask[p]) for p in c.points):
            ambiguity[i] = np.inf
        else:
            ambiguity[i] = max(
                abs(float(unroll_output.w[p]) - float(quantized[p]))
                for p in c.points
            )

    order = (
        np.lexsort((np.arange(total), ambiguity))
        if total > 0
        else np.zeros(0, dtype=np.int64)
    )
    is_satisfied = np.array(
        [v.verdict == "satisfied" for v in verdicts], dtype=bool
    )
    is_violated = np.array(
        [v.verdict == "violated" for v in verdicts], dtype=bool
    )
    cum_satisfied = np.concatenate(
        [[0], np.cumsum(is_satisfied[order], dtype=np.int64)]
    )
    cum_violated = np.concatenate(
        [[0], np.cumsum(is_violated[order], dtype=np.int64)]
    )

    points: list[CPAPoint] = []
    for g in coverage_grid:
        if not (0.0 <= g <= 1.0):
            raise ValueError(f"coverage_grid values must be in [0, 1], got {g}")
        k = max(0, min(total, int(round(g * total))))
        s = int(cum_satisfied[k])
        v = int(cum_violated[k])
        coverage = (s + v) / total if total else float("nan")
        agreement = (s / (s + v)) if (s + v) > 0 else float("nan")
        abstained = total - s - v
        points.append(
            CPAPoint(
                coverage=coverage,
                agreement=agreement,
                satisfied=s,
                violated=v,
                abstained=abstained,
                total=total,
            )
        )
    return tuple(points)


def consistency_guard(
    unroll_output: UnrollOutput,
    *,
    col_periodic: bool,
    periodic_axes: tuple[int, ...],
) -> GuardResult:
    """Compute the co-reported winding-jump internal-consistency guard on 2-D or 3-D outputs."""
    _ = periodic_axes
    _require_finite_unmasked(unroll_output.w, unroll_output.mask)
    w = unroll_output.w
    mask = unroll_output.mask
    labels = _quantize_masked(w, mask)
    labels[mask] = SENTINEL

    if w.ndim == 2:
        stats = winding_jump_pair_stats(labels, col_periodic=col_periodic)
        evaluated = int(stats["evaluated_pairs"])
        wjf = float(stats["unexpected"] / evaluated) if evaluated else 0.0
        counter_source = "unroll_skeleton.cpa.winding_jump_pair_stats (2-D, SENTINEL-masked)"
        recorded_col_periodic: bool | None = bool(col_periodic)
    elif w.ndim == 3:
        stats_3d = compute_wjf_3d(labels)
        wjf = float(stats_3d["wjf"])
        counter_source = "unroll_skeleton.cpa.compute_wjf_3d (3-D non-periodic, SENTINEL-masked)"
        recorded_col_periodic = None
    else:
        raise ValueError(
            f"consistency_guard expects a 2-D or 3-D field; got ndim={w.ndim}"
        )

    return GuardResult(
        winding_jump_fraction=wjf,
        non_crossing_violations=NON_CROSSING_UNDERIVABLE,
        counter_source=counter_source,
        col_periodic=recorded_col_periodic,
        evaluated_voxels=int((~mask).sum()),
    )
