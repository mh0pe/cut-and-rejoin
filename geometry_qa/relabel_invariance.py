"""Instance-ID relabel-invariance audit instrument (`field`, `label`, `constraints` modes).

Verifies that a callable `f(labels, *args, **kwargs)` produces outputs invariant
to arbitrary numbering of non-background component/instance IDs in `labels`
under `"sampled"` permutations, `"all_transpositions"`, or order-preserving
`"remap"` onto a distinct `target_ids` set. Snapshots inputs and outputs,
detects in-place or out-of-band mutations, and reports exact elementwise or
constraint-multiset differences.

Pure stdlib + NumPy.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import types
from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from geometry_qa.constraints import CubeConstraints

MODE_FIELD = "field"
MODE_LABEL = "label"
MODE_CONSTRAINTS = "constraints"
MODES = (MODE_FIELD, MODE_LABEL, MODE_CONSTRAINTS)

STRATEGY_SAMPLED = "sampled"
STRATEGY_ALL_TRANSPOSITIONS = "all_transpositions"
STRATEGY_REMAP = "remap"
STRATEGIES = (STRATEGY_SAMPLED, STRATEGY_ALL_TRANSPOSITIONS, STRATEGY_REMAP)

OUTCOME_COMPARED = "compared"
OUTCOME_FAILED = "failed"

_DIGEST_PREFIX = b"relabel-invariance-v1\0"
_METADATA_FIELDS = (
    "admitted",
    "exclusion_reason",
    "counts",
    "shape",
    "cube_id",
    "group_id",
)

__all__ = [
    "Comparison",
    "MODES",
    "MODE_CONSTRAINTS",
    "MODE_FIELD",
    "MODE_LABEL",
    "OUTCOME_COMPARED",
    "OUTCOME_FAILED",
    "PermutationRow",
    "RelabelInvarianceResult",
    "STRATEGIES",
    "STRATEGY_ALL_TRANSPOSITIONS",
    "STRATEGY_REMAP",
    "STRATEGY_SAMPLED",
    "all_transpositions",
    "apply_mapping",
    "apply_permutation",
    "compare_outputs",
    "draw_permutations",
    "mapping_digest",
    "measure_relabel_invariance",
    "permutation_digest",
]


@dataclass(frozen=True)
class Comparison:
    """Comparison of one relabeled run's output against the identity run."""

    n_differing: int
    n_compared: int
    fraction_differing: Optional[float]
    metadata_differences: Tuple[str, ...]
    reason: Optional[str]
    order_changed: Optional[bool] = None

    @property
    def identical(self) -> bool:
        return (
            self.reason is None
            and self.n_differing == 0
            and not self.metadata_differences
        )


@dataclass(frozen=True)
class PermutationRow:
    index: int
    permutation_digest: str
    outcome: str
    n_differing: Optional[int]
    n_compared: Optional[int]
    fraction_differing: Optional[float]
    metadata_differences: Tuple[str, ...]
    reason: Optional[str]
    invariant: bool
    order_changed: Optional[bool]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "permutation_digest": self.permutation_digest,
            "outcome": self.outcome,
            "n_differing": self.n_differing,
            "n_compared": self.n_compared,
            "fraction_differing": self.fraction_differing,
            "metadata_differences": list(self.metadata_differences),
            "reason": self.reason,
            "invariant": self.invariant,
            "order_changed": self.order_changed,
        }


@dataclass(frozen=True)
class RelabelInvarianceResult:
    available: bool
    mode: str
    strategy: str
    background: int
    seed: Optional[int]
    target_ids: Optional[Tuple[int, ...]]
    n_permutations_requested: Optional[int]
    n_permutations_run: Optional[int]
    n_ids: int
    rows: Tuple[PermutationRow, ...]
    max_fraction_differing: Optional[float]
    invariant: Optional[bool]
    reasons: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "mode": self.mode,
            "strategy": self.strategy,
            "background": self.background,
            "seed": self.seed,
            "target_ids": (
                None if self.target_ids is None else list(self.target_ids)
            ),
            "n_permutations_requested": self.n_permutations_requested,
            "n_permutations_run": self.n_permutations_run,
            "n_ids": self.n_ids,
            "rows": [r.as_dict() for r in self.rows],
            "max_fraction_differing": self.max_fraction_differing,
            "invariant": self.invariant,
            "reasons": list(self.reasons),
        }


def _is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(
        value, (bool, np.bool_)
    )


def _validate_labels(labels) -> np.ndarray:
    if not isinstance(labels, np.ndarray):
        raise ValueError(
            f"labels must be a numpy array, got {type(labels).__name__}"
        )
    if labels.ndim < 1:
        raise ValueError("labels must have ndim >= 1")
    if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels must have a non-boolean integer dtype, got {labels.dtype}"
        )
    if (
        labels.size
        and np.issubdtype(labels.dtype, np.unsignedinteger)
        and int(labels.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError("labels must hold no id above the int64 maximum")
    return labels


def _validate_map(
    ids, mapped, *, permutation: bool
) -> Tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids)
    mapped = np.asarray(mapped)
    if (
        ids.ndim != 1
        or mapped.shape != ids.shape
        or not np.issubdtype(ids.dtype, np.integer)
        or not np.issubdtype(mapped.dtype, np.integer)
        or ids.dtype == np.bool_
        or mapped.dtype == np.bool_
    ):
        raise ValueError(
            "ids and the mapped ids must be 1-D integer arrays of one length"
        )
    for name, values in (("ids", ids), ("mapped ids", mapped)):
        if (
            values.size
            and np.issubdtype(values.dtype, np.unsignedinteger)
            and int(values.max()) > int(np.iinfo(np.int64).max)
        ):
            raise ValueError(
                f"{name} must hold no id above the int64 maximum"
            )
    ids = ids.astype(np.int64)
    mapped = mapped.astype(np.int64)
    if ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        raise ValueError("ids must be strictly ascending")
    if permutation:
        if not np.array_equal(np.sort(mapped), ids):
            raise ValueError("permuted must be a permutation of ids")
    elif np.unique(mapped).size != mapped.size:
        raise ValueError("the mapped ids must be distinct")
    return ids, mapped


def draw_permutations(
    ids, *, seed: int, n_permutations: int
) -> Tuple[np.ndarray, ...]:
    """Draw `n_permutations` seeded non-identity permutations of strictly ascending `ids`."""
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    if not _is_int(n_permutations) or int(n_permutations) < 1:
        raise ValueError(
            f"n_permutations must be an int >= 1, got {n_permutations!r}"
        )
    ids_arr, _ = _validate_map(ids, ids, permutation=True)
    if ids_arr.size < 2:
        raise ValueError(
            "ids must hold at least 2 values to have a non-identity permutation"
        )
    rng = np.random.default_rng(int(seed))
    identity = np.arange(ids_arr.size)
    out = []
    for _ in range(int(n_permutations)):
        draw = rng.permutation(ids_arr.size)
        while np.array_equal(draw, identity):
            draw = rng.permutation(ids_arr.size)
        out.append(ids_arr[draw])
    return tuple(out)


def all_transpositions(ids) -> Tuple[np.ndarray, ...]:
    """Return every 2-element transposition of strictly ascending `ids` in `(i, j)` order."""
    ids_arr, _ = _validate_map(ids, ids, permutation=True)
    out = []
    for i in range(ids_arr.size):
        for j in range(i + 1, ids_arr.size):
            p = ids_arr.copy()
            p[i], p[j] = ids_arr[j], ids_arr[i]
            out.append(p)
    return tuple(out)


def mapping_digest(ids, mapped) -> str:
    """Compute SHA-256 hex digest of `relabel-invariance-v1` over `(ids, mapped)`."""
    ids_arr, mapped_arr = _validate_map(ids, mapped, permutation=False)
    h = hashlib.sha256()
    h.update(_DIGEST_PREFIX)
    h.update(ids_arr.astype("<i8").tobytes())
    h.update(mapped_arr.astype("<i8").tobytes())
    return h.hexdigest()


def permutation_digest(ids, permuted) -> str:
    """Compute `mapping_digest` after verifying `permuted` is a permutation of `ids`."""
    _validate_map(ids, permuted, permutation=True)
    return mapping_digest(ids, permuted)


def apply_mapping(labels, ids, mapped, *, background: int) -> np.ndarray:
    """Return a copy of `labels` mapping `ids[i] -> mapped[i]` while preserving `background`."""
    labels_arr = _validate_labels(labels)
    ids_arr, mapped_arr = _validate_map(ids, mapped, permutation=False)
    if not _is_int(background):
        raise ValueError(f"background must be an int, got {background!r}")
    if np.any(ids_arr == int(background)) or np.any(
        mapped_arr == int(background)
    ):
        raise ValueError(
            f"background id {background} must not be one of the ids or the mapped ids"
        )
    info = np.iinfo(labels_arr.dtype)
    if mapped_arr.size and (
        int(mapped_arr.min()) < int(info.min)
        or int(mapped_arr.max()) > int(info.max)
    ):
        raise ValueError(
            f"the mapped ids must be representable in the labels dtype {labels_arr.dtype}"
        )
    out = np.array(labels_arr, copy=True)
    if ids_arr.size == 0:
        return out
    flat = labels_arr.reshape(-1).astype(np.int64)
    pos = np.minimum(np.searchsorted(ids_arr, flat), ids_arr.size - 1)
    hit = (ids_arr[pos] == flat) & (flat != int(background))
    out.flat[hit] = mapped_arr[pos[hit]].astype(labels_arr.dtype)
    return out


def apply_permutation(labels, ids, permuted, *, background: int) -> np.ndarray:
    """Apply `apply_mapping` after verifying `permuted` is a permutation of `ids`."""
    _validate_map(ids, permuted, permutation=True)
    return apply_mapping(labels, ids, permuted, background=background)


def _map_back(
    values: np.ndarray, ids: np.ndarray, mapped: np.ndarray
) -> np.ndarray:
    flat = values.reshape(-1).astype(np.int64)
    order = np.argsort(mapped)
    sorted_mapped = mapped[order]
    pos = np.minimum(
        np.searchsorted(sorted_mapped, flat), sorted_mapped.size - 1
    )
    hit = sorted_mapped[pos] == flat
    back = flat.copy()
    back[hit] = ids[order[pos[hit]]]
    return back.reshape(values.shape)


def _plain_array(x) -> bool:
    return isinstance(x, np.ndarray) and not isinstance(x, np.ma.MaskedArray)


def _field_ok(x) -> bool:
    return _plain_array(x) and (
        x.dtype == np.bool_
        or np.issubdtype(x.dtype, np.integer)
        or np.issubdtype(x.dtype, np.floating)
    )


def _label_ok(x) -> bool:
    if not (
        _plain_array(x)
        and x.dtype != np.bool_
        and np.issubdtype(x.dtype, np.integer)
    ):
        return False
    return not (
        x.size
        and np.issubdtype(x.dtype, np.unsignedinteger)
        and int(x.max()) > int(np.iinfo(np.int64).max)
    )


def _reference_problem(reference, mode: str) -> Optional[str]:
    if mode == MODE_FIELD and not _field_ok(reference):
        return (
            "identity output is not a plain numpy array of bool, integer or floating dtype "
            "(a MaskedArray is refused)"
        )
    if mode == MODE_LABEL and not _label_ok(reference):
        return (
            "identity output is not a plain numpy array of integer dtype holding "
            "int64-representable ids (a MaskedArray is refused)"
        )
    if mode == MODE_CONSTRAINTS and not isinstance(reference, CubeConstraints):
        return "identity output is not a CubeConstraints"
    return None


def _everything(n: int, reason: str) -> Comparison:
    return Comparison(
        n_differing=n,
        n_compared=n,
        fraction_differing=1.0,
        metadata_differences=(),
        reason=reason,
    )


def _fraction(n_diff: int, n_total: int) -> Optional[float]:
    return None if n_total == 0 else n_diff / n_total


def _compare_arrays(
    ref: np.ndarray, cand, back_map, mode: str
) -> Comparison:
    ok = _field_ok(cand) if mode == MODE_FIELD else _label_ok(cand)
    if not ok:
        n = max(
            int(ref.size),
            int(cand.size) if isinstance(cand, np.ndarray) else 0,
        )
        return _everything(
            n,
            f"candidate output type disagrees with the identity run's ({type(cand).__name__})",
        )
    if cand.shape != ref.shape or cand.dtype != ref.dtype:
        n = max(int(ref.size), int(cand.size))
        return _everything(
            n,
            f"candidate shape/dtype {cand.shape}/{cand.dtype} disagrees with the identity "
            f"run's {ref.shape}/{ref.dtype}",
        )
    if mode == MODE_LABEL:
        ids, mapped = back_map
        equal = _map_back(cand, ids, mapped) == ref.astype(np.int64)
    else:
        equal = ref == cand
        if np.issubdtype(ref.dtype, np.floating):
            equal = equal | (np.isnan(ref) & np.isnan(cand))
    n_total = int(ref.size)
    n_diff = n_total - int(np.count_nonzero(equal))
    return Comparison(
        n_differing=n_diff,
        n_compared=n_total,
        fraction_differing=_fraction(n_diff, n_total),
        metadata_differences=(),
        reason=None,
    )


def _multiset(cc: CubeConstraints) -> Counter:
    return Counter((c.kind, c.p, c.q) for c in cc.constraints)


def _compare_constraints(ref: CubeConstraints, cand) -> Comparison:
    a = _multiset(ref)
    if not isinstance(cand, CubeConstraints):
        return _everything(
            sum(a.values()),
            f"candidate output is not a CubeConstraints ({type(cand).__name__})",
        )
    b = _multiset(cand)
    n_diff = sum(((a - b) + (b - a)).values())
    n_union = sum((a | b).values())
    meta = []
    for name in _METADATA_FIELDS:
        x, y = getattr(ref, name), getattr(cand, name)
        if name == "counts":
            x, y = dict(x), dict(y)
        if x != y:
            meta.append(name)
    order_changed = (
        (tuple(ref.constraints) != tuple(cand.constraints))
        if n_diff == 0
        else None
    )
    return Comparison(
        n_differing=n_diff,
        n_compared=n_union,
        fraction_differing=_fraction(n_diff, n_union),
        metadata_differences=tuple(meta),
        reason=None,
        order_changed=order_changed,
    )


def compare_outputs(
    reference, candidate, *, mode: str, back_map=None
) -> Comparison:
    """Compare `candidate` output with `reference` output under `mode`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == MODE_LABEL:
        if back_map is None:
            raise ValueError("back_map (ids, mapped) is required in label mode")
        back_map = _validate_map(*back_map, permutation=False)
    elif back_map is not None:
        raise ValueError(f"back_map must be None in {mode} mode")
    problem = _reference_problem(reference, mode)
    if problem is not None:
        raise ValueError(problem)
    if mode == MODE_CONSTRAINTS:
        return _compare_constraints(reference, candidate)
    return _compare_arrays(reference, candidate, back_map, mode)


def _snapshot_output(out):
    if isinstance(out, np.ma.MaskedArray):
        return out.copy()
    if isinstance(out, np.ndarray):
        return np.array(out, copy=True)
    if isinstance(out, CubeConstraints):
        return dataclasses.replace(
            out,
            constraints=tuple(out.constraints),
            counts=types.MappingProxyType(dict(out.counts)),
        )
    return out


def _call(f: Callable, x: np.ndarray, args: tuple, kwargs: dict):
    handed = np.array(x, copy=True)
    before = handed.copy()
    try:
        out = f(handed, *copy.deepcopy(args), **copy.deepcopy(kwargs))
    except Exception as exc:
        return None, f"f raised {type(exc).__name__}: {exc}"
    if (
        handed.shape != before.shape
        or handed.dtype != before.dtype
        or not np.array_equal(handed, before)
    ):
        return None, "f mutated its labels input in place"
    try:
        return _snapshot_output(out), None
    except Exception as exc:
        return (
            None,
            f"the output could not be snapshotted ({type(exc).__name__}: {exc})",
        )


def _validate_strategy(strategy, seed, n_permutations, target_ids):
    if strategy not in STRATEGIES:
        raise ValueError(
            f"strategy must be one of {STRATEGIES}, got {strategy!r}"
        )
    if strategy == STRATEGY_SAMPLED:
        if not _is_int(seed) or int(seed) < 0:
            raise ValueError(
                f"seed must be an int >= 0 for the sampled strategy, got {seed!r}"
            )
        if not _is_int(n_permutations) or int(n_permutations) < 1:
            raise ValueError(
                f"n_permutations must be an int >= 1 for the sampled strategy, got {n_permutations!r}"
            )
    else:
        if seed is not None:
            raise ValueError(
                f"seed must be None for the {strategy} strategy, got {seed!r}"
            )
        if n_permutations is not None:
            raise ValueError(
                f"n_permutations must be None for the {strategy} strategy, got {n_permutations!r}"
            )
    if strategy == STRATEGY_REMAP:
        if target_ids is None:
            raise ValueError("target_ids is required for the remap strategy")
    elif target_ids is not None:
        raise ValueError(
            f"target_ids must be None for the {strategy} strategy"
        )


def _validate_target(
    target_ids, ids: np.ndarray, background: int, dtype
) -> np.ndarray:
    try:
        t = np.asarray(target_ids)
    except Exception:
        raise ValueError(
            f"target_ids must be a sequence of ints, got {target_ids!r}"
        ) from None
    if t.ndim != 1 or not (
        np.issubdtype(t.dtype, np.integer) and t.dtype != np.bool_
    ):
        raise ValueError(
            f"target_ids must be a 1-D sequence of ints, got {target_ids!r}"
        )
    if (
        t.size
        and np.issubdtype(t.dtype, np.unsignedinteger)
        and int(t.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError("target_ids must hold no id above the int64 maximum")
    t = t.astype(np.int64)
    if t.size != ids.size:
        raise ValueError(
            f"target_ids must hold {ids.size} values (one per present id), got {t.size}"
        )
    if t.size > 1 and not np.all(t[1:] > t[:-1]):
        raise ValueError("target_ids must be strictly ascending")
    if np.array_equal(t, ids):
        raise ValueError("target_ids must differ from the present id set")
    if np.any(t == background):
        raise ValueError(
            f"target_ids must not contain the background id {background}"
        )
    info = np.iinfo(dtype)
    if t.size and (
        int(t.min()) < int(info.min) or int(t.max()) > int(info.max)
    ):
        raise ValueError(
            f"target_ids must be representable in the labels dtype {dtype}"
        )
    return t


def measure_relabel_invariance(
    f: Callable,
    labels: np.ndarray,
    *,
    args: tuple = (),
    kwargs: Optional[Mapping[str, Any]] = None,
    background: int = 0,
    seed: Optional[int] = None,
    n_permutations: Optional[int] = None,
    mode: str = MODE_FIELD,
    strategy: str = STRATEGY_ALL_TRANSPOSITIONS,
    target_ids=None,
) -> RelabelInvarianceResult:
    """Measure invariance of `f(labels, *args, **kwargs)` across relabelings under `strategy`."""
    if not callable(f):
        raise ValueError("f must be callable")
    labels_arr = _validate_labels(labels)
    if not _is_int(background):
        raise ValueError(f"background must be an int, got {background!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    _validate_strategy(strategy, seed, n_permutations, target_ids)
    if not isinstance(args, tuple):
        raise ValueError("args must be a tuple")
    if kwargs is None:
        kwargs_dict: Dict[str, Any] = {}
    elif not isinstance(kwargs, Mapping):
        raise ValueError("kwargs must be a mapping or None")
    else:
        kwargs_dict = dict(kwargs)

    bg_int = int(background)
    seed_int = None if seed is None else int(seed)
    n_perm_int = None if n_permutations is None else int(n_permutations)

    snapshot = np.array(labels_arr, copy=True)
    flat = snapshot.reshape(-1).astype(np.int64)
    if not np.any(flat == bg_int):
        raise ValueError(f"background id {bg_int} is absent from labels")
    ids = np.unique(flat[flat != bg_int])
    target = None
    if strategy == STRATEGY_REMAP:
        target = _validate_target(target_ids, ids, bg_int, labels_arr.dtype)

    def make_result(**kw) -> RelabelInvarianceResult:
        return RelabelInvarianceResult(
            mode=mode,
            strategy=strategy,
            background=bg_int,
            seed=seed_int,
            target_ids=(
                None if target is None else tuple(int(v) for v in target)
            ),
            n_permutations_requested=n_perm_int,
            n_ids=int(ids.size),
            **kw,
        )

    if ids.size < 2:
        return make_result(
            available=False,
            n_permutations_run=None,
            rows=(),
            max_fraction_differing=None,
            invariant=None,
            reasons=(
                f"fewer than 2 non-background ids (n={ids.size}): no non-identity relabelling",
            ),
        )

    if strategy == STRATEGY_SAMPLED:
        assert seed_int is not None and n_perm_int is not None
        maps = list(
            draw_permutations(ids, seed=seed_int, n_permutations=n_perm_int)
        )
    elif strategy == STRATEGY_ALL_TRANSPOSITIONS:
        maps = list(all_transpositions(ids))
    else:
        assert target is not None
        maps = [target]

    digests = [mapping_digest(ids, m) for m in maps]
    reasons: List[str] = []

    def check_caller() -> None:
        if not (
            labels_arr.shape == snapshot.shape
            and np.array_equal(labels_arr, snapshot)
        ):
            msg = "the caller's labels array changed during the measurement (f reached it by another reference)"
            if msg not in reasons:
                reasons.append(msg)

    def failed(i: int, why: str) -> PermutationRow:
        return PermutationRow(
            index=i,
            permutation_digest=digests[i],
            outcome=OUTCOME_FAILED,
            n_differing=None,
            n_compared=None,
            fraction_differing=None,
            metadata_differences=(),
            reason=f"relabelling {i} ({digests[i]}): {why}",
            invariant=False,
            order_changed=None,
        )

    reference, why = _call(f, snapshot, args, kwargs_dict)
    check_caller()
    if why is None:
        why = _reference_problem(reference, mode)
    if why is not None:
        rows = tuple(
            failed(i, f"no reference, identity run failed: {why}")
            for i in range(len(maps))
        )
        return make_result(
            available=True,
            n_permutations_run=0,
            rows=rows,
            max_fraction_differing=None,
            invariant=False,
            reasons=tuple(reasons) + (f"identity run failed: {why}",),
        )

    rows_list = []
    for i, mapped in enumerate(maps):
        relabelled = apply_mapping(snapshot, ids, mapped, background=bg_int)
        out, why = _call(f, relabelled, args, kwargs_dict)
        check_caller()
        if why is not None:
            rows_list.append(failed(i, why))
            continue
        cmp = compare_outputs(
            reference,
            out,
            mode=mode,
            back_map=(ids, mapped) if mode == MODE_LABEL else None,
        )
        rows_list.append(
            PermutationRow(
                index=i,
                permutation_digest=digests[i],
                outcome=OUTCOME_COMPARED,
                n_differing=cmp.n_differing,
                n_compared=cmp.n_compared,
                fraction_differing=cmp.fraction_differing,
                metadata_differences=cmp.metadata_differences,
                reason=cmp.reason,
                invariant=cmp.identical,
                order_changed=cmp.order_changed,
            )
        )
    fractions = [
        r.fraction_differing
        for r in rows_list
        if r.fraction_differing is not None
    ]
    invariant = all(r.invariant for r in rows_list) and not reasons
    return make_result(
        available=True,
        n_permutations_run=len(maps),
        rows=tuple(rows_list),
        max_fraction_differing=max(fractions) if fractions else None,
        invariant=invariant,
        reasons=tuple(reasons),
    )
