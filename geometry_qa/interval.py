"""Paired group-bootstrap confidence intervals for BCPA per-group differences.

Computes two-sided percentile bootstrap intervals (`resamples >= 10000`) over
sorted per-group BCPA differences `BCPA_G^X - BCPA_G^Y` produced by
`bcpa.score_pair`, supporting both standalone `"synthetic_control"` runs and
registry-gated `"successor_trial"` checks.

Pure stdlib + NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Sequence

import numpy as np

from geometry_qa.bcpa import BcpaPairResult

PURPOSE_SYNTHETIC_CONTROL = "synthetic_control"
PURPOSE_SUCCESSOR_TRIAL = "successor_trial"
_PURPOSES = (PURPOSE_SYNTHETIC_CONTROL, PURPOSE_SUCCESSOR_TRIAL)
_MIN_RESAMPLES = 10000
_UNROLLING_ROW = "unrolling_endpoint"
_UNSET_TOKENS = {"", "unset", "tbd", "none", "-", "n/a"}

__all__ = [
    "LegInterval",
    "LegIntervalRefused",
    "PURPOSE_SUCCESSOR_TRIAL",
    "PURPOSE_SYNTHETIC_CONTROL",
    "leg_difference_interval",
    "paired_group_bootstrap_interval",
]


class LegIntervalRefused(ValueError):
    """Raised when `"successor_trial"` doctrine text does not define `unrolling_endpoint`."""


@dataclass(frozen=True)
class LegInterval:
    """Paired group-bootstrap confidence interval on a `BcpaPairResult` difference."""

    available: bool
    lower: Optional[float]
    upper: Optional[float]
    n_groups: int
    member_alpha: float
    resamples: int
    seed: int
    purpose: str

    def as_dict(self) -> Dict[str, Any]:
        """Serialize every field to plain Python builtins."""
        out: Dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or v is None or isinstance(v, str):
                out[f.name] = v
            elif isinstance(v, int):
                out[f.name] = int(v)
            else:
                out[f.name] = float(v)
        return out


def _strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def paired_group_bootstrap_interval(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
    resamples: int = _MIN_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute percentile bootstrap bounds over group-level paired differences `values`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
        raise ValueError(
            "values must be a non-empty 1-D sequence of finite floats"
        )
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not (0.0 < float(alpha) < 1.0)
        or not math.isfinite(float(alpha))
    ):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not _strict_int(resamples) or resamples < 1:
        raise ValueError(f"resamples must be an int >= 1, got {resamples!r}")
    if not _strict_int(seed) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    means = arr[idx].mean(axis=1)
    q_lo = float(alpha) / 2.0 if two_sided else float(alpha)
    q_hi = 1.0 - q_lo
    lo, hi = np.quantile(means, [q_lo, q_hi])
    return float(lo), float(hi)


def _check_unrolling_doctrine(doctrine_text: str) -> bool:
    """Parse Markdown pipe-table rows for a defined `unrolling_endpoint` entry."""
    rows = []
    for line in doctrine_text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [
            c.strip().strip("`").strip()
            for c in stripped.strip("|").split("|")
        ]
        if len(cells) < 2:
            continue
        if all(set(c) <= {"-", ":"} and len(c) > 0 for c in cells):
            continue
        rows.append(cells)

    if not rows:
        raise LegIntervalRefused(
            f"registry row {_UNROLLING_ROW!r} could not be observed: no Markdown table found"
        )

    for cells in rows:
        if cells[0] == _UNROLLING_ROW:
            definition = cells[1].strip()
            return definition.lower() not in _UNSET_TOKENS

    raise LegIntervalRefused(
        f"registry row {_UNROLLING_ROW!r} is absent from supplied doctrine table"
    )


def leg_difference_interval(
    result: BcpaPairResult,
    *,
    member_alpha: float = 0.05,
    resamples: int = _MIN_RESAMPLES,
    seed: int = 0,
    purpose: str = PURPOSE_SYNTHETIC_CONTROL,
    doctrine_text: Optional[str] = None,
) -> LegInterval:
    """Compute a two-sided paired group-bootstrap interval on `result`'s BCPA difference."""
    if not isinstance(result, BcpaPairResult):
        raise TypeError(
            f"result must be a BcpaPairResult, got {type(result).__name__}"
        )
    if not (
        isinstance(member_alpha, (int, float))
        and not isinstance(member_alpha, bool)
        and 0.0 < member_alpha < 1.0
        and math.isfinite(member_alpha)
    ):
        raise ValueError(
            f"member_alpha must be a finite number in (0, 1), got {member_alpha!r}"
        )
    if not _strict_int(resamples) or resamples < _MIN_RESAMPLES:
        raise ValueError(
            f"resamples must be an int >= {_MIN_RESAMPLES}, got {resamples!r}"
        )
    if not _strict_int(seed) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if type(purpose) is not str or purpose not in _PURPOSES:
        raise ValueError(
            f"purpose must be one of {_PURPOSES} as a plain str, got {purpose!r}"
        )

    if purpose == PURPOSE_SYNTHETIC_CONTROL:
        if doctrine_text is not None:
            raise ValueError(
                "doctrine_text must be None for purpose 'synthetic_control'"
            )
    else:
        if not isinstance(doctrine_text, str):
            raise ValueError(
                "doctrine_text must be a str for purpose 'successor_trial'"
            )
        if not _check_unrolling_doctrine(doctrine_text):
            raise LegIntervalRefused(
                f"registry row {_UNROLLING_ROW!r} in supplied doctrine text is not defined"
            )

    common = dict(
        n_groups=result.n_groups_defined,
        member_alpha=float(member_alpha),
        resamples=resamples,
        seed=seed,
        purpose=purpose,
    )
    if not result.available:
        return LegInterval(available=False, lower=None, upper=None, **common)

    values = [result.delta_by_group[k] for k in sorted(result.delta_by_group)]
    lower, upper = paired_group_bootstrap_interval(
        values,
        alpha=float(member_alpha),
        two_sided=True,
        resamples=resamples,
        seed=seed,
    )
    return LegInterval(available=True, lower=lower, upper=upper, **common)
