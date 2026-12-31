"""Label-free skipped-wrap winding-integrality QA producer.

Detects skipped wraps between consecutively indexed surfaces `(i, i + 1)` in a
`(k, n_cols)` integer depth stack (`-1` for abstained/absent columns) by testing
whether the interior depth window `[lo + delta_min, hi - delta_min]` contains a
location whose solver cost (`cost = -sheetness`, lower is stronger) is at least
as sheet-like as the weaker of the two chosen surfaces. Emits `{0, 1}`
violation indicators paired with mandatory abstention and denominator counts.

Pure NumPy. Zero label, network, or accelerator dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

DELTA_MIN = 11
ABSENT = -1

__all__ = [
    "ABSENT",
    "DELTA_MIN",
    "WindingIntegralityError",
    "WindingIntegralityInputs",
    "winding_integrality_inputs",
]


class WindingIntegralityError(ValueError):
    """Raised when winding-integrality inputs are malformed or non-finite."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WindingIntegralityError(message)


@dataclass(frozen=True)
class WindingIntegralityInputs:
    """Winding-integrality `{0, 1}` skipped-wrap indicators paired with support & abstention counts."""

    residual: np.ndarray
    jump_support: np.ndarray
    abstentions: int
    n_possible: int

    @property
    def absent(self) -> bool:
        return int(self.jump_support.shape[0]) == 0

    @property
    def n_supported(self) -> int:
        return int(self.jump_support.shape[0])

    @property
    def coverage(self) -> Optional[float]:
        if self.n_possible <= 0:
            return None
        return self.n_supported / self.n_possible

    def endpoint_args(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return `(residual, jump_support)` or `(None, None)` when no pair is supported."""
        if self.absent:
            return None, None
        return self.residual, self.jump_support


def winding_integrality_inputs(
    surfaces: np.ndarray,
    cost: np.ndarray,
    *,
    delta_min: int = DELTA_MIN,
) -> WindingIntegralityInputs:
    """Build label-free skipped-wrap indicators from `(surfaces, cost)`."""
    surfaces = np.asarray(surfaces)
    cost = np.asarray(cost)

    _require(
        surfaces.ndim == 2,
        f"surfaces must be 2-D (k, n_cols), got shape {surfaces.shape}",
    )
    _require(
        np.issubdtype(surfaces.dtype, np.integer) and surfaces.dtype != np.bool_,
        f"surfaces must be an integer array (depth indices), got dtype {surfaces.dtype}",
    )
    _require(
        cost.ndim == 3,
        f"cost must be 3-D (k, n_cols, length), got shape {cost.shape}",
    )
    _require(
        np.issubdtype(cost.dtype, np.floating),
        f"cost must be a floating array, got dtype {cost.dtype}",
    )
    _require(
        cost.shape[:2] == surfaces.shape,
        f"cost.shape[:2] {cost.shape[:2]} must equal surfaces.shape {surfaces.shape}",
    )
    _require(int(delta_min) >= 0, f"delta_min must be >= 0, got {delta_min}")
    _require(
        bool(np.isfinite(cost).all()),
        "cost must be finite everywhere (no NaN or +/-inf)",
    )

    k, n_cols = surfaces.shape
    length = cost.shape[2]
    _require(length > 0, "cost length axis must be non-empty")
    in_range = (surfaces == ABSENT) | ((surfaces >= 0) & (surfaces < length))
    _require(
        bool(np.all(in_range)),
        "every surfaces entry must be -1 or a valid depth index into cost's length axis",
    )

    n_possible = max(k - 1, 0) * n_cols
    residual_rows: list[int] = []
    support_rows: list[Tuple[int, int]] = []

    for i in range(k - 1):
        for c in range(n_cols):
            lo = int(surfaces[i, c])
            hi = int(surfaces[i + 1, c])
            if lo < 0 or hi < 0:
                continue
            if hi <= lo:
                support_rows.append((i, c))
                residual_rows.append(0)
                continue
            support_rows.append((i, c))
            a = lo + int(delta_min)
            b = hi - int(delta_min)
            if a > b:
                residual_rows.append(0)
                continue
            reference = max(float(cost[i, c, lo]), float(cost[i + 1, c, hi]))
            window = np.minimum(
                cost[i, c, a : b + 1], cost[i + 1, c, a : b + 1]
            )
            interior = float(window.min())
            residual_rows.append(1 if interior <= reference else 0)

    residual = np.asarray(residual_rows, dtype=np.int8)
    jump_support = np.asarray(support_rows, dtype=np.int64).reshape(-1, 2)
    abstentions = n_possible - int(jump_support.shape[0])

    return WindingIntegralityInputs(
        residual=residual,
        jump_support=jump_support,
        abstentions=abstentions,
        n_possible=n_possible,
    )
