"""Label-free consecutive-surface non-crossing QA producer.

Evaluates a `(k, n_cols)` integer surface-depth stack (`-1` for abstained/absent
columns) and emits `{0, 1}` violation indicators for every supported consecutive
surface pair `(i, i + 1)` where `surfaces[i + 1, c] - surfaces[i, c] <= tolerance`,
carrying mandatory abstention and denominator counts alongside the arrays.

Pure NumPy. Zero label, network, or accelerator dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

ABSENT = -1

__all__ = [
    "ABSENT",
    "NonCrossingError",
    "NonCrossingInputs",
    "non_crossing_inputs",
]


class NonCrossingError(ValueError):
    """Raised when non-crossing producer inputs are malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NonCrossingError(message)


@dataclass(frozen=True)
class NonCrossingInputs:
    """Non-crossing `{0, 1}` violation indicators paired with support & abstention counts."""

    residual: np.ndarray
    surface_units: np.ndarray
    abstentions: int
    n_possible: int

    @property
    def absent(self) -> bool:
        return int(self.surface_units.shape[0]) == 0

    @property
    def n_supported(self) -> int:
        return int(self.surface_units.shape[0])

    @property
    def coverage(self) -> Optional[float]:
        if self.n_possible <= 0:
            return None
        return self.n_supported / self.n_possible

    def endpoint_args(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return `(residual, surface_units)` or `(None, None)` when no pair is supported."""
        if self.absent:
            return None, None
        return self.residual, self.surface_units


def non_crossing_inputs(
    surfaces: np.ndarray, *, tolerance: float = 0.0
) -> NonCrossingInputs:
    """Build label-free non-crossing QA indicators from a `(k, n_cols)` integer depth stack."""
    surfaces = np.asarray(surfaces)
    _require(
        surfaces.ndim == 2,
        f"surfaces must be 2-D (k, n_cols), got shape {surfaces.shape}",
    )
    _require(
        np.issubdtype(surfaces.dtype, np.integer) and surfaces.dtype != np.bool_,
        f"surfaces must be an integer array (depth indices), got dtype {surfaces.dtype}",
    )
    tol = float(tolerance)
    _require(
        np.isfinite(tol) and tol >= 0.0,
        f"tolerance must be finite and >= 0, got {tolerance!r}",
    )
    s = surfaces.astype(np.int64)
    _require(
        bool(np.all(s >= ABSENT)),
        "every surfaces entry must be -1 (absent) or a non-negative depth index",
    )

    k, n_cols = s.shape
    n_possible = max(k - 1, 0) * n_cols
    if k < 2:
        return NonCrossingInputs(
            residual=np.zeros(0, dtype=np.int8),
            surface_units=np.zeros((0, 2), dtype=np.int64),
            abstentions=n_possible,
            n_possible=n_possible,
        )

    lo = s[:-1]
    hi = s[1:]
    present = (lo >= 0) & (hi >= 0)
    violation = present & ((hi - lo) <= tol)

    surface_units = np.argwhere(present).astype(np.int64).reshape(-1, 2)
    residual = violation[present].astype(np.int8)
    return NonCrossingInputs(
        residual=residual,
        surface_units=surface_units,
        abstentions=n_possible - int(surface_units.shape[0]),
        n_possible=n_possible,
    )
