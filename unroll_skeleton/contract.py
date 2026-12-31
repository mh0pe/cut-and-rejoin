"""Shared types across the unroll skeleton pipeline lanes.

Defines the portable `(W, M)` unroll output contract (raw float winding scalar
field `w` paired with boolean abstention mask `mask`), point/pair winding
constraints, agreement-coverage curve points, internal-consistency guard
results, content-addressed solver identity, and the structural `ChunkCache`
protocol consumed by multi-pass chunk traversal.

Pure stdlib + NumPy. Zero GPU, accelerator, or network dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np


@dataclass(frozen=True)
class UnrollOutput:
    """A winding solver's output over one evaluated region.

    `w` is the raw floating-point winding field; `mask` is the boolean
    abstention mask `M` (`True` where the solver declines to emit an answer).
    The integer-quantized winding field is derived on demand via half-to-even
    rounding rather than stored separately alongside `w`.
    """

    w: np.ndarray
    mask: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.w.shape != self.mask.shape:
            raise ValueError(
                f"w shape {self.w.shape} != mask shape {self.mask.shape}"
            )
        if self.mask.dtype != np.bool_:
            raise ValueError(f"mask must be boolean, got {self.mask.dtype}")

    @property
    def abstention_rate(self) -> float:
        """Fraction of evaluated voxels marked abstained under `mask`."""
        if self.mask.size == 0:
            return 0.0
        return float(np.sum(self.mask, dtype=np.int64)) / float(self.mask.size)


ConstraintKind = Literal["same_winding", "relative_winding", "absolute_winding"]


@dataclass(frozen=True)
class Constraint:
    """One winding constraint over voxel coordinates in an evaluated region.

    `points` holds integer voxel indices: one coordinate tuple for
    `absolute_winding`, or two coordinate tuples for `same_winding` and
    `relative_winding`. `offset` is the integer winding step `k` for
    `relative_winding` (`W(p2) - W(p1) == k`), the target value for
    `absolute_winding`, and `0` for `same_winding`. `collection_id` groups
    related constraints into resampling units.
    """

    kind: ConstraintKind
    points: tuple[tuple[int, ...], ...]
    collection_id: str
    offset: int = 0

    def __post_init__(self) -> None:
        expected = 1 if self.kind == "absolute_winding" else 2
        if len(self.points) != expected:
            raise ValueError(
                f"{self.kind} needs {expected} point(s), got {len(self.points)}"
            )
        if self.kind == "same_winding" and self.offset != 0:
            raise ValueError("same_winding constraints carry no offset")


Verdict = Literal["satisfied", "violated", "abstained"]


@dataclass(frozen=True)
class CPAPoint:
    """One `(coverage, agreement)` operating point on the CPA curve."""

    coverage: float
    agreement: float
    satisfied: int
    violated: int
    abstained: int
    total: int


@dataclass(frozen=True)
class GuardResult:
    """Co-reported internal-consistency validity guard for a winding field."""

    winding_jump_fraction: float
    non_crossing_violations: int
    counter_source: str
    col_periodic: bool | None
    evaluated_voxels: int


@dataclass(frozen=True)
class ScoreReport:
    """Summary of one scored unroll evaluation run."""

    curve: tuple[CPAPoint, ...]
    guard: GuardResult
    solver_identity: str
    abstention_rate: float
    exploratory: bool = True
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SolverIdentity:
    """Deterministic, seedable, content-addressed solver configuration record."""

    name: str
    config_digest: str
    seed: int
    kernel_citations: tuple[str, ...]

    def as_string(self) -> str:
        return f"{self.name}@{self.config_digest}/seed={self.seed}"


class ChunkCache(Protocol):
    """Structural protocol for chunk caches consumed by `traversal.traverse`."""

    def get_or_fetch(self, arr: Any, cz: int, cy: int, cx: int) -> Any: ...


__all__ = [
    "CPAPoint",
    "ChunkCache",
    "Constraint",
    "ConstraintKind",
    "GuardResult",
    "ScoreReport",
    "SolverIdentity",
    "UnrollOutput",
    "Verdict",
]
