"""Portable CPU-only sheet and column continuation package (`numpy` + `scipy`).

Exposes 3-D trilinear normal-dyad column tracing (`finite_columns`), vectorized
multi-seed finite-dyad scanning with cross-product eigenvector refinement
(`physical_dyad`), anisotropic harmonic-field slab gap continuation
(`harmonic_gap`), and chart-connected trace continuation triplet sampling
(`trace_continuation`).
"""

from __future__ import annotations

from continuation import (
    finite_columns,
    harmonic_gap,
    physical_dyad,
    trace_continuation,
)
from continuation.finite_columns import (
    ADMIT_MIN,
    COLUMNS,
    STEPS,
    ColumnTrace,
    admit_cube,
    dyad_axis,
    orient_column_normal,
    trace_column,
)
from continuation.harmonic_gap import (
    ARMS,
    HALO,
    SPACING_UM,
    TOLERANCE,
    Stencil,
    area_quotas,
    cpu_correction,
    distances,
    edge_weights,
    nearest_scores,
    normal_axes,
    occupancy,
    reconstruct,
    solve,
)
from continuation.physical_dyad import (
    STOP_REASONS,
    finite_dyad_scan,
    make_finite_dyad_scan,
    refine_principal_axis,
)
from continuation.trace_continuation import (
    CAP,
    Grid,
    group,
    match_one,
    neighbors,
    sample_cohort,
    stack_at,
)

__all__ = [
    "ADMIT_MIN",
    "ARMS",
    "CAP",
    "COLUMNS",
    "ColumnTrace",
    "Grid",
    "HALO",
    "SPACING_UM",
    "STEPS",
    "STOP_REASONS",
    "Stencil",
    "TOLERANCE",
    "admit_cube",
    "area_quotas",
    "cpu_correction",
    "distances",
    "dyad_axis",
    "edge_weights",
    "finite_columns",
    "finite_dyad_scan",
    "group",
    "harmonic_gap",
    "make_finite_dyad_scan",
    "match_one",
    "nearest_scores",
    "neighbors",
    "normal_axes",
    "occupancy",
    "orient_column_normal",
    "physical_dyad",
    "reconstruct",
    "refine_principal_axis",
    "sample_cohort",
    "solve",
    "stack_at",
    "trace_column",
    "trace_continuation",
]
