"""Portable CPU-only unroll skeleton package (`numpy` + `scipy`).

Exposes the `(W, M)` unroll contract, multi-pass chunk revisit traversal with
crash-safe journaling, the GWN-guided sparse graph-Laplacian winding solver
(`solver_s`), CPA constraint scoring and consistency guards (`cpa`), 1-D
intensity-valley crossing-edge classification (`edge_classifier`), 3-D local
surface-coherence features (`surface_coherence`), and solver-free discrete
winding-gradient path integration (`winding_gradient_composite`).
"""

from __future__ import annotations

from unroll_skeleton import (
    contract,
    cpa,
    edge_classifier,
    solver_s,
    surface_coherence,
    traversal,
    winding_gradient_composite,
)
from unroll_skeleton.contract import (
    CPAPoint,
    ChunkCache,
    Constraint,
    ConstraintKind,
    GuardResult,
    ScoreReport,
    SolverIdentity,
    UnrollOutput,
    Verdict,
)
from unroll_skeleton.cpa import (
    NON_CROSSING_UNDERIVABLE,
    ConstraintVerdict,
    agreement_coverage_curve,
    consistency_guard,
    parse_wrap_labels,
    score_constraints,
    synthesize_constraints,
)
from unroll_skeleton.edge_classifier import (
    SubnormalDomainError,
    intensity_valley_edges,
    intensity_valley_edges_depth_weighted,
    parabolic_valley_refinement,
    parabolic_valley_refinement_eager,
)
from unroll_skeleton.solver_s import (
    GWN_VOXEL_CHUNK,
    SolverSConfig,
    identity,
    quantize_field,
    run_pipeline,
    run_pipeline_chunked,
    solve,
)
from unroll_skeleton.surface_coherence import (
    combined_confidence,
    local_plane_flatness,
    normal_field_consistency,
    opposing_normal_funnel_score,
)
from unroll_skeleton.traversal import (
    CheckpointJournal,
    PassThroughCache,
    PlanDescriptorMismatch,
    RegionOutOfBoundsError,
    SimulatedInterrupt,
    TraversalPlan,
    TraversalStats,
    covering_chunks,
    plan_descriptor,
    plan_revisit_traversal,
    traverse,
)
from unroll_skeleton.winding_gradient_composite import (
    build_edge_lookup,
    generate_staircase_path,
    path_integrate,
)

__all__ = [
    "CPAPoint",
    "CheckpointJournal",
    "ChunkCache",
    "Constraint",
    "ConstraintKind",
    "ConstraintVerdict",
    "GWN_VOXEL_CHUNK",
    "GuardResult",
    "NON_CROSSING_UNDERIVABLE",
    "PassThroughCache",
    "PlanDescriptorMismatch",
    "RegionOutOfBoundsError",
    "ScoreReport",
    "SimulatedInterrupt",
    "SolverIdentity",
    "SolverSConfig",
    "SubnormalDomainError",
    "TraversalPlan",
    "TraversalStats",
    "UnrollOutput",
    "Verdict",
    "agreement_coverage_curve",
    "build_edge_lookup",
    "combined_confidence",
    "consistency_guard",
    "contract",
    "covering_chunks",
    "cpa",
    "edge_classifier",
    "generate_staircase_path",
    "identity",
    "intensity_valley_edges",
    "intensity_valley_edges_depth_weighted",
    "local_plane_flatness",
    "normal_field_consistency",
    "opposing_normal_funnel_score",
    "parabolic_valley_refinement",
    "parabolic_valley_refinement_eager",
    "parse_wrap_labels",
    "path_integrate",
    "plan_descriptor",
    "plan_revisit_traversal",
    "quantize_field",
    "run_pipeline",
    "run_pipeline_chunked",
    "score_constraints",
    "solve",
    "solver_s",
    "surface_coherence",
    "synthesize_constraints",
    "traversal",
    "traverse",
    "winding_gradient_composite",
]
