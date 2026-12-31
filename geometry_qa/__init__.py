"""Portable CPU-only geometry quality-assurance and unrolling evaluation package (`numpy`).

Exposes label-free consecutive-surface non-crossing indicators (`non_crossing`),
exact rational triangle-mesh UV injectivity audits (`uv_injectivity`),
skipped-wrap winding-integrality indicators (`winding_integrality`), 3-D cube
pair-constraint construction with A1/A2 guards (`constraints`), paired-arm
Balanced Constraint-Pair Agreement scoring (`bcpa`), paired group-bootstrap
confidence intervals (`interval`), and instance-ID relabel-invariance auditing
(`relabel_invariance`).
"""

from __future__ import annotations

from geometry_qa import (
    bcpa,
    constraints,
    interval,
    non_crossing,
    relabel_invariance,
    uv_injectivity as uv_injectivity_mod,
    winding_integrality,
)
from geometry_qa.bcpa import (
    UNREPRESENTABLE_ABS,
    BcpaPairResult,
    quantize_half_even,
    score_pair,
)
from geometry_qa.constraints import (
    COUNT_KEYS,
    EXCLUDED_A1,
    EXCLUDED_UMBILICUS,
    EXCLUSION_REASONS,
    KIND_REL,
    KIND_SAME,
    CubeConstraints,
    PairConstraint,
    build_cube_constraints,
    line_box_distance,
)
from geometry_qa.interval import (
    PURPOSE_SUCCESSOR_TRIAL,
    PURPOSE_SYNTHETIC_CONTROL,
    LegInterval,
    LegIntervalRefused,
    leg_difference_interval,
    paired_group_bootstrap_interval,
)
from geometry_qa.non_crossing import (
    ABSENT,
    NonCrossingError,
    NonCrossingInputs,
    non_crossing_inputs,
)
from geometry_qa.relabel_invariance import (
    MODES,
    MODE_CONSTRAINTS,
    MODE_FIELD,
    MODE_LABEL,
    OUTCOME_COMPARED,
    OUTCOME_FAILED,
    STRATEGIES,
    STRATEGY_ALL_TRANSPOSITIONS,
    STRATEGY_REMAP,
    STRATEGY_SAMPLED,
    Comparison,
    PermutationRow,
    RelabelInvarianceResult,
    all_transpositions,
    apply_mapping,
    apply_permutation,
    compare_outputs,
    draw_permutations,
    mapping_digest,
    measure_relabel_invariance,
    permutation_digest,
)
from geometry_qa.uv_injectivity import (
    UVInjectivityError,
    UVInjectivityResult,
    uv_injectivity,
)
from geometry_qa.winding_integrality import (
    DELTA_MIN,
    WindingIntegralityError,
    WindingIntegralityInputs,
    winding_integrality_inputs,
)

__all__ = [
    "ABSENT",
    "BcpaPairResult",
    "COUNT_KEYS",
    "Comparison",
    "CubeConstraints",
    "DELTA_MIN",
    "EXCLUDED_A1",
    "EXCLUDED_UMBILICUS",
    "EXCLUSION_REASONS",
    "KIND_REL",
    "KIND_SAME",
    "LegInterval",
    "LegIntervalRefused",
    "MODES",
    "MODE_CONSTRAINTS",
    "MODE_FIELD",
    "MODE_LABEL",
    "NonCrossingError",
    "NonCrossingInputs",
    "OUTCOME_COMPARED",
    "OUTCOME_FAILED",
    "PURPOSE_SUCCESSOR_TRIAL",
    "PURPOSE_SYNTHETIC_CONTROL",
    "PairConstraint",
    "PermutationRow",
    "RelabelInvarianceResult",
    "STRATEGIES",
    "STRATEGY_ALL_TRANSPOSITIONS",
    "STRATEGY_REMAP",
    "STRATEGY_SAMPLED",
    "UNREPRESENTABLE_ABS",
    "UVInjectivityError",
    "UVInjectivityResult",
    "WindingIntegralityError",
    "WindingIntegralityInputs",
    "all_transpositions",
    "apply_mapping",
    "apply_permutation",
    "bcpa",
    "build_cube_constraints",
    "compare_outputs",
    "constraints",
    "draw_permutations",
    "interval",
    "leg_difference_interval",
    "line_box_distance",
    "mapping_digest",
    "measure_relabel_invariance",
    "non_crossing",
    "non_crossing_inputs",
    "paired_group_bootstrap_interval",
    "permutation_digest",
    "quantize_half_even",
    "relabel_invariance",
    "score_pair",
    "uv_injectivity",
    "uv_injectivity_mod",
    "winding_integrality",
    "winding_integrality_inputs",
]
