"""Pure-NumPy/SciPy turn-placement, sheet-numbering, and sheet-identity solvers.

Submodules
----------
- ``ordered_turns``: exact multi-surface s-t minimum-cut turn placement with
  spiral wrap-around continuation, coarse-to-fine tracking, joint multi-depth
  stack placement, and turn-tracking accuracy scoring.
- ``native_turns``: 3D winding-mesh cross-section slicing, seam overlap and
  duplicate verification, DP bright-line profiling, and per-turn banded /
  multi-height stacked minimum-cut solvers.
- ``sheet_numbers``: structure-tensor + DCT Poisson CT layer flattening,
  orthogonal papyrus fibre band extraction, and convex integer level-move
  sheet numbering.
- ``sheet_identity``: axial-slice spline coordinate frames, 3D chart-normal
  resampling, bidirectional inner-face DP routing, axial-fibre landmark
  ribbons, row-by-row sheet attribution, dual-scan rim gap classification,
  and rim surface continuation.
"""
from __future__ import annotations

from . import native_turns, ordered_turns, sheet_identity, sheet_numbers
from .native_turns import (
    join as join_winding_seams,
    solve_banded as solve_banded_turns,
    solve_stacked as solve_stacked_turns,
)
from .ordered_turns import (
    judge as judge_turn_track,
    solve as solve_ordered_surfaces,
    track as track_turns,
    track_stack as track_turn_stack,
)
from .sheet_identity import Rule, judge_identity as judge_sheet_identity
from .sheet_numbers import Bands, Terms, solve as solve_sheet_numbers

__all__ = [
    "Bands",
    "Rule",
    "Terms",
    "join_winding_seams",
    "judge_sheet_identity",
    "judge_turn_track",
    "native_turns",
    "ordered_turns",
    "sheet_identity",
    "sheet_numbers",
    "solve_banded_turns",
    "solve_ordered_surfaces",
    "solve_sheet_numbers",
    "solve_stacked_turns",
    "track_turn_stack",
    "track_turns",
]
