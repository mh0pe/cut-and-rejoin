# `unroll_skeleton` — Winding-Field Solver Skeleton, Edge Classifiers, and Resumable Chunk Traversal

Portable pure-`numpy`/`scipy` reference modules for volumetric winding-field estimation, crossing-edge detection, constraint-pair agreement (CPA) scoring, and crash-safe multi-pass chunk traversal.

## Modules

- **[`contract.py`](contract.py)** — Immutable `(W, M)` output contract (`UnrollOutput`), `Constraint`, `CPAPoint`, `GuardResult`, `ScoreReport`, `SolverIdentity`, and structural `ChunkCache` protocol.
- **[`traversal.py`](traversal.py)** — Seeded multi-pass chunk revisit planner (`plan_revisit_traversal`, `covering_chunks`), CRC32-checked fsync journal (`CheckpointJournal`), resumable `traverse`, and `PassThroughCache`.
- **[`solver_s.py`](solver_s.py)** — Truncated Generalized Winding Number (GWN) dipole field + Jacobi-preconditioned sparse graph-Laplacian CG winding solver (`SolverSConfig`, `solve`, `run_pipeline_chunked`, `quantize_field`, `identity`).
- **[`cpa.py`](cpa.py)** — Synthetic constraint synthesis (`synthesize_constraints`), JSON record parser (`parse_wrap_labels`), half-to-even constraint scoring (`score_constraints`), confidence-ranked CPA curves (`agreement_coverage_curve`), and 2-D/3-D winding-jump guard (`consistency_guard`).
- **[`edge_classifier.py`](edge_classifier.py)** — 1-D scan-line intensity-valley crossing-edge detectors (`intensity_valley_edges`, `intensity_valley_edges_depth_weighted`, `parabolic_valley_refinement`).
- **[`surface_coherence.py`](surface_coherence.py)** — Local `k`-NN oriented-point coherence features (`normal_field_consistency`, `local_plane_flatness`, `opposing_normal_funnel_score`, `combined_confidence`).
- **[`winding_gradient_composite.py`](winding_gradient_composite.py)** — Solver-free discrete winding-gradient path integration (`build_edge_lookup`, `generate_staircase_path`, `path_integrate`).

## Quick Example

```python
import numpy as np
from unroll_skeleton import (
    SolverSConfig,
    agreement_coverage_curve,
    consistency_guard,
    solve,
    synthesize_constraints,
)

# Synthetic concentric-shell volume
zz, yy, xx = np.meshgrid(
    np.arange(16, dtype=np.float64),
    np.arange(20, dtype=np.float64),
    np.arange(20, dtype=np.float64),
    indexing="ij",
)
r = np.hypot(yy - 9.5, xx - 9.5)
vol = 0.5 + 0.5 * np.cos(2.0 * np.pi * r / 4.5)
out = solve(vol, SolverSConfig(abstain_by_distance=False, abstain_by_ambiguity=False))

truth = np.floor(r / 4.5).astype(np.int64)
constraints = synthesize_constraints(truth, n_collections=3, points_per_collection=2, seed=7)
curve = agreement_coverage_curve(out, constraints, coverage_grid=(0.0, 0.5, 1.0))
guard = consistency_guard(out, col_periodic=False, periodic_axes=())
print(out.w.shape, len(curve), guard.evaluated_voxels)
```
