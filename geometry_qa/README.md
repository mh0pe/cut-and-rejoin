# `geometry_qa` — Label-Free Surface QA, Exact UV Injectivity, BCPA Scoring, and Relabel Invariance

Portable pure-`numpy` geometry quality-assurance instruments for rolled-papyrus height stacks, unfolded UV triangle meshes, 3-D winding-constraint cubes, paired-arm BCPA comparisons, and component-ID relabel invariance.

## Modules

- **[`non_crossing.py`](non_crossing.py)** — Consecutive-surface ordering & non-crossing `{0, 1}` violation indicators (`non_crossing_inputs`, `NonCrossingInputs`) with mandatory abstention accounting (`-1` sentinel).
- **[`uv_injectivity.py`](uv_injectivity.py)** — Exact rational (`fractions.Fraction` + Shewchuk orientation bound + Sutherland-Hodgman polygon clipping) UV chart injectivity audit (`uv_injectivity`, `UVInjectivityResult`).
- **[`winding_integrality.py`](winding_integrality.py)** — Skipped-wrap winding-integrality `{0, 1}` violation indicators (`winding_integrality_inputs`, `WindingIntegralityInputs`) over solver cost profiles.
- **[`constraints.py`](constraints.py)** — Deterministic 3-D `REL` and `SAME` pair-constraint builder (`build_cube_constraints`, `line_box_distance`, `CubeConstraints`) with exact umbilicus line-box exclusion and A1 graph potential checks.
- **[`bcpa.py`](bcpa.py)** — Paired-arm Balanced Constraint-Pair Agreement reducer (`score_pair`, `quantize_half_even`, `BcpaPairResult`) with non-finite and int64-unrepresentable abstention tracking.
- **[`interval.py`](interval.py)** — Two-sided paired group-bootstrap confidence intervals (`leg_difference_interval`, `paired_group_bootstrap_interval`, `LegInterval`).
- **[`relabel_invariance.py`](relabel_invariance.py)** — Component-ID permutation and remapping invariance audit (`measure_relabel_invariance`, `draw_permutations`, `all_transpositions`, `apply_mapping`).

## Quick Example

```python
import numpy as np
from geometry_qa import non_crossing_inputs, uv_injectivity, winding_integrality_inputs

# 3-surface height stack over 4 columns (-1 = abstained column)
surfaces = np.array([[10, 12, -1, 11], [24, 25, 23, 24], [38, 38, 37, 22]], dtype=np.int64)
nc = non_crossing_inputs(surfaces)
cost = np.ones((3, 4, 50), dtype=np.float64)
wi = winding_integrality_inputs(surfaces, cost)

# Two non-overlapping UV triangles forming a unit square
uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
inj = uv_injectivity(faces, uv, area_tol=0.0, max_listed_pairs=10)
print(nc.n_supported, int(nc.residual.sum()), wi.abstentions, inj.n_nonadjacent_overlapping_pairs)
```
