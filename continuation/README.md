# `continuation` — Normal-Dyad Column Tracing, Anisotropic Harmonic Gap Bridging, and Chart Continuation

Portable pure-`numpy`/`scipy` modules for following sheet normals across 3-D subvolumes, bridging inter-slab gaps with anisotropic harmonic fields, and sampling distance-matched chart-connected continuation triplets.

## Modules

- **[`finite_columns.py`](finite_columns.py)** — Trilinear unoriented surface-normal dyad interpolation (`n ⊗ n`), relative eigengap gating, sign-continuous normal transport (`orient_column_normal`), 160-step column tracing (`trace_column`, `ColumnTrace`), and 205/256 cube admission (`admit_cube`).
- **[`physical_dyad.py`](physical_dyad.py)** — Vectorized multi-seed finite-dyad stepper (`finite_dyad_scan`, `make_finite_dyad_scan`) and shifted row-cross-product eigenvector refinement (`refine_principal_axis`).
- **[`harmonic_gap.py`](harmonic_gap.py)** — Structure-tensor normal extraction (`normal_axes`), anisotropic/isotropic/axis-permuted 7-point Laplacian conductances (`edge_weights`, `Stencil`), Jacobi-PCG defect-correction harmonic solver (`cpu_correction`, `solve`), linear area-quota mask reconstruction (`area_quotas`, `reconstruct`), and occupancy/distance evaluation (`distances`, `occupancy`).
- **[`trace_continuation.py`](trace_continuation.py)** — Regular `(H, W, 3)` surface trace chart indexing (`Grid`), vertical layer-stack ordering (`stack_at`, `neighbors`), gap stratification (`group`), and chart-connected distance-matched triplet sampling (`match_one`, `sample_cohort`).

## Quick Example

```python
import numpy as np
from continuation import make_finite_dyad_scan, trace_column

# Uniform +z normal field over a 180 x 8 x 8 volume
field = np.zeros((180, 8, 8, 3), dtype=np.float64)
field[..., 0] = 1.0
support = np.ones((180, 8, 8), dtype=bool)

col = trace_column(field, (4.0, 3.5, 3.5), support=support)
scan = make_finite_dyad_scan()(field, support, np.array([[4.0, 3.5, 3.5]]))
print(col.passes_original_style_gate, bool(scan["passes_original_style_gate"][0]))
```
