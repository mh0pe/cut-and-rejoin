# Turn Placement & Sheet Identity (`turn_placement`)

Pure-`numpy`/`scipy` exact combinatorial solvers and textural landmark auditors for placing rolled papyrus turns, numbering sheets across depth profiles, and verifying row-by-row sheet identity in CT cross-sections. No GPU, compiled extensions, or external graph-cut libraries (`ortools`, `PyMaxflow`, `opencv-python`, `scikit-image`) are required.

## Modules

- **[`ordered_turns.py`](ordered_turns.py) — Ordered multi-surface spiral turn placement & stack tracking:**
  - Exact multi-surface $s$-$t$ minimum-cut solver (`solve`, cross-checked against dual-simplex HiGHS LP `solve_lp` and exhaustive `brute`) following Li, Wu, Chen & Sonka (IEEE TPAMI 2006), extended with wrap-around spiral continuation (`follow`) where turn `k` at the final angular column continues into turn `k + 1` at column `0`.
  - Structure-tensor directional lead tables (`slopes`, `leads`, `extend`), coarse-to-fine banded tracking with automatic turn-count selection (`track`), joint multi-depth stack solving (`track_stack`), consensus perturbation judging (`judged`), and turn-jump / merge evaluation (`owner`, `nearest`, `judge`, `merges`, `line_error`).
- **[`native_turns.py`](native_turns.py) — Native-resolution winding cross-sections, seams, and banded solvers:**
  - Pure-NumPy 2D marching-squares plane slicing of 3D winding coordinate meshes (`cut_winding`, `curve`, `coverage`, `outward`, `axis_at`, `load_windings`).
  - Cross-curve brightness profiling (`profiles`, `sheet_support`), inter-turn sheet counting (`further`, `share_near`), and dynamic-programming continuous bright-line tracing (`bright_line`).
  - Consecutive-winding seam verification, duplicate detection, and unwrapped spiral assembly (`seam`, `verdict`, `duplicate`, `join`, `spiral`, `other_turn`, `gaps`, `ends`, `order_table`).
  - Exact per-turn row-band minimum-cut placement at one height (`solve_banded`) or jointly across stacked heights (`solve_stacked`), plus polar-flattened cross-section tracking (`flat_picture`, `reward`, `track_joint`, `paths`).
- **[`sheet_numbers.py`](sheet_numbers.py) — Global integer sheet numbering from orthogonal papyrus fibre bands:**
  - Surface-free 3D layer slope estimation and Neumann DCT Poisson carrier integration (`slopes`, `height`, `carrier`, `flatten`).
  - In-layer orthogonal fibre orientation measurement (`fibres`, `levels`, `classes`) separating written-side horizontal fibres (`WRITTEN = 1`) from outer/back axial fibres (`BACK = 2`), linked across neighbouring depth profiles (`Bands`).
  - Global discrete convex optimization via IRLS conjugate-gradient warm start (`start`) and iterative unit-step $s$-$t$ minimum cuts (`Terms`, `move`, `solve`, `price`; Bioucas-Dias & Valadao 2007).
- **[`sheet_identity.py`](sheet_identity.py) — Axial-fibre landmark ribbons, inner-face DP routing, and rim/gap auditing:**
  - Slice-preserving axial smoothing-spline frames (`frame_curve`, `straighten_frame`, `frame_locate`, `frame_place`) and 3D chart-normal resampling (`chart_grid`, `chart_normals`, `straighten_chart`).
  - Bidirectional dynamic-programming inner-face routing with rival-sheet cost margins (`follow_faces`, `connect`, `match`, `compose`).
  - Axial-fibre landmark ribbon tracking, high-pass cross-boundary correlation, and displaced-papyrus null calibration (`slices`, `ribbon`, `ribbon_back`, `unroll_ribbon`, `across`, `chance_limit`, `fibre_direction`, `ribbon_offset`).
  - Row-by-row sheet attribution (`Rule`, `sheet_ribbons`, `judge_identity`), dual-scan rim alignment and planted-sheet positive controls (`gap_part`, `gap_part_alone`, `planted`, `gap_verdict`, `gap_verdict_alone`), and bidirectional rim outer-surface chaining (`slabs`, `rim_both`, `meeting`, `rim_surfaces`, `rim_below`, `rim_kind`).

## Minimal Example

```python
import numpy as np
from turn_placement import ordered_turns, native_turns, sheet_numbers

# 1. Exact ordered 2-surface spiral placement (turn 0 wraps into turn 1)
rng = np.random.default_rng(7)
cost = rng.normal(0.0, 1.0, size=(2, 1, 8, 6))
S, energy = ordered_turns.solve(
    cost,
    pairs=[(0, 1, 2, 6)],
    step=1,
    smooth=0.4,
    follow=[1, None],
)
assert ordered_turns.check(S, [(0, 1, 2, 6)], step=1, follow=[1, None])

# 2. Exact banded 3-turn placement
band_cost = rng.normal(0.0, 1.0, size=(3, 8, 5))
base = np.repeat(np.array([[0], [4], [8]]), 8, axis=1)
S_band, e_band = native_turns.solve_banded(band_cost, base=base, least=3, step=1, move=0.2)
assert native_turns.check_banded(S_band, least=3, step=1)
```

## Running Tests with Coverage

```bash
pytest --cov=turn_placement --cov-report=term-missing --cov-fail-under=95 tests/test_turn_placement.py
```
