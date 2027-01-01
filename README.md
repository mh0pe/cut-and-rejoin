# Fewer layer changes and larger sheets: cut where two traces disagree, then join

*Part of my **Vesuvius Challenge** open-source portfolio: [vesuvius-worklog](https://github.com/mh0pe/vesuvius-worklog) · [fast-ink-maps](https://github.com/mh0pe/fast-ink-maps) · [vesuvius-accelerators](https://github.com/mh0pe/vesuvius-accelerators) · [vesuvius-hunt-skill](https://github.com/mh0pe/vesuvius-hunt-skill) · [marks-between-scans](https://github.com/mh0pe/marks-between-scans) · [**cut-and-rejoin**](https://github.com/mh0pe/cut-and-rejoin) · [faster-herculex](https://github.com/mh0pe/faster-herculex) · [awesome-project-vesuvius](https://github.com/mh0pe/awesome-project-vesuvius) · [Research Preprints](https://github.com/mh0pe/vesuvius-worklog/tree/main/papers)*

[![CI](https://github.com/mh0pe/cut-and-rejoin/actions/workflows/ci.yml/badge.svg)](https://github.com/mh0pe/cut-and-rejoin/actions/workflows/ci.yml)
[![Coverage](assets/coverage.svg)](https://github.com/mh0pe/cut-and-rejoin/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

> **Companion research preprints:**
> - **01** — [Sheet-switch frequency and surface size after cutting and rejoining](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/01-sheet-switch-frequency-and-surface-size-cut-and-rejoin.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/01-sheet-switch-frequency-and-surface-size-cut-and-rejoin.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/01-sheet-switch-frequency-and-surface-size-cut-and-rejoin.tex))
> - **05** — [Correlated turn-number errors in repeated tracing](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/05-correlated-turn-number-errors-in-repeated-tracing.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/05-correlated-turn-number-errors-in-repeated-tracing.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/05-correlated-turn-number-errors-in-repeated-tracing.tex))
> - **14** — [Non-uniqueness in exact turn assignments](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/14-non-uniqueness-in-exact-turn-assignments.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/14-non-uniqueness-in-exact-turn-assignments.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/14-non-uniqueness-in-exact-turn-assignments.tex))
> - **16** — [Repeatability of blinded vision-model sheet continuity](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/16-repeatability-of-blinded-vision-model-sheet-continuity.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/16-repeatability-of-blinded-vision-model-sheet-continuity.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/16-repeatability-of-blinded-vision-model-sheet-continuity.tex))
> - **18** — [When the Vesuvius surface score rewards merged sheets](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/18-when-vesuvius-surface-score-rewards-merged-sheets.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/18-when-vesuvius-surface-score-rewards-merged-sheets.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/18-when-vesuvius-surface-score-rewards-merged-sheets.tex))
> - **00** — [Reassessment of 1,109 methods set aside](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/00-reassessment-of-methods-set-aside.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/00-reassessment-of-methods-set-aside.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/00-reassessment-of-methods-set-aside.tex))

A 3D papyrus sheet tracer such as [HerculeX](https://github.com/adambetka2/HerculeX) (`unroll-trace --save-graph`) follows rolled papyrus layers through a CT scan of a carbonized scroll. Now and then it slips across a gap from one wrap to the next ("layer change"), putting everything downstream on the wrong turn. These CPU-only tools detect most of those layer slips without reading raw CT volumes or requiring a GPU, cut around disagreements between two independent traces, and rejoin the agreed fragments into larger sheets:

- **[`cut.py`](cut.py)** compares two independent `HerculeX` traces of the same Z-slab built from distinct 3D surface cues — typically the public **`m7` surface prediction** (neural papyrus-sheet probability volume) and the public **lasagna inter-sheet gap field** (predicted spacing between adjacent papyrus layers). Wherever the two traces disagree on sheet connectivity, one has slipped layers, so the sheet is cut there and local bridging votes are recorded.
- **[`join.py`](join.py)** merges agreed fragments across all overlapping slabs of a scroll into larger sheets — lifting **`N50` sheet size** (the sheet area threshold at which half of the total recovered papyrus area lies in sheets at least that large) — while refusing any merge incompatible with rolled-papyrus geometry.
- **[`to_tifxyz.py`](to_tifxyz.py)** exports joined sheets as **`tifxyz` 3D surface coordinate meshes** (`z.tif`, `y.tif`, `x.tif` 2D coordinate grids plus `meta.json` mapping unfolded page pixels to 3D scan voxels) for `VC3D` and downstream ink-detection readers.
- **[`count_jumps.py`](count_jumps.py)** measures layer-change rates at equal area against **`ATLAS-30K` reference papyrus pieces** ([`Qualzz20/ATLAS-30K`](https://huggingface.co/datasets/Qualzz20/ATLAS-30K), independently traced reference patches in [`known/`](known)) using the raw CT scan as judge.

The optional native C99/OpenMP neighbor kernel shares [`vesuvius_spatial_core.h`](vesuvius_spatial_core.h) with [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators), and [`scans.py`](scans.py) delegates to `vesuvius_core` when installed (with a standalone OME-Zarr / `.vcd3d.zarr` fallback). Companion pure-`numpy`/`scipy` packages cover post-tracing flattening and multi-witness cutting ([`sheet_recovery_v3/`](sheet_recovery_v3)), winding-field estimation ([`unroll_skeleton/`](unroll_skeleton)), sheet continuation ([`continuation/`](continuation)), label-free geometry QA ([`geometry_qa/`](geometry_qa)), and global turn placement and sheet identity ([`turn_placement/`](turn_placement), including [`sheet_identity.py`](turn_placement/sheet_identity.py)).

![One place in PHerc. 1451](pictures/PHerc1451-z12966.jpg)

*One place in PHerc. 1451, 1.4 mm wide. Left: a single sheet of the trace changes from one layer to the next. Right: the same place after cutting and joining. The points are the traced sheets where they cross this slice.*

```mermaid
flowchart LR
    A["Dual HerculeX Slabs (m7 + lasagna)"] --> B["cut.py (Disagreement Cuts)"]
    B --> C["join.py (sheets.npz)"]
    C --> D["to_tifxyz.py (VC3D Meshes)"]
    C --> E["count_jumps.py (ATLAS-30K Audit)"]
```

## Table of Contents

- [Results](#results)
  - [Join vs cut-only and random-drop equal-area control](#join-vs-cut-only-and-random-drop-equal-area-control)
  - [Wider two-trace corpus](#wider-two-trace-corpus)
- [Prerequisites](#prerequisites)
- [Installation & Quick Start](#installation--quick-start)
  - [Running on your own scroll](#running-on-your-own-scroll)
  - [Counting layer changes](#counting-layer-changes)
- [Docker](#docker)
- [Optional native neighbor lookup](#optional-native-neighbor-lookup)
- [Package & Module Overview](#package--module-overview)
  - [Sheet Recovery v3](#sheet-recovery-v3)
  - [Unroll Skeleton, Continuation & Geometry QA](#unroll-skeleton-continuation--geometry-qa)
  - [Turn Placement and Sheet Identity](#turn-placement-and-sheet-identity)
- [How it works](#how-it-works)
- [Scope, Limits & Provenance](#scope-limits--provenance)
  - [When not to use this](#when-not-to-use-this)
- [Contributing & Support](#contributing--support)
- [Credit, Data & License](#credit-data--license)
- [How it was made](#how-it-was-made)

## Results

Four scrolls, tested on independent pieces of papyrus ([ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K)) with the raw scan as judge. All four rows of a scroll start from the same trace and are compared **at the same area**, because cutting alone always looks better when it simply throws papyrus away. HerculeX was run slab by slab, so its own sheets end where a slab ends. "Joined only" shows what joining does by itself. The area is that of the sheets. Layer changes are counted where known pieces lie, which is a small part of it (see [Scope, Limits & Provenance](#scope-limits--provenance)).

| Scroll | Area compared, cm² | Variant | Layer changes in 100 steps of 40 voxels (.4 mm) | Half of the area lies in sheets of at least (`N50`), cm² |
|---|---:|---|---:|---:|
| **PHerc. 1299**, 22 slabs | 1,536 | HerculeX's trace | 1.32 | 0.86 |
| | | cut only | 0.32 | 0.14 |
| | | joined only | 1.16 | 1.63 |
| | | **cut and joined** | **0.36** | **1.79** |
| **PHerc. 1451**, 5 slabs | 795 | HerculeX's trace | 0.85 | 3.72 |
| | | cut only | 0.31 | 0.75 |
| | | joined only | 0.80 | 6.06 |
| | | **cut and joined** | **0.32** | **6.27** |
| **PHerc. 1545**, 5 slabs | 1,025 | HerculeX's trace | 1.18 | 1.41 |
| | | cut only | 0.40 | 0.23 |
| | | joined only | 1.19 | 2.43 |
| | | **cut and joined** | **0.42** | **1.99** |
| **PHerc. 332**, 5 slabs | 596 | HerculeX's trace | 0.57 | 29.6 |
| | | cut only | 0.32 | 3.03 |
| | | joined only | 0.56 | 40.1 |
| | | **cut and joined** | **0.31** | **24.0** |

![Cut and rejoin vs baselines at equal area](results/four-scrolls.png)

*Equal-area comparison of layer changes per 100 steps (lower is better) and `N50` sheet size in cm² (higher is better) across the four benchmark scrolls, with random-drop control rates on the right.*

- **Three scrolls gain on both counts.** About two thirds of the layer changes are gone, and the sheets are 1.4 to 2.1 times larger. Size comes from joining, which alone gives 1.6 to 1.9 times. The cut is what removes the layer changes.
- **The mark set beforehand** was half the changes and 1.5 times the size. PHerc. 1299 and 1451 pass. **PHerc. 1545 just misses the size** (1.41 times).
- **The overall test missed its criterion.** It required both improvements on PHerc. 1299, 1451 and 1545.
- **PHerc. 332 misses both targets.** Its trace was good already: the sheets get smaller, and the changes fall by 46%, not by half. There, use the trace as it is or join without cutting.
- **It costs papyrus.** The cut gives up 32% of the traced area on 1299, 19% on 1451, 34% on 1545 and 16% on 332.
- **The range** (95 in 100) of the fall, in changes in 100 steps, from drawing the known pieces anew 2,000 times: 1299 -1.27 to -0.71, 1451 -0.73 to -0.33, 1545 -0.93 to -0.61, 332 -0.44 to -0.12.
- **The judge** was right on 85 to 94 of 100 test steps where the answer is known.

### Join vs cut-only and random-drop equal-area control

- **Joining lifts N50 by 7.9–12.8× over cut-only** (`12.8×` on PHerc. 1299, `8.4×` on 1451, `8.7×` on 1545, `7.9×` on 332) with `Δjump ≤ +0.035` changes per 100 steps (95% CI spans 0 on all four scrolls).
- **Random-drop equal-area control** (dropping the same fraction of area at random instead of cutting where traces disagree) yields `1.316`, `0.830`, `1.378`, and `0.549` changes per 100 steps; cut-and-joined drops far lower while reaching `3.1×`, `2.5×`, `2.1×`, and `1.1×` larger N50.
- **Usable sheets `≥ 3 cm²` on PHerc. 1299** rise from `4.3` to `462.7 cm²`.

### Wider two-trace corpus

Per-scroll metrics are recorded in [`results/multi_scroll.csv`](results/multi_scroll.csv).

![Wider two-trace corpus](results/wider-scrolls.png)

*Traced area (cm²), sheet count, and layer-change rate across the larger unsealed two-trace scrolls in `whole-sheets-20261224`.*

Across 23 unsealed scrolls (`whole-sheets-20261224`), traced output totals `36,194 cm²` (`32,136 cm²` across 14 two-trace scrolls):

| Scroll | Sheets | Area (cm²) | Changes / 100 steps | Detail / vs 1-trace | Status |
|---|---:|---:|---:|---|---|
| **PHerc. 800** | 709 | 5,865 | — | Largest sheet `137 cm²` | — |
| **PHerc. 125** | 670 | 3,716 | 0.47 | `1,626,916` steps; vs `0.78` (1-trace), `2.6×` area | `≤ 0.50` |
| **PHerc. 191** | 417 | 2,019 | 0.41 | vs `0.67` (1-trace), `3.4×` area | `≤ 0.50` |
| **PHerc. 358** | 378 | 1,942 | 0.26 | vs `0.53` (1-trace), `3.8×` area | `≤ 0.50` |
| **PHerc. 813** | 329 | 1,917 | 0.21 | — | `≤ 0.50` |
| **PHerc. 826** | 354 | 1,824 | 0.45 | — | `≤ 0.50` |
| **PHerc. 1218** | 271 | 1,262 | 0.42 | — | `≤ 0.50` |
| **PHerc. 257** | — | — | **0.59** | — | **Fails `≤ 0.50`** |

- **Public uncut baseline:** 11 public uncut whole-scroll HerculeX m7 sets (`broekzak/herculex_sheets`, `≥ 100k` steps) measure `0.66–3.06` changes/100 (`0/11 ≤ 0.50`).
- **Negative ablation (3rd trace):** adding a 3rd trace discards extra area (`-18%` on PHerc. 332; `30,539 → 24,544 cm²` across 13 scrolls).

Downstream **Sheet Recovery v3** on the unsealed cohort produces `752` multi-piece sheets / `10,160 cm²` across 26 scrolls (`2,057 s → 533.6 s` = `3.85×` cold / `293.4 s` = `7.01×` warm on 64 Turin cores).

The settings were chosen on PHerc. 814 alone, and the marks and slabs were written down in our dated notes before anything was counted. [`results/four-scrolls.csv`](results/four-scrolls.csv), [`results/multi_scroll.csv`](results/multi_scroll.csv), and [`results/sample_runtime.csv`](results/sample_runtime.csv) hold every number; `python3 results/charts.py` regenerates both figures.

## Prerequisites

- **Python `>= 3.10`** (CPU-only; no GPU or local CT volume is required for `cut.py`, `join.py`, or `to_tifxyz.py`).
- **Python packages** listed in [`requirements.txt`](requirements.txt): `numpy`, `scipy`, `numba`, `tifffile`, and `numcodecs` (plus `pytest` to run [`tests/test_equivalence.py`](tests/test_equivalence.py) and `Pillow` to rebuild charts with [`results/charts.py`](results/charts.py)).
- **Optional C99 compiler + OpenMP** (`cc` / `gcc` / `clang` with `-fopenmp`) to build `libnative_neighbors.so` from [`native_neighbors.c`](native_neighbors.c) and [`vesuvius_spatial_core.h`](vesuvius_spatial_core.h) (`6.93×` faster than cold Numba JIT on neighbor lookups; tools fall back to Numba automatically when `libnative_neighbors.so` is absent).

## Installation & Quick Start

Clone the repository and install Python dependencies:

```bash
git clone https://github.com/mh0pe/cut-and-rejoin.git && cd cut-and-rejoin
pip install -r requirements.txt
```

*(Optional)* Compile the native C99/OpenMP neighbor library and verify the equivalence test suite:

```bash
cc -std=c99 -O3 -ffp-contract=off -fopenmp -fPIC -shared native_neighbors.c -o libnative_neighbors.so
OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q
```

Expected test output (in a standalone checkout where the sibling `vesuvius-accelerators` repository is absent, one cross-repo header-hash check is skipped):

```text
s...                                                                     [100%]
3 passed, 1 skipped in 2.59s
```

**First run on a CPU (`sample/` PHerc. 332 pipeline).** [`sample/`](sample) contains two traces (`sample/first/` from `m7` and `sample/second/` from lasagna) of a two-slab region of `PHerc. 332` (`z = 5680..6032`):

```bash
for u in unit_z05680_05952 unit_z05760_06032; do
  python3 cut.py sample/first/$u.npz sample/second/$u.npz out --roll rolls.json --scroll PHerc0332
done
python3 join.py out/sheets.npz out/unit_*.npz --roll rolls.json --scroll PHerc0332
python3 to_tifxyz.py out/sheets.npz out/meshes --roll rolls.json --scroll PHerc0332 --least-cm2 0.5
```

**Expected output** (`join.py` ends with `128 sheets, 37 cm2` — `sheets 128 | cm2: all 37 ...` — and `to_tifxyz.py` ends with `29 meshes, 18 cm2` — `meshes 29 cm2 18 in out/meshes`; elapsed seconds vary by CPU):

```text
{"slab": "unit_z05680_05952", "points": 682243, "traces_disagree": 0.0247, "no_second_trace": 0.0611, "kept": 0.8509, "parts": 218, "largest_cm2": [0.91, 0.9, 0.7, 0.63, 0.62], "seconds": 18}
{"slab": "unit_z05760_06032", "points": 687076, "traces_disagree": 0.0236, "no_second_trace": 0.0618, "kept": 0.8647, "parts": 226, "largest_cm2": [0.88, 0.84, 0.72, 0.72, 0.63], "seconds": 4}
parts 444 | turns rise inward in 1.0 | links 1261 1 s
links that close a ring rightly 107 wrongly 0 | refused 841 | joined 313 5 s
sheets 128 | cm2: all 37 largest [1.2, 1.2, 0.9, 0.9, 0.9, 0.8] | in sheets of 3 cm2 and more: 0 | half of the area in sheets of at least 0.52 | 5 s
meshes 29 cm2 18 in out/meshes
```

*(Note: `sample/` demonstrates end-to-end execution on a small fixture; on `PHerc. 332` as a whole, single-trace switches are already low enough that cutting does not pay — see [When not to use this](#when-not-to-use-this).)*

### Running on your own scroll

1. Trace every slab twice with HerculeX (`unroll-trace --save-graph`) from two different 3D predictions of the papyrus. We used the public sheet prediction (`m7`) for the first trace and the inter-sheet gaps from the public lasagna field for the second. Two runs on the same prediction repeat the same mistakes and do not help. Slabs must overlap (ours: 768 slices, one every 576) and be named `unit_z<first>_<last>`.
2. Describe the scroll in a JSON file like [`rolls.json`](rolls.json): the middle axis line of the roll that the tracer was given (`z, y, x`), its `--curl`, and `voxel_um`.
3. Run `cut.py` for every slab (one to three minutes on four to eight cores), `join.py` once for the scroll (10 to 34 seconds for the four benchmark scrolls), then `to_tifxyz.py`. If the second trace was made with the opposite `--curl`, pass `--mirrored` to `cut.py`.

### Counting layer changes

[`count_jumps.py`](count_jumps.py) compares sets of sheets on known reference pieces (`ATLAS-30K`), reading small boxes from the raw scan in the public store (or `--scan LOCAL.zarr/2`) as judge. [`known/`](known) holds the reference pieces for the four benchmark scrolls. Note that [`sample/`](sample) (`z = 5680..6032`) does **not** overlap [`known/PHerc0332.npz`](known/PHerc0332.npz); `count_jumps.py` exits cleanly with a message when there is zero overlap.

```bash
python3 join.py trace.npz first/unit_z* --unjoined --roll rolls.json --scroll PHerc1451
python3 count_jumps.py trace.npz sheets.npz --roll rolls.json --scroll PHerc1451 --known known/PHerc1451.npz
```

## Docker

Build and run the self-contained CPU container ([`Dockerfile`](Dockerfile)), which compiles `libnative_neighbors.so` with OpenMP and runs the full test suite by default:

```bash
docker build -t cut-and-rejoin:ci .
docker run --rm cut-and-rejoin:ci
```

You can also run `cut.py`, `join.py`, or `to_tifxyz.py` inside the container by overriding the command and mounting a host directory:

```bash
docker run --rm -v "$PWD/out:/tmp/out" cut-and-rejoin:ci \
  python3 cut.py sample/first/unit_z05680_05952.npz sample/second/unit_z05680_05952.npz /tmp/out --roll rolls.json --scroll PHerc0332
```

## Optional native neighbor lookup

The CPU spatial-hash kernels shared with [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators) ([`native_neighbors.c`](native_neighbors.c) + [`native_neighbors.py`](native_neighbors.py), backed by [`vesuvius_spatial_core.h`](vesuvius_spatial_core.h)) accelerate `cells()` and `nearest()` in `cut.py` and `join.py`. They use the exact same eight-voxel cells and tie-breaking nearest-point rules as the Numba version in [`traces.py`](traces.py). Include `-fopenmp` to enable multi-threaded lookup, and set `OMP_WAIT_POLICY=PASSIVE` when running alongside multi-process workloads:

```bash
cc -std=c99 -O3 -ffp-contract=off -fopenmp -fPIC -shared native_neighbors.c -o libnative_neighbors.so
OMP_WAIT_POLICY=PASSIVE python3 cut.py sample/first/unit_z05680_05952.npz sample/second/unit_z05680_05952.npz out --roll rolls.json --scroll PHerc0332
```

The tools fall back to Numba when `libnative_neighbors.so` is absent (or delegate to `native.kernels` from `vesuvius_core` when installed). Numba still runs the remaining stages, including sheet-order checks. Recorded 4-vCPU timings on `sample/` ([`results/sample_runtime.csv`](results/sample_runtime.csv)):

| Backend | Full `sample/` pipeline | `unit_z05680_05952` `cut.py` | Isolated `cells + sort + nearest` | Output parity |
|---|---:|---:|---:|---|
| Numba cold JIT | 68.850 s | 43 s | 3,514.1 ms | baseline (`128` sheets / `37 cm²`, `29` meshes / `18 cm²`) |
| Numba warm JIT | 32.547 s | — | 487.0 ms | `121/121` data & mesh files byte-identical |
| Native OpenMP (`-fopenmp`) | 31.279 s | 8 s | 507.3 ms (`6.93×` vs cold JIT) | `121/121` data & mesh files byte-identical (only JSON elapsed seconds differ) |

The native lookup also matched more than 1.4 million reference queries on the two PHerc. 332 sample slabs.

## Package & Module Overview

| Package / Module | Purpose |
|---|---|
| [`sheet_recovery_v3/`](sheet_recovery_v3) | Metric re-flattening (`flat.py`), multi-witness layer-step cutting & gap bonding (`layers.py`), and outer-shell / wrapping-film detection (`wrapping.py`). |
| [`unroll_skeleton/`](unroll_skeleton) | `(W, M)` unroll contract & resumable traversal, GWN/Laplacian CG winding solver, intensity-valley edge classifiers, and discrete winding-gradient integration. |
| [`continuation/`](continuation) | Normal-dyad column tracing (`finite_columns.py`, `physical_dyad.py`), anisotropic harmonic gap bridging (`harmonic_gap.py`), and chart continuation (`trace_continuation.py`). |
| [`geometry_qa/`](geometry_qa) | Label-free non-crossing and winding-integrality checks, exact rational UV injectivity audits, BCPA scoring, bootstrap intervals, and relabel invariance. |
| [`turn_placement/`](turn_placement) | Ordered multi-surface spiral turn placement (`ordered_turns.py`), winding cross-sections & banded turn solvers (`native_turns.py`), and fibre-band integer sheet numbering (`sheet_numbers.py`); plus `sheet_identity.py` below. |
| [`turn_placement/sheet_identity.py`](turn_placement/sheet_identity.py) | Axial-fibre landmark ribbons, bidirectional inner-face DP routing, dual-scan rim material classification with planted controls, and rim outer-surface continuation. |

### Sheet Recovery v3

[`sheet_recovery_v3/`](sheet_recovery_v3) (`from sheet_recovery_v3 import flat, layers, wrapping`) bundles three standalone post-tracing modules containing generic geometry and CT-profile algorithms (no scroll coordinate lists, Drive IDs, or private paths are embedded):

- **[`sheet_recovery_v3/flat.py`](sheet_recovery_v3/flat.py) — Metric re-flattening:**
  - `flat.flatten(V, step)` re-unrolls a `(H, W, 3)` 3D surface grid (`step` map pixels per grid cell, `4 * step` scan voxels) so 2D page distances match 3D scan distances and holes open by their true 3D span. It excludes cells squashed more than `LOSS = 2.5×`, breaks jumps above `JUMP = 5.0×`, prunes duplicate shifted papyrus copies via `flat.twice(P, ok, deep, near=6., least=12, most=100)`, solves an Anderson-accelerated sparse quad layout (`flat.layout(P, ok, st, h, rounds=200, tol=.02)` with `flat.filled(P, ok, sweeps=12)` and `flat.stretch(gr, gc)`), rasterizes back-mappings via `flat.raster(Y, use, y0, x0, h, Hn, Wn)` and `flat.bil(Z, rc)`, and returns `(N, O_px, stats)` (or `None` when fewer than 60 valid cells remain).
- **[`sheet_recovery_v3/layers.py`](sheet_recovery_v3/layers.py) — Multi-witness layer-step cutting & gap bonding:**
  - `layers.cut(pieces, um, procs, rounds=3, say=print)` partitions each page into ~1.5 mm (`PATCH = 160` voxel) patches (`layers.heights(pieces, procs)`, `layers.grid(p)`, `layers.foot(X, N, c, far=FAR)`), builds patch-by-witness normal-distance tables (`layers.table(k, own=False)`, `layers.thick(T)`), tallies distance-weighted witness votes for same-layer vs step-up/step-down transitions (`layers.vote(a, b, la, lb, t)`, `layers.score(V)`), and cuts pages by signed-edge mutex watershed (`layers.divide(edges, m)`).
  - `layers.masks(k, rim=3)` and `layers.parts(A, rim=3)` split stepped pages into buffered pieces (`name`, `name#2`, ...) with `blake2b` digests, while `layers.bond(J, procs)` evaluates candidate cross-gap joins between pieces using the same witness vote.
- **[`sheet_recovery_v3/wrapping.py`](sheet_recovery_v3/wrapping.py) — Outer-shell & wrapping-film detection:**
  - `wrapping.whole(sc, threads=64, scan_map=None)` reads the `1/8`-scale (`l + 3`) masked `uint8` OME-Zarr scan from the public S3 store; `wrapping.air(h, g=255)` finds the Otsu air-vs-papyrus threshold from grey histogram `h`; `wrapping.across(A, P, N)`, `wrapping.speaks(o, T)`, and `wrapping.beside(o, T)` sample `±240` voxels along surface normals; and `wrapping.judge(sc, um, names, cm2, O, h, at=None, geo_dir=None)` separates whole-wrapping surfaces (`>= 0.44`) and partial-wrapping surfaces (`0.20..0.44`).

Minimal standalone verification on synthetic inputs:

```python
import numpy as np
from sheet_recovery_v3 import flat, wrapping

r, c = np.meshgrid(np.arange(20, dtype=np.float32), np.arange(20, dtype=np.float32), indexing="ij")
V = np.stack([r * 8.0, c * 8.0, np.zeros_like(r)], axis=-1)
N, O_px, stats = flat.flatten(V, step=2)
print("flattened shape:", N.shape, "kept:", stats["kept"], "within5:", stats["within5"])

hist = np.zeros(256, dtype=int)
hist[35:55] = 500    # air peak
hist[120:150] = 300  # papyrus peak
print("air threshold:", wrapping.air(hist, g=135))
```

Expected output:

```text
flattened shape: (21, 22, 3) kept: 400 within5: 1.0
air threshold: 86
```

### Unroll Skeleton, Continuation & Geometry QA

Three standalone, pure-`numpy`/`scipy` CPU packages extend `cut-and-rejoin` with volumetric winding-field estimation, inter-slab sheet continuation, and label-free geometry quality assurance (covered on synthetic fixtures in [`tests/test_skeleton_continuation_qa.py`](tests/test_skeleton_continuation_qa.py)):

- **[`unroll_skeleton/`](unroll_skeleton) ([`unroll_skeleton/README.md`](unroll_skeleton/README.md)) — Winding-field solver skeleton, edge classifiers & resumable traversal:**
  - [`unroll_skeleton/contract.py`](unroll_skeleton/contract.py) & [`unroll_skeleton/traversal.py`](unroll_skeleton/traversal.py): `(W, M)` unroll output contract (`UnrollOutput`, `Constraint`, `CPAPoint`, `GuardResult`, `SolverIdentity`, `ChunkCache`) and deterministic multi-pass chunk revisit planning (`plan_revisit_traversal`, `covering_chunks`) with CRC32-checked fsync journaling (`CheckpointJournal`, `traverse`).
  - [`unroll_skeleton/solver_s.py`](unroll_skeleton/solver_s.py) & [`unroll_skeleton/cpa.py`](unroll_skeleton/cpa.py): truncated Generalized Winding Number (GWN) dipole field + Jacobi-preconditioned sparse graph-Laplacian CG winding solver (`SolverSConfig`, `solve`, `quantize_field`), synthetic constraint generation (`synthesize_constraints`), JSON label parsing (`parse_wrap_labels`), CPA agreement-coverage curves (`agreement_coverage_curve`), and 2-D/3-D winding-jump guards (`consistency_guard`).
  - [`unroll_skeleton/edge_classifier.py`](unroll_skeleton/edge_classifier.py), [`unroll_skeleton/surface_coherence.py`](unroll_skeleton/surface_coherence.py), & [`unroll_skeleton/winding_gradient_composite.py`](unroll_skeleton/winding_gradient_composite.py): 1-D scan-line intensity-valley crossing-edge detectors (`intensity_valley_edges`, `intensity_valley_edges_depth_weighted`, `parabolic_valley_refinement`), local `k`-NN oriented-point coherence (`normal_field_consistency`, `local_plane_flatness`, `opposing_normal_funnel_score`), and discrete winding-gradient path integration (`build_edge_lookup`, `generate_staircase_path`, `path_integrate`).
- **[`continuation/`](continuation) ([`continuation/README.md`](continuation/README.md)) — Normal-dyad column tracing, anisotropic harmonic gap bridging & chart continuation:**
  - [`continuation/finite_columns.py`](continuation/finite_columns.py) & [`continuation/physical_dyad.py`](continuation/physical_dyad.py): trilinear unoriented surface-normal dyad (`n ⊗ n`) interpolation with relative eigengap gating, sign-continuous normal transport (`orient_column_normal`), 160-step column tracing (`trace_column`, `admit_cube`), shifted row-cross-product eigenvector refinement (`refine_principal_axis`), and vectorized multi-seed stepping (`finite_dyad_scan`, `make_finite_dyad_scan`).
  - [`continuation/harmonic_gap.py`](continuation/harmonic_gap.py): structure-tensor normal extraction (`normal_axes`), anisotropic/isotropic/axis-permuted 7-point Laplacian stencils (`edge_weights`, `Stencil`), Jacobi-PCG defect-correction harmonic solver (`cpu_correction`, `solve`), linear area-quota reconstruction (`area_quotas`, `reconstruct`), and slice distance/occupancy metrics (`distances`, `occupancy`).
  - [`continuation/trace_continuation.py`](continuation/trace_continuation.py): regular `(H, W, 3)` surface trace chart indexing (`Grid`), vertical layer-stack ordering (`stack_at`, `neighbors`), inter-sheet gap stratification (`group`), and chart-connected distance-matched triplet sampling (`match_one`, `sample_cohort`).
- **[`geometry_qa/`](geometry_qa) ([`geometry_qa/README.md`](geometry_qa/README.md)) — Label-free surface QA, exact UV injectivity, BCPA scoring & relabel invariance:**
  - [`geometry_qa/non_crossing.py`](geometry_qa/non_crossing.py), [`geometry_qa/winding_integrality.py`](geometry_qa/winding_integrality.py), & [`geometry_qa/uv_injectivity.py`](geometry_qa/uv_injectivity.py): consecutive-surface non-crossing indicators (`non_crossing_inputs`), skipped-wrap cost-window indicators (`winding_integrality_inputs`), and exact rational (`fractions.Fraction` + Shewchuk error bound + Sutherland-Hodgman clipping) triangle-mesh UV injectivity audits (`uv_injectivity`).
  - [`geometry_qa/constraints.py`](geometry_qa/constraints.py), [`geometry_qa/bcpa.py`](geometry_qa/bcpa.py), [`geometry_qa/interval.py`](geometry_qa/interval.py), & [`geometry_qa/relabel_invariance.py`](geometry_qa/relabel_invariance.py): 3-D `REL`/`SAME` cube constraint building (`build_cube_constraints`, `line_box_distance`), paired-arm Balanced Constraint-Pair Agreement (`score_pair`, `quantize_half_even`), paired group-bootstrap confidence intervals (`leg_difference_interval`), and component-ID relabel invariance (`measure_relabel_invariance`).

Run the package coverage suite on synthetic fixtures:

```bash
python3 -m pytest --cov=unroll_skeleton --cov=continuation --cov=geometry_qa --cov-fail-under=95 tests/test_skeleton_continuation_qa.py
```

### Turn Placement and Sheet Identity

[`turn_placement/`](turn_placement) (`from turn_placement import ordered_turns, native_turns, sheet_numbers, sheet_identity`; see [`turn_placement/README.md`](turn_placement/README.md)) provides four pure-`numpy`/`scipy` packages for global spiral turn placement, orthogonal-fibre sheet numbering, and row-by-row sheet-identity verification without compiled solver dependencies:

- **[`turn_placement/ordered_turns.py`](turn_placement/ordered_turns.py) — Ordered multi-surface spiral turn placement & stack tracking:**
  - Exact multi-surface $s$-$t$ minimum-cut solver (`ordered_turns.solve`, cross-checked against dual-simplex HiGHS LP `ordered_turns.solve_lp` and exhaustive `ordered_turns.brute`) extending Li, Wu, Chen & Sonka (IEEE TPAMI 2006) with wrap-around spiral continuation (`follow`), structure-tensor lead tables (`ordered_turns.slopes`, `ordered_turns.leads`), coarse-to-fine tracking (`ordered_turns.track`), joint multi-depth stack placement (`ordered_turns.track_stack`), and turn-jump scoring (`ordered_turns.judge`, `ordered_turns.merges`, `ordered_turns.line_error`).
- **[`turn_placement/native_turns.py`](turn_placement/native_turns.py) — Winding cross-sections, seam verification, and banded turn solvers:**
  - Pure-NumPy 2D marching-squares plane slicing of 3D winding meshes (`native_turns.cut_winding`, `native_turns.curve`, `native_turns.coverage`, `native_turns.outward`), cross-curve CT profiling and dynamic-programming continuous bright-line tracking (`native_turns.profiles`, `native_turns.sheet_support`, `native_turns.further`, `native_turns.bright_line`), seam verification and spiral chaining (`native_turns.seam`, `native_turns.verdict`, `native_turns.join`, `native_turns.spiral`), and exact per-turn banded / multi-height stacked minimum-cut solvers (`native_turns.solve_banded`, `native_turns.solve_stacked`, `native_turns.track_joint`).
- **[`turn_placement/sheet_numbers.py`](turn_placement/sheet_numbers.py) — Global integer sheet numbering from orthogonal fibre bands:**
  - Surface-free 3D layer slope estimation and Neumann DCT Poisson carrier flattening (`sheet_numbers.slopes`, `sheet_numbers.height`, `sheet_numbers.carrier`, `sheet_numbers.flatten`), orthogonal papyrus fibre band segmentation and linking (`sheet_numbers.fibres`, `sheet_numbers.classes`, `sheet_numbers.Bands`), and exact discrete convex level-move integer optimization (`sheet_numbers.Terms`, `sheet_numbers.start`, `sheet_numbers.move`, `sheet_numbers.solve`, `sheet_numbers.price`).
- **[`turn_placement/sheet_identity.py`](turn_placement/sheet_identity.py) — Axial-fibre landmark ribbons, inner-face DP routing, and rim/gap auditing:**
  - Slice-preserving axial spline frames (`sheet_identity.frame_curve`, `sheet_identity.straighten_frame`) and 3D chart-normal resampling (`sheet_identity.chart_grid`, `sheet_identity.chart_normals`, `sheet_identity.straighten_chart`), bidirectional inner-face DP routing (`sheet_identity.follow_faces`, `sheet_identity.compose`), axial-fibre landmark ribbons and cross-boundary continuity tests (`sheet_identity.slices`, `sheet_identity.ribbon`, `sheet_identity.across`, `sheet_identity.Rule`, `sheet_identity.judge_identity`), dual-scan rim material classification with planted controls (`sheet_identity.gap_part`, `sheet_identity.planted`, `sheet_identity.gap_verdict`), and rim outer-surface continuation (`sheet_identity.rim_both`, `sheet_identity.rim_surfaces`, `sheet_identity.rim_kind`).

Minimal standalone verification on synthetic inputs:

```python
import numpy as np
from turn_placement import ordered_turns, native_turns

rng = np.random.default_rng(7)
cost = rng.normal(0.0, 1.0, size=(2, 1, 8, 6))
S, energy = ordered_turns.solve(cost, pairs=[(0, 1, 2, 6)], step=1, smooth=0.4, follow=[1, None])
print("ordered valid:", ordered_turns.check(S, [(0, 1, 2, 6)], step=1, follow=[1, None]), "shape:", S.shape)

band_cost = rng.normal(0.0, 1.0, size=(3, 8, 5))
base = np.repeat(np.array([[0], [4], [8]]), 8, axis=1)
S_b, _ = native_turns.solve_banded(band_cost, base=base, least=3, step=1, move=0.2)
print("banded valid:", native_turns.check_banded(S_b, least=3, step=1), "shape:", S_b.shape)
```

## How it works

**Cutting.** Each point of the first trace gets as witness the sheet and turn of the second trace that lies on it. Two neighbors on one traced sheet that have no witness in common mark a place where one of the traces changes layer. Everything within three points of a mark is taken out, what still hangs together is a sound part, and the parts grow back three points. Each trace also votes on which parts belong together, which is what bridges the cuts later.

**Joining.** Parts are linked where slabs overlap and where the votes agree. Links are tried from the strongest to the weakest. Two sheets become one only if the result can still be rolled papyrus: one turn lies at one place only, and a later turn lies further out. In a typical slab set more than half of the links are refused.

No point is moved. Every sheet stays where the tracer put it.

## Scope, Limits & Provenance

- **31 December trace provenance:** `37/37` primary traces and `12/37` exact secondary traces match SHA-256 (`5/5` PHerc. 1451 and `5/5` PHerc. 332 re-verified from raw traces to every decimal in [`results/four-scrolls.csv`](results/four-scrolls.csv), `2/22` PHerc. 1299, `0/5` PHerc. 1545). The original per-step tables are missing, so the full four-scroll benchmark cannot be rerun from this release alone.
- **You need a second trace,** which takes as long as the first, and a second picture. For many scrolls no gap field is published yet.
- **One change in 240 to 330 steps is left.** The cut can't see a mistake that both traces make.
- **Drift and wrapping film:** `6–10` voxel drift steps are excluded (`<5` pp relative change). Wrapping film can appear near scroll rims (`22/692` sheets across 7 scrolls).
- **The known pieces cover little:** 11 cm² on PHerc. 1299, 13 on 1451, 33 on 1545 and 8 on 332. They lie in 1,150 slices of 1451 and 2,900 of 1299. The numbers speak for those places.
- **Tested on five slabs** of 1451, 1545 and 332. On 1299 all slabs were traced and joined.
- **No comparison with a person's tracing** and none with the newest tracers. The comparison is with HerculeX's own trace.
- **No person has checked the sheets.** Programs did all the counting.

### When not to use this

- **Scrolls whose single trace already switches `< 0.6` times per 100 steps (e.g., `PHerc. 332`):** On `PHerc. 332` (`0.57` changes/100 baseline), two-trace cutting discards `16%` of traced area and lowers equal-area `N50` (`29.6 → 24.0 cm²`) while reducing layer changes by `46%` (short of halving). Use the single trace as-is or run `join.py` without `cut.py` (`joined only` reaches `40.1 cm²` `N50` at `0.56` changes/100).
- **Scrolls lacking a second independent prediction field:** Running `HerculeX` twice on the *same* prediction volume repeats the same layer slips and yields no real disagreement signal. When no independent second field (such as a lasagna inter-sheet gap volume alongside `m7`) is available, skip `cut.py` and use `join.py` alone or multi-sheet witness cutting (`sheet_recovery_v3.layers`).
- **Intersecting a 3rd trace:** Adding a third trace compounds false-positive cuts and discards `-18%` of papyrus area on `PHerc. 332` (`30,539 → 24,544 cm²` across 13 scrolls) without worthwhile accuracy gains. Use two independent traces, not three.

## Contributing & Support

- **Contribution guide & coverage gate:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local setup, Docker verification, and the `NUMBA_DISABLE_JIT=1` `>= 95%` statement coverage requirement ([`.coveragerc`](.coveragerc)). Open bug reports or pull requests on [`mh0pe/cut-and-rejoin`](https://github.com/mh0pe/cut-and-rejoin/issues).
- **Synthetic fixtures and data hygiene:** Use **synthetic fixtures only** in tests and examples. Never commit or post unpublished papyrus readings, sealed or restricted scroll coordinates (including `PHerc. 1447`), model weights, or raw `CC BY-NC 4.0` CT slices/images beyond the documented open-data sample extracts described in [`DATA.md`](DATA.md).

## Credit, Data & License

- **Code license:** MIT ([`LICENSE`](LICENSE)).
- **Tracer & related tools:** It reads the files of [HerculeX](https://github.com/adambetka2/HerculeX) by Adam Betka (MIT), which does the tracing, and holds none of its code. The author of HerculeX hasn't reviewed this. Related trace-repair and sheet tools include [OneSheet](https://github.com/praysimanjuntak/onesheet) by Pray Apostel, [layerslip](https://github.com/cwklurks/layerslip) by `cwklurks`, [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, [sheetvote](https://github.com/samvsnvsn/sheetvote) by `samvsnvsn`, `ROSSAAT`, and Papyrus Ridge by Waleed (`waleed2247`). We compared the four variants in this repository with the original slab-by-slab HerculeX trace.
- **Reference patches (`ATLAS-30K`, MIT):** The known pieces in [`known/`](known) are from [ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K) by Qualzz20 (MIT, [`known/LICENSE`](known/LICENSE)): every fourth position each way, and those of 1451 moved to the scan that the sheets were traced on.
- **Open data (`CC BY-NC 4.0`):** The sample traces and pictures are made from the Vesuvius Challenge's open data and keep its license, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); see [`DATA.md`](DATA.md).
  - Source: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. https://scrollprize.org/data
  - **EduceLab-Scrolls:** Stephen Parsons, C. Seth Parker, Christy Chapman, Mami Hayashida, and W. Brent Seales. 2023. *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri Using X-ray CT.* `arXiv:2304.02084`. https://arxiv.org/abs/2304.02084

## How it was made

AI agents wrote the code and ran the tests under my direction. No outside expert has checked it.
