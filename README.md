# Fewer layer changes and larger sheets: cut where two traces disagree, then join

*Part of my [Vesuvius Challenge work log](https://github.com/mh0pe/vesuvius-worklog).*

A tracer follows papyrus sheets through a scroll scan. Now and then it slips from one layer to the next, and everything after that lies on the wrong turn. These programs find most of those places without anyone looking, cut there, and join the sound parts into larger sheets:

- **`cut.py`** compares two traces of the same slab, made from two different pictures of the papyrus. Where they disagree, one of them has slipped, so the sheet is cut there.
- **`join.py`** joins the parts of all slabs, and refuses every join that couldn't be rolled papyrus.
- **`to_tifxyz.py`** writes the sheets as tifxyz meshes for VC3D and the ink programs.

They work on traces of [HerculeX](https://github.com/adambetka2/HerculeX) (`unroll-trace --save-graph`), read no scan and need no graphics card. The optional native kernel shares `vesuvius_spatial_core.h` with [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators), `scans.py` delegates to `vesuvius_core` when installed (with standalone fallback), and `sheet_recovery_v3/` provides standalone v3 recovery helpers.

![One place in PHerc. 1451](pictures/PHerc1451-z12966.jpg)

*One place in PHerc. 1451, 1.4 mm wide. Left: a single sheet of the trace changes from one layer to the next. Right: the same place after cutting and joining. The points are the traced sheets where they cross this slice.*

## Results

Four scrolls, tested on independent pieces of papyrus ([ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K)) with the raw scan as judge. All four rows of a scroll start from the same trace and are compared **at the same area**, because cutting alone always looks better when it simply throws papyrus away. HerculeX was run slab by slab, so its own sheets end where a slab ends. "Joined only" shows what joining does by itself. The area is that of the sheets. Layer changes are counted where known pieces lie, which is a small part of it (see Limits).

| Scroll | Area compared, cm2 | | Layer changes in 100 steps of 40 voxels (.4 mm) | Half of the area lies in sheets of at least, cm2 |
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

### Wider two-trace corpus (`results/multi_scroll.csv`)

![Wider two-trace corpus](results/wider-scrolls.png)

Across 23 unsealed scrolls (`whole-sheets-20261224`), traced output totals `36,194 cm²` (`32,136 cm²` across 14 two-trace scrolls):

- **PHerc. 800:** `709` sheets, `5,865 cm²`, largest sheet `137 cm²`.
- **PHerc. 125:** `670` sheets, `3,716 cm²`, `0.47` changes/100 on `1,626,916` steps vs `0.78` (1-trace), `2.6×` area.
- **PHerc. 191:** `417` sheets, `2,019 cm²`, `0.41` vs `0.67`, `3.4×` area.
- **PHerc. 358:** `378` sheets, `1,942 cm²`, `0.26` vs `0.53`, `3.8×` area.
- **PHerc. 813:** `329` sheets, `1,917 cm²`, `0.21` changes/100.
- **PHerc. 826:** `354` sheets, `1,824 cm²`, `0.45` changes/100.
- **PHerc. 1218:** `271` sheets, `1,262 cm²`, `0.42` changes/100.
- **PHerc. 257:** `0.59` changes/100 (fails the `≤ 0.50` target).
- **Public uncut baseline:** 11 public uncut whole-scroll HerculeX m7 sets (`broekzak/herculex_sheets`, `≥ 100k` steps) measure `0.66–3.06` changes/100 (`0/11 ≤ 0.50`).
- **Negative ablation (3rd trace):** adding a 3rd trace discards extra area (`-18%` on PHerc. 332; `30,539 → 24,544 cm²` across 13 scrolls).

Downstream **Sheet Recovery v3** on the unsealed cohort produces `752` multi-piece sheets / `10,160 cm²` across 26 scrolls (`2,057 s → 533.6 s` = `3.85×` cold / `293.4 s` = `7.01×` warm on 64 Turin cores).

The settings were chosen on PHerc. 814 alone, and the marks and slabs were written down in our dated notes before anything was counted. `results/four-scrolls.csv`, `results/multi_scroll.csv`, and `results/sample_runtime.csv` hold every number; `python3 results/charts.py` regenerates both figures.

## Use it

```
pip install -r requirements.txt
```

**A first run on a CPU.** `sample/` has two traces of a small part of PHerc. 332 (`z = 5680..6032`):

```
for u in unit_z05680_05952 unit_z05760_06032; do
  python3 cut.py sample/first/$u.npz sample/second/$u.npz out --roll rolls.json --scroll PHerc0332
done
python3 join.py out/sheets.npz out/unit_*.npz --roll rolls.json --scroll PHerc0332
python3 to_tifxyz.py out/sheets.npz out/meshes --roll rolls.json --scroll PHerc0332 --least-cm2 0.5
```

`join.py` should end with `128 sheets, 37 cm2`, and `to_tifxyz.py` with `29 meshes, 18 cm2`. This only shows that it runs: 332 is the scroll where cutting doesn't pay.

**On your own scroll:**

1. Trace every slab twice with HerculeX, with `--save-graph`, from two different pictures of the papyrus. We used the public sheet prediction (m7) for the first trace and the gaps between sheets from the public lasagna field for the second. Two runs on the same picture repeat the same mistakes and don't help. Slabs must overlap (ours: 768 slices, one every 576) and be named `unit_z<first>_<last>`.
2. Describe the scroll in a file like `rolls.json`: the middle line of the roll that the tracer was given (z, y, x), its `--curl`, and the voxel size.
3. `cut.py` for every slab (one to three minutes on four to eight cores), `join.py` once for the scroll (10 to 34 seconds for the scrolls above), then `to_tifxyz.py`. If the second trace was made with the opposite `--curl`, add `--mirrored`.

**Count layer changes yourself:** `count_jumps.py` compares sets of sheets on known pieces, with the raw scan from the public store as judge. `known/` has the pieces of the four scrolls. Note that `sample/` (`z = 5680..6032`) does **not** overlap `known/PHerc0332.npz`; `count_jumps.py` now exits cleanly with a message when there is zero overlap.

```
python3 join.py trace.npz first/unit_z* --unjoined --roll rolls.json --scroll PHerc1451
python3 count_jumps.py trace.npz sheets.npz --roll rolls.json --scroll PHerc1451 --known known/PHerc1451.npz
```

## Optional native neighbor lookup

The CPU kernels from the Verda work are available for `cut.py` and `join.py`. They use the same eight-voxel cells and nearest-point rules as the Numba version. Include `-fopenmp` to enable multi-threaded lookup, and set `OMP_WAIT_POLICY=PASSIVE` when running alongside other multi-process workloads.

```sh
cc -std=c99 -O3 -ffp-contract=off -fopenmp -fPIC -shared native_neighbors.c -o libnative_neighbors.so
OMP_WAIT_POLICY=PASSIVE python3 cut.py sample/first/unit_z05680_05952.npz sample/second/unit_z05680_05952.npz out --roll rolls.json --scroll PHerc0332
```

The tools fall back to Numba when `libnative_neighbors.so` is absent. Numba still runs the other stages, including the sheet-order checks. Recorded 4-vCPU timings on `sample/` ([`results/sample_runtime.csv`](results/sample_runtime.csv)):

| Backend | Full `sample/` pipeline | `unit_z05680_05952` `cut.py` | Isolated `cells + sort + nearest` | Output parity |
|---|---:|---:|---:|---|
| Numba cold JIT | 68.850 s | 43 s | 3,514.1 ms | baseline (`128` sheets / `37 cm²`, `29` meshes / `18 cm²`) |
| Numba warm JIT | 32.547 s | — | 487.0 ms | `121/121` data & mesh files byte-identical |
| Native OpenMP (`-fopenmp`) | 31.279 s | 8 s | 507.3 ms (`6.93×` vs cold JIT) | `121/121` data & mesh files byte-identical (only JSON elapsed seconds differ) |

The native lookup also matched more than 1.4 million reference queries on the two PHerc. 332 sample slabs.

## How it works

**Cutting.** Each point of the first trace gets as witness the sheet and turn of the second trace that lies on it. Two neighbors on one traced sheet that have no witness in common mark a place where one of the traces changes layer. Everything within three points of a mark is taken out, what still hangs together is a sound part, and the parts grow back three points. Each trace also votes on which parts belong together, which is what bridges the cuts later.

**Joining.** Parts are linked where slabs overlap and where the votes agree. Links are tried from the strongest to the weakest. Two sheets become one only if the result can still be rolled papyrus: one turn lies at one place only, and a later turn lies further out. In a typical slab set more than half of the links are refused.

No point is moved. Every sheet stays where the tracer put it.

## Limits & provenance

- **31 December trace provenance:** `37/37` primary traces and `12/37` exact secondary traces match SHA-256 (`5/5` PHerc. 1451 and `5/5` PHerc. 332 re-verified from raw traces to every decimal in `results/four-scrolls.csv`, `2/22` PHerc. 1299, `0/5` PHerc. 1545). The original per-step tables are missing, so the full four-scroll benchmark cannot be rerun from this release alone.
- **You need a second trace,** which takes as long as the first, and a second picture. For many scrolls no gap field is published yet.
- **One change in 240 to 330 steps is left.** The cut can't see a mistake that both traces make.
- **Drift and wrapping film:** `6–10` voxel drift steps are excluded (`<5` pp relative change). Wrapping film can appear near scroll rims (`22/692` sheets across 7 scrolls).
- **The known pieces cover little:** 11 cm2 on PHerc. 1299, 13 on 1451, 33 on 1545 and 8 on 332. They lie in 1,150 slices of 1451 and 2,900 of 1299. The numbers speak for those places.
- **Tested on five slabs** of 1451, 1545 and 332. On 1299 all slabs were traced and joined.
- **No comparison with a person's tracing** and none with the newest tracers. The comparison is with HerculeX's own trace.
- **No person has checked the sheets.** Programs did all the counting.

## Credit and license

The code is under the MIT license (`LICENSE`). It reads the files of HerculeX by Adam Betka (MIT), which does the tracing, and holds none of its code. The author of HerculeX hasn't reviewed this. Related trace-repair and sheet tools include [OneSheet](https://github.com/praysimanjuntak/onesheet) by Pray Apostel, [layerslip](https://github.com/cwklurks/layerslip) by `cwklurks`, [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, [sheetvote](https://github.com/samvsnvsn/sheetvote) by `samvsnvsn`, `ROSSAAT`, and Papyrus Ridge by Waleed (`waleed2247`). We compared the four variants in this repository with the original slab-by-slab HerculeX trace. The known pieces in `known/` are from ATLAS-30K by Qualzz20 (MIT, `known/LICENSE`): every fourth position each way, and those of 1451 moved to the scan that the sheets were traced on. The sample traces and pictures are made from the Vesuvius Challenge's open data and keep its license, CC BY-NC 4.0, see `DATA.md`.

## How it was made

AI agents wrote the code and ran the tests under my direction. No outside expert has checked it.
