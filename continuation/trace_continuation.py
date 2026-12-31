"""Chart-connected trace continuation and distance-matched neighbor alternative sampling.

Samples bounded, distance-matched, chart-connected cross-sheet and same-sheet
continuation triplets from regular `(H, W, 3)` 3-D surface trace grids,
stratified by local inter-sheet gap (`fused`, `touching`, `apart`, `mixed`).

Pure NumPy + SciPy (`cKDTree`). Zero external dataset or catalog dependencies.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

CAP: dict[str, int] = {"touching": 4, "apart": 2, "fused": 2, "mixed": 2}
DEFAULT_REFERENCE_PITCH = 7.91

__all__ = [
    "CAP",
    "DEFAULT_REFERENCE_PITCH",
    "Grid",
    "group",
    "match_one",
    "neighbors",
    "sample_cohort",
    "stack_at",
]


class Grid:
    """Regular 2-D surface trace chart `(H, W, 3)` with interior normal & connectivity queries."""

    def __init__(
        self,
        grid_or_path: np.ndarray | str | Path,
        pitch: float = DEFAULT_REFERENCE_PITCH,
        shape: tuple[int, int, int] | None = None,
        *,
        reference_pitch: float = DEFAULT_REFERENCE_PITCH,
        stride: tuple[int, int] | None = None,
    ) -> None:
        if isinstance(grid_or_path, (str, Path)):
            native = np.load(Path(grid_or_path))
        else:
            native = np.asarray(grid_or_path)
        if native.ndim != 3 or native.shape[2] != 3:
            raise ValueError(
                f"Expected a (H, W, 3) surface coordinate grid, got shape {native.shape}"
            )
        if pitch <= 0.0 or reference_pitch <= 0.0:
            raise ValueError("pitch and reference_pitch must be positive")

        if stride is None:
            st = (max(1, round(38.88 / pitch)), max(1, round(6.48 / pitch)))
        else:
            st = (int(stride[0]), int(stride[1]))
            if st[0] < 1 or st[1] < 1:
                raise ValueError(f"stride components must be >= 1, got {st}")

        scale = float(pitch) / float(reference_pitch)
        self.x = np.asarray(native[:: st[0], :: st[1]], dtype=np.float32) * scale
        ok = np.isfinite(self.x).all(-1) & (self.x >= 0.0).all(-1)
        if shape is not None:
            bounds = np.asarray(shape[::-1], dtype=np.float64) * scale
            ok &= (self.x < bounds).all(-1)
        self.ok = ok

        interior = np.zeros(ok.shape, dtype=bool)
        if ok.shape[0] >= 3 and ok.shape[1] >= 3:
            interior[1:-1, 1:-1] = (
                ok[1:-1, 1:-1]
                & ok[:-2, 1:-1]
                & ok[2:, 1:-1]
                & ok[1:-1, :-2]
                & ok[1:-1, 2:]
            )
        self.rc = np.argwhere(interior)
        self.p = self.x[interior]
        self.tree = cKDTree(self.p) if len(self.p) > 0 else None
        self.horizontal = cKDTree(self.p[:, [0, 2]]) if len(self.p) > 0 else None

    def normal(self, idx: int) -> np.ndarray:
        """Unit surface normal at interior index `idx` via central chart differences."""
        i, j = self.rc[idx]
        n = np.cross(
            self.x[i + 1, j].astype(np.float64) - self.x[i - 1, j].astype(np.float64),
            self.x[i, j + 1].astype(np.float64) - self.x[i, j - 1].astype(np.float64),
        )
        return n / max(float(np.linalg.norm(n)), 1e-12)

    def connected(self, first: int, last: int, span: float) -> bool:
        """Check whether either Manhattan chart route between `first` and `last` stays continuous."""
        i, j = (int(v) for v in self.rc[first])
        k, l = (int(v) for v in self.rc[last])

        def axis_range(a: int, b: int) -> np.ndarray:
            step = 1 if a <= b else -1
            return np.arange(a, b + step, step)

        yy = axis_range(i, k)
        xx = axis_range(j, l)
        routes = (
            (
                np.r_[yy, np.full(len(xx) - 1, k)],
                np.r_[np.full(len(yy), j), xx[1:]],
            ),
            (
                np.r_[np.full(len(xx), i), yy[1:]],
                np.r_[xx, np.full(len(yy) - 1, l)],
            ),
        )
        for rr, cc in routes:
            if not self.ok[rr, cc].all():
                continue
            steps = np.linalg.norm(
                np.diff(self.x[rr, cc].astype(np.float64), axis=0), axis=1
            )
            if len(steps) and steps.max() <= 9.0 and steps.sum() <= 2.0 * span + 3.0:
                return True
        return False


def stack_at(
    point: np.ndarray, grids: Mapping[str, Grid]
) -> list[tuple[float, str, int]]:
    """Order all charts intersecting `(x, z)` within 3 voxels of `point` by ascending `y`."""
    pt = np.asarray(point, dtype=np.float64)
    found: list[tuple[float, str, int]] = []
    for name, grid in grids.items():
        if grid.horizontal is None:
            continue
        d, i = grid.horizontal.query(pt[[0, 2]], distance_upper_bound=3.0)
        if np.isfinite(d):
            found.append((float(grid.p[i, 1]), name, int(i)))
    return sorted(found)


def neighbors(
    stack: list[tuple[float, str, int]], lower: str
) -> tuple[tuple[float, str, int], tuple[float, str, int]] | None:
    """Return `(lower_entry, upper_entry)` when `lower` and its next layer are cleanly separated."""
    i = next((idx for idx, t in enumerate(stack) if t[1] == lower), None)
    if i is None or i + 1 == len(stack):
        return None
    a, b = stack[i : i + 2]
    if (
        b[0] - a[0] <= 0.25
        or (i > 0 and a[0] - stack[i - 1][0] <= 0.25)
        or (i + 2 < len(stack) and stack[i + 2][0] - b[0] <= 0.25)
    ):
        return None
    return a, b


def group(x: float, y: float) -> str | None:
    """Classify endpoint gap pair `(x, y)` into `fused`, `touching`, `apart`, `mixed`, or `None`."""
    lo, hi = min(float(x), float(y)), max(float(x), float(y))
    if hi > 16.0:
        return None
    if hi < 3.0:
        return "fused"
    if lo >= 3.0 and hi <= 8.0:
        return "touching"
    if lo > 8.0:
        return "apart"
    return "mixed"


def match_one(
    lower: str,
    idx: int,
    grids: Mapping[str, Grid],
    rng: np.random.Generator,
    counts: Counter,
    *,
    caps: Mapping[str, int] = CAP,
) -> dict[str, Any] | None:
    """Attempt to sample one distance-matched, chart-connected continuation triplet at `(lower, idx)`."""
    agrid = grids[lower]
    if agrid.tree is None or idx < 0 or idx >= len(agrid.p):
        return None
    a = agrid.p[idx].astype(np.float64)
    adjacent = neighbors(stack_at(a, grids), lower)
    if adjacent is None:
        return None
    _, (_, upper, j) = adjacent
    bgrid = grids[upper]
    if bgrid.tree is None:
        return None
    gap_a = float(np.linalg.norm(a - bgrid.p[j].astype(np.float64)))
    if gap_a > 16.0:
        return None
    candidates = np.array(bgrid.tree.query_ball_point(a, 24.0), dtype=int)
    if not len(candidates):
        return None
    dist = np.linalg.norm(bgrid.p[candidates].astype(np.float64) - a, axis=1)
    allowed = candidates[dist >= 16.0]
    if not len(allowed):
        return None

    bidx = int(rng.choice(allowed))
    b = bgrid.p[bidx].astype(np.float64)
    again = neighbors(stack_at(b, grids), lower)
    if again is None or again[1][1] != upper:
        return None
    gap_b = float(
        np.linalg.norm(b - agrid.p[again[0][2]].astype(np.float64))
    )
    stratum = group(gap_a, gap_b)
    if stratum is None or counts[(lower, upper, stratum)] >= caps[stratum]:
        return None

    length = float(np.linalg.norm(b - a))
    span_b = max(length, float(np.linalg.norm(b - bgrid.p[j].astype(np.float64))))
    if not bgrid.connected(j, bidx, span_b):
        return None

    possible = np.array(agrid.tree.query_ball_point(a, length + 1.0), dtype=int)
    if not len(possible):
        return None
    dist_a = np.linalg.norm(agrid.p[possible].astype(np.float64) - a, axis=1)
    possible = possible[np.abs(dist_a - length) <= 1.0]
    if not len(possible):
        return None

    other = int(rng.choice(possible))
    span_a = float(np.linalg.norm(agrid.p[other].astype(np.float64) - a))
    if not agrid.connected(idx, other, span_a):
        return None

    norms = np.asarray(
        [agrid.normal(idx), agrid.normal(other), bgrid.normal(bidx)],
        dtype=np.float64,
    )
    if float(np.min(np.linalg.norm(norms, axis=1))) < 0.999:
        return None

    return {
        "pair": f"{lower}-{upper}",
        "stratum": stratum,
        "gaps": [gap_a, gap_b],
        "rc": [
            agrid.rc[idx].tolist(),
            agrid.rc[other].tolist(),
            bgrid.rc[bidx].tolist(),
        ],
        "xyz": [
            a.tolist(),
            agrid.p[other].astype(np.float64).tolist(),
            b.tolist(),
        ],
        "trace_normals": norms.tolist(),
    }


def sample_cohort(
    grids: Mapping[str, Grid],
    *,
    seed: int = 20261203,
    max_inspect: int = 3000,
    min_anchor_spacing: float = 48.0,
    caps: Mapping[str, int] = CAP,
) -> dict[str, Any]:
    """Sample a spatially separated, stratum-capped continuation cohort across `grids`."""
    rng = np.random.default_rng(seed)
    accepted: list[dict[str, Any]] = []
    counts: Counter = Counter()
    inspected: dict[str, int] = {}

    for lower, g in grids.items():
        used: list[np.ndarray] = []
        count = 0
        for idx in rng.permutation(len(g.p))[:max_inspect]:
            count += 1
            anchor = g.p[int(idx)].astype(np.float64)
            if used and float(
                np.min(np.linalg.norm(np.asarray(used) - anchor, axis=1))
            ) < float(min_anchor_spacing):
                continue
            row = match_one(lower, int(idx), grids, rng, counts, caps=caps)
            if row is not None:
                accepted.append(row)
                used.append(anchor)
                up = row["pair"].split("-", 1)[1]
                counts[(lower, up, row["stratum"])] += 1
        inspected[lower] = count

    return {
        "seed": seed,
        "inspected": inspected,
        "site_count": len(accepted),
        "sites": accepted,
        "stratum_counts": dict(Counter(r["stratum"] for r in accepted)),
    }
