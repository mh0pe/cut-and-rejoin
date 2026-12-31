"""Solver-free discrete winding-gradient path integration utilities.

Combines a per-edge crossing mask and signed jump target into a streamable
discrete winding-gradient composite that can be path-integrated along grid
edges to check path independence or validate global CG winding solves.

Pure NumPy. Zero accelerator or network dependencies.
"""

from __future__ import annotations

import numpy as np

__all__ = ["build_edge_lookup", "path_integrate", "generate_staircase_path"]


def build_edge_lookup(
    all_ia: np.ndarray, all_ib: np.ndarray
) -> dict[tuple[int, int], tuple[int, int]]:
    """Map sorted endpoint pairs `(min(a, b), max(a, b))` to `(edge_index, canonical_sign)`."""
    lookup: dict[tuple[int, int], tuple[int, int]] = {}
    ia_arr = np.asarray(all_ia, dtype=np.int64)
    ib_arr = np.asarray(all_ib, dtype=np.int64)
    if ia_arr.shape != ib_arr.shape:
        raise ValueError(
            f"all_ia shape {ia_arr.shape} != all_ib shape {ib_arr.shape}"
        )
    for idx in range(len(ia_arr)):
        a, b = int(ia_arr[idx]), int(ib_arr[idx])
        lo, hi = (a, b) if a < b else (b, a)
        sign = 1 if a < b else -1
        lookup[(lo, hi)] = (idx, sign)
    return lookup


def path_integrate(
    composite: np.ndarray,
    edge_lookup: dict[tuple[int, int], tuple[int, int]],
    path_nodes: list[int],
) -> float:
    """Sum `composite` along consecutive grid-adjacent flat voxel indices in `path_nodes`."""
    total = 0.0
    if len(path_nodes) < 2:
        return total
    comp_host = np.asarray(composite, dtype=np.float64)
    for i in range(len(path_nodes) - 1):
        a, b = int(path_nodes[i]), int(path_nodes[i + 1])
        lo, hi = (a, b) if a < b else (b, a)
        edge_idx, canonical_sign = edge_lookup[(lo, hi)]
        step_sign = canonical_sign if a < b else -canonical_sign
        total += step_sign * float(comp_host[edge_idx])
    return total


def generate_staircase_path(
    start: tuple[int, ...],
    end: tuple[int, ...],
    grid_shape: tuple[int, ...],
    axis_order: tuple[int, ...] | None = None,
) -> list[int]:
    """Generate an axis-aligned Manhattan unit-step path of flat C-order voxel indices."""
    ndim = len(grid_shape)
    if axis_order is None:
        axis_order = tuple(range(ndim))
    if sorted(axis_order) != list(range(ndim)):
        raise ValueError(
            f"axis_order {axis_order!r} must be a permutation of range({ndim})"
        )
    if len(start) != ndim or len(end) != ndim:
        raise ValueError(
            f"start {start!r} and end {end!r} must match len(grid_shape)={ndim}"
        )

    coord = [int(c) for c in start]
    path_coords = [tuple(coord)]
    for axis in axis_order:
        step = 1 if end[axis] >= coord[axis] else -1
        while coord[axis] != int(end[axis]):
            coord[axis] += step
            path_coords.append(tuple(coord))

    if ndim == 0:
        return [0 for _ in path_coords]
    coords = np.asarray(path_coords, dtype=np.int64)
    flat = np.ravel_multi_index(
        tuple(coords[:, k] for k in range(ndim)), tuple(grid_shape)
    )
    return [int(v) for v in flat]
