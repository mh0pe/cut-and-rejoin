"""Solver S: deterministic, seeded, content-addressed winding-field solver.

Assembles a weighted voxel-grid graph Laplacian combining smoothness edges and
evidence-marked sheet-crossing edges whose jump targets come from a truncated
Generalized Winding Number (GWN) dipole field, solves the anchored linear
system with Jacobi-preconditioned conjugate gradients, quantizes via
half-to-even rounding, and constructs a three-part abstention mask `M`:
  (a) CG non-convergence (`abstain_on_cg_failure`),
  (b) distance from oriented evidence points (`abstain_by_distance`),
  (c) proximity to half-integer quantization boundaries (`abstain_by_ambiguity`).

Pure NumPy + SciPy (`cKDTree`, `scipy.sparse`, `scipy.ndimage`).
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import math
from dataclasses import dataclass, fields

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags, eye as speye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from unroll_skeleton.contract import SolverIdentity, UnrollOutput

CROSS_RADIUS = 2.2
ALPHA0 = 1.0
BETA0 = 80.0
LAMBDA_REG = 1e-5
ANCHOR_WEIGHT = 1e4
CG_RTOL = 1e-6
CG_MAXITER = 1000
GWN_VOXEL_CHUNK = 16384

__all__ = [
    "ALPHA0",
    "ANCHOR_WEIGHT",
    "BETA0",
    "CG_MAXITER",
    "CG_RTOL",
    "CROSS_RADIUS",
    "GWN_VOXEL_CHUNK",
    "LAMBDA_REG",
    "SolverSConfig",
    "build_axis_edges",
    "connected_instances",
    "extract_oriented_points",
    "gwn_field",
    "identity",
    "non_crossing_violations",
    "quantize_field",
    "run_pipeline",
    "run_pipeline_chunked",
    "solve",
]

_KERNEL_CITATIONS = (
    "unroll_skeleton.solver_s:run_pipeline",
    "unroll_skeleton.solver_s:quantize_field",
)


def quantize_field(w: np.ndarray) -> np.ndarray:
    """Half-to-even integer winding quantization (`np.rint` -> `int64`)."""
    return np.rint(np.asarray(w, dtype=np.float64)).astype(np.int64)


def build_axis_edges(
    grid_shape: tuple[int, ...], axis: int, periodic: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(ia, ib, ca, cb, is_wrap)` along `axis` in C-order."""
    ndim = len(grid_shape)
    size = int(grid_shape[axis])
    if size < 2:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_c = np.zeros((0, ndim), dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        return empty_i, empty_i.copy(), empty_c, empty_c.copy(), empty_b

    axes_ranges = [
        np.arange(size - 1, dtype=np.int64)
        if a == axis
        else np.arange(grid_shape[a], dtype=np.int64)
        for a in range(ndim)
    ]
    grids = np.meshgrid(*axes_ranges, indexing="ij")
    ca_int = np.stack([g.ravel() for g in grids], axis=-1)
    cb_int = ca_int.copy()
    cb_int[:, axis] += 1

    ia_int = np.ravel_multi_index(
        tuple(ca_int[:, k] for k in range(ndim)), grid_shape
    ).astype(np.int64)
    ib_int = np.ravel_multi_index(
        tuple(cb_int[:, k] for k in range(ndim)), grid_shape
    ).astype(np.int64)
    ca_f = ca_int.astype(np.float64)
    cb_f = cb_int.astype(np.float64)
    wrap_flags = np.zeros(len(ia_int), dtype=bool)

    if periodic:
        wrap_ranges = [
            np.array([size - 1], dtype=np.int64)
            if a == axis
            else np.arange(grid_shape[a], dtype=np.int64)
            for a in range(ndim)
        ]
        w_grids = np.meshgrid(*wrap_ranges, indexing="ij")
        ca_w_int = np.stack([g.ravel() for g in w_grids], axis=-1)
        cb_w_idx = ca_w_int.copy()
        cb_w_idx[:, axis] = 0
        ia_w = np.ravel_multi_index(
            tuple(ca_w_int[:, k] for k in range(ndim)), grid_shape
        ).astype(np.int64)
        ib_w = np.ravel_multi_index(
            tuple(cb_w_idx[:, k] for k in range(ndim)), grid_shape
        ).astype(np.int64)
        ca_w_f = ca_w_int.astype(np.float64)
        cb_w_f = ca_w_f.copy()
        cb_w_f[:, axis] = float(size)

        ia_int = np.concatenate([ia_int, ia_w])
        ib_int = np.concatenate([ib_int, ib_w])
        ca_f = np.concatenate([ca_f, ca_w_f], axis=0)
        cb_f = np.concatenate([cb_f, cb_w_f], axis=0)
        wrap_flags = np.concatenate(
            [wrap_flags, np.ones(len(ia_w), dtype=bool)]
        )

    return ia_int, ib_int, ca_f, cb_f, wrap_flags


def _periodic_ghost_points(
    points: np.ndarray,
    normals: np.ndarray,
    confidence: np.ndarray,
    area_weight: np.ndarray,
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    aw = np.asarray(area_weight, dtype=np.float64)
    if len(pts) == 0 or not periodic_axes:
        return pts, nrm, conf, aw

    ndim = len(grid_shape)
    shift_options = [
        (-1, 0, 1) if ax in periodic_axes else (0,) for ax in range(ndim)
    ]
    span = np.asarray(grid_shape, dtype=np.float64)
    all_pts, all_nrm, all_conf, all_aw = [], [], [], []
    for shifts in itertools.product(*shift_options):
        offset = np.asarray(shifts, dtype=np.float64) * span
        all_pts.append(pts + offset)
        all_nrm.append(nrm)
        all_conf.append(conf)
        all_aw.append(aw)
    return (
        np.concatenate(all_pts, axis=0),
        np.concatenate(all_nrm, axis=0),
        np.concatenate(all_conf, axis=0),
        np.concatenate(all_aw, axis=0),
    )


def extract_oriented_points(
    volume: np.ndarray,
    periodic_axes: tuple[int, ...] = (),
    embed_points: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract oriented sheet-ridge evidence `(points, normals, confidence, area_weight)`."""
    vol = np.asarray(volume, dtype=np.float64)
    ndim = vol.ndim
    v_min = float(np.min(vol)) if vol.size else 0.0
    v_max = float(np.max(vol)) if vol.size else 0.0
    if vol.size == 0 or v_max - v_min <= 1e-12:
        empty_p = np.zeros((0, ndim), dtype=np.float64)
        empty_1 = np.zeros(0, dtype=np.float64)
        return empty_p, empty_p.copy(), empty_1, empty_1.copy()

    modes = tuple(
        "wrap" if ax in periodic_axes else "nearest" for ax in range(ndim)
    )
    smooth = gaussian_filter(vol, sigma=0.8, mode=modes)

    grads = []
    peak_any = np.zeros(vol.shape, dtype=bool)
    for ax in range(ndim):
        if vol.shape[ax] < 3:
            grads.append(np.zeros_like(smooth))
            continue
        if ax in periodic_axes:
            prev_v = np.roll(smooth, 1, axis=ax)
            next_v = np.roll(smooth, -1, axis=ax)
        else:
            pad_width = [(1, 1) if i == ax else (0, 0) for i in range(ndim)]
            padded = np.pad(smooth, pad_width, mode="edge")
            sl_prev = [slice(None)] * ndim
            sl_next = [slice(None)] * ndim
            sl_prev[ax] = slice(0, vol.shape[ax])
            sl_next[ax] = slice(2, vol.shape[ax] + 2)
            prev_v = padded[tuple(sl_prev)]
            next_v = padded[tuple(sl_next)]
        grads.append(0.5 * (next_v - prev_v))
        is_ridge = (smooth >= prev_v) & (smooth >= next_v) & (
            (smooth > prev_v) | (smooth > next_v)
        )
        peak_any |= is_ridge

    threshold = float(np.mean(smooth))
    mask = peak_any & (smooth > threshold)
    idx = np.argwhere(mask)
    if len(idx) == 0:
        empty_p = np.zeros((0, ndim), dtype=np.float64)
        empty_1 = np.zeros(0, dtype=np.float64)
        return empty_p, empty_p.copy(), empty_1, empty_1.copy()

    tensor = np.empty(vol.shape + (ndim, ndim), dtype=np.float64)
    for a in range(ndim):
        for b in range(a, ndim):
            prod = gaussian_filter(grads[a] * grads[b], sigma=1.5, mode=modes)
            tensor[..., a, b] = prod
            tensor[..., b, a] = prod

    local_tensors = tensor[mask]
    _evals, evecs = np.linalg.eigh(local_tensors)
    raw_normals = evecs[:, :, -1]

    pts = idx.astype(np.float64)
    center = 0.5 * (np.asarray(vol.shape, dtype=np.float64) - 1.0)
    radial = pts - center[None, :]
    dots = np.sum(raw_normals * radial, axis=1)
    dom_idx = np.argmax(np.abs(raw_normals), axis=1)
    dom_val = raw_normals[np.arange(len(raw_normals)), dom_idx]
    flip = np.where(np.abs(dots) > 1e-6, dots < 0.0, dom_val < 0.0)
    normals = np.where(flip[:, None], -raw_normals, raw_normals)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(norms > 0.0, norms, 1.0)

    if embed_points is not None:
        emb = np.asarray(embed_points, dtype=np.float64).reshape(
            vol.shape + (-1,)
        )
        pts = emb[mask]

    conf = np.clip((smooth[mask] - v_min) / (v_max - v_min), 0.05, 1.0)
    area_weight = np.ones(len(pts), dtype=np.float64)
    return pts, normals, conf.astype(np.float64), area_weight


def gwn_field(
    points: np.ndarray,
    normals: np.ndarray,
    area_weight: np.ndarray,
    grid_shape: tuple[int, ...],
    truncation_radius: float,
    periodic_axes: tuple[int, ...] = (),
    embed_points: np.ndarray | None = None,
    embed_normals: np.ndarray | None = None,
    voxel_chunk: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the truncated Generalized Winding Number dipole field over `grid_shape`."""
    ndim = len(grid_shape)
    grids = np.meshgrid(
        *[np.arange(s, dtype=np.float64) for s in grid_shape], indexing="ij"
    )
    coords = np.stack([g.ravel() for g in grids], axis=-1)
    n_voxels = coords.shape[0]

    pts = np.asarray(points, dtype=np.float64)
    nrm = np.asarray(
        embed_normals if embed_normals is not None else normals,
        dtype=np.float64,
    )
    aw = np.asarray(area_weight, dtype=np.float64)

    if embed_points is not None:
        query_coords = np.asarray(embed_points, dtype=np.float64).reshape(
            n_voxels, -1
        )
        src_pts, src_nrm, src_aw = pts, nrm, aw
    else:
        query_coords = coords
        dummy_conf = np.ones(len(pts), dtype=np.float64)
        src_pts, src_nrm, _, src_aw = _periodic_ghost_points(
            pts, nrm, dummy_conf, aw, grid_shape, periodic_axes
        )

    out = np.zeros(n_voxels, dtype=np.float64)
    if len(src_pts) == 0 or n_voxels == 0:
        return out.reshape(grid_shape), coords

    dim = query_coords.shape[1]
    sphere_area = (
        2.0 * (math.pi ** (0.5 * dim)) / math.gamma(0.5 * dim)
    )
    inv_area = 1.0 / sphere_area

    tree = cKDTree(src_pts)
    chunk = n_voxels if voxel_chunk is None else max(1, int(voxel_chunk))

    for start in range(0, n_voxels, chunk):
        stop = min(n_voxels, start + chunk)
        q_slice = query_coords[start:stop]
        nbr_lists = tree.query_ball_point(q_slice, r=float(truncation_radius))
        counts = np.array([len(m) for m in nbr_lists], dtype=np.int64)
        total_pairs = int(counts.sum())
        if total_pairs == 0:
            continue
        vox_local = np.repeat(np.arange(stop - start, dtype=np.int64), counts)
        pt_idx = np.fromiter(
            itertools.chain.from_iterable(nbr_lists),
            dtype=np.int64,
            count=total_pairs,
        )
        diff = src_pts[pt_idx] - q_slice[vox_local]
        dist_sq = np.sum(diff * diff, axis=1)
        valid = dist_sq > 1e-24
        if not np.any(valid):
            continue
        vox_v = vox_local[valid]
        pt_v = pt_idx[valid]
        diff_v = diff[valid]
        dist_v = np.sqrt(dist_sq[valid])
        denom = dist_v**dim
        numer = np.sum(diff_v * src_nrm[pt_v], axis=1) * src_aw[pt_v]
        contrib = inv_area * (numer / denom)
        chunk_acc = np.zeros(stop - start, dtype=np.float64)
        np.add.at(chunk_acc, vox_v, contrib)
        out[start:stop] = chunk_acc

    return out.reshape(grid_shape), coords


def _host_kdtree_build(points: np.ndarray) -> cKDTree:
    return cKDTree(np.asarray(points, dtype=np.float64))


def _host_kdtree_query_ball_point(
    tree: cKDTree, query_points: np.ndarray, radius: float
) -> list[list[int]]:
    res = tree.query_ball_point(
        np.asarray(query_points, dtype=np.float64), r=float(radius)
    )
    return list(res)


def _solve_sparse_cg(
    system, b: np.ndarray, *, rtol: float = CG_RTOL, maxiter: int = CG_MAXITER
) -> tuple[np.ndarray, int]:
    diag = np.asarray(system.diagonal(), dtype=np.float64)
    inv_diag = 1.0 / np.where(np.abs(diag) > 1e-30, diag, 1.0)
    precond = diags(inv_diag, format="csr")
    solved, info = cg(system, b, M=precond, rtol=rtol, atol=0.0, maxiter=maxiter)
    return np.asarray(solved, dtype=np.float64), int(info)


def _cg_converged_from_residual(relative_residual: float, rtol: float) -> bool:
    return bool(
        np.isfinite(relative_residual) and relative_residual <= 10.0 * rtol
    )


def non_crossing_violations(
    rounded_flat: np.ndarray,
    edges: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> int:
    """Count smoothness (non-crossing) edges across which the quantized winding jumps."""
    rf = np.asarray(rounded_flat, dtype=np.int64)
    total = 0
    for ia, ib, has_cross in edges:
        ia_arr = np.asarray(ia, dtype=np.int64)
        ib_arr = np.asarray(ib, dtype=np.int64)
        hc_arr = np.asarray(has_cross, dtype=bool)
        total += int(np.count_nonzero((~hc_arr) & (rf[ia_arr] != rf[ib_arr])))
    return total


def connected_instances(
    rounded: np.ndarray,
    edges: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    periodic_axes: tuple[int, ...] = (),
) -> np.ndarray:
    """Label connected same-winding voxel instances across non-crossing grid edges."""
    _ = periodic_axes
    rf = np.asarray(rounded, dtype=np.int64).ravel()
    n_nodes = rf.size
    if n_nodes == 0:
        return np.zeros(rounded.shape, dtype=np.int64)

    keep_ia, keep_ib = [], []
    for ia, ib, has_cross in edges:
        ia_arr = np.asarray(ia, dtype=np.int64)
        ib_arr = np.asarray(ib, dtype=np.int64)
        hc_arr = np.asarray(has_cross, dtype=bool)
        same = (~hc_arr) & (rf[ia_arr] == rf[ib_arr])
        if np.any(same):
            keep_ia.append(ia_arr[same])
            keep_ib.append(ib_arr[same])

    if keep_ia:
        r = np.concatenate(keep_ia)
        c = np.concatenate(keep_ib)
        rows = np.concatenate([r, c])
        cols = np.concatenate([c, r])
        adj = coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(n_nodes, n_nodes),
        )
    else:
        adj = coo_matrix((n_nodes, n_nodes), dtype=np.int8)

    _n_comp, labels = connected_components(adj, directed=False)
    return (labels.astype(np.int64) + 1).reshape(rounded.shape)


@dataclass(frozen=True)
class SolverSConfig:
    """Configuration for Solver S and its three-component abstention mask."""

    periodic_axes: tuple[int, ...] = ()
    alpha0: float = ALPHA0
    lambda_reg: float = LAMBDA_REG
    jump_sign: float = 1.0
    truncation_radius: float | None = None
    truncation_radius_fraction: float = 0.2
    seed: int = 0
    abstain_on_cg_failure: bool = True
    abstain_by_distance: bool = True
    max_evidence_distance: float = 2.0 * CROSS_RADIUS
    abstain_by_ambiguity: bool = True
    ambiguity_threshold: float = 0.4


def _resolve_truncation_radius(
    config: SolverSConfig, grid_shape: tuple[int, ...]
) -> float:
    """Resolve explicit or shape-scaled truncation radius with periodic half-period cap."""
    if config.truncation_radius is not None:
        return config.truncation_radius
    radius = config.truncation_radius_fraction * float(
        np.linalg.norm(np.asarray(grid_shape, dtype=np.float64))
    )
    if config.periodic_axes:
        half_period = (
            min(grid_shape[axis] for axis in config.periodic_axes) / 2.0
        )
        radius = min(radius, half_period - 1e-6)
    return radius


def run_pipeline_chunked(
    volume: np.ndarray,
    periodic_axes: tuple[int, ...] = (),
    anchor_mask: np.ndarray | None = None,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    area_weight: np.ndarray | None = None,
    truncation_radius: float | None = None,
    jump_sign: float = 1.0,
    use_unsigned_gwn: bool = False,
    alpha0: float = ALPHA0,
    lambda_reg: float = LAMBDA_REG,
    embed_points: np.ndarray | None = None,
    embed_normals: np.ndarray | None = None,
    *,
    voxel_chunk: int | None,
) -> dict[str, object]:
    """Assemble and solve the GWN-guided sparse graph-Laplacian winding problem."""
    vol = np.asarray(volume, dtype=np.float64)
    grid_shape = vol.shape
    if points is None:
        points, normals, confidence, area_weight = extract_oriented_points(
            vol, periodic_axes, embed_points=embed_points
        )
    else:
        points = np.asarray(points, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        confidence = (
            np.ones(len(points), dtype=np.float64)
            if confidence is None
            else np.asarray(confidence, dtype=np.float64)
        )
        area_weight = (
            np.ones(len(points), dtype=np.float64)
            if area_weight is None
            else np.asarray(area_weight, dtype=np.float64)
        )

    if truncation_radius is None:
        if embed_points is not None:
            truncation_radius = 3.0 * float(max(grid_shape))
        else:
            truncation_radius = 2.0 * float(
                np.linalg.norm(np.asarray(grid_shape, dtype=np.float64))
            )
            if periodic_axes:
                half_period = (
                    min(grid_shape[axis] for axis in periodic_axes) / 2.0
                )
                truncation_radius = min(truncation_radius, half_period - 1e-6)

    gwn_normals = np.abs(normals) if use_unsigned_gwn else normals
    gwn, _coords = gwn_field(
        points,
        gwn_normals,
        area_weight,
        grid_shape,
        truncation_radius,
        periodic_axes,
        embed_points=embed_points,
        embed_normals=embed_normals,
        voxel_chunk=voxel_chunk,
    )

    ndim = len(grid_shape)
    n_nodes = int(np.prod(grid_shape))
    ghost_points, _ghost_normals, ghost_conf, _gw = _periodic_ghost_points(
        points, normals, confidence, area_weight, grid_shape, periodic_axes
    )

    gwn_flat = gwn.ravel()
    axis_ia, axis_ib, axis_mid = [], [], []
    axis_edge_count = []
    for axis in range(ndim):
        ia, ib, ca, cb, _is_wrap = build_axis_edges(
            grid_shape, axis, axis in periodic_axes
        )
        axis_ia.append(ia)
        axis_ib.append(ib)
        axis_mid.append(0.5 * (ca + cb))
        axis_edge_count.append(len(ia))

    all_ia = (
        np.concatenate(axis_ia) if axis_ia else np.zeros(0, dtype=np.int64)
    )
    all_ib = (
        np.concatenate(axis_ib) if axis_ib else np.zeros(0, dtype=np.int64)
    )
    n_edges_total = len(all_ia)
    axis_offset = np.concatenate([[0], np.cumsum(axis_edge_count)])

    point_tree = _host_kdtree_build(ghost_points) if len(ghost_points) else None
    ghost_conf_host = np.asarray(ghost_conf, dtype=np.float64)
    has_cross = np.zeros(n_edges_total, dtype=bool)
    conf_edge = np.zeros(n_edges_total, dtype=np.float64)
    if point_tree is not None:
        for axis in range(ndim):
            if axis_edge_count[axis] == 0:
                continue
            neighbour_lists = _host_kdtree_query_ball_point(
                point_tree, axis_mid[axis], CROSS_RADIUS
            )
            for local_idx, matches in enumerate(neighbour_lists):
                if not matches:
                    continue
                edge_idx = int(local_idx + axis_offset[axis])
                has_cross[edge_idx] = True
                conf_edge[edge_idx] = float(ghost_conf_host[matches].max())

    target = jump_sign * (gwn_flat[all_ib] - gwn_flat[all_ia])
    w_all_edges = np.where(has_cross, BETA0 * conf_edge, alpha0)
    g_all_edges = np.where(has_cross, target, 0.0)

    edges = []
    offset = 0
    for axis_edges_ia in axis_ia:
        count = len(axis_edges_ia)
        edges.append(
            (
                all_ia[offset : offset + count],
                all_ib[offset : offset + count],
                has_cross[offset : offset + count],
            )
        )
        offset += count

    i_arr, j_arr = all_ia, all_ib
    w_arr, g_arr = w_all_edges, g_all_edges

    rows = np.concatenate([i_arr, j_arr, i_arr, j_arr])
    cols = np.concatenate([i_arr, j_arr, j_arr, i_arr])
    data = np.concatenate([w_arr, w_arr, -w_arr, -w_arr])
    laplacian = coo_matrix(
        (data, (rows, cols)), shape=(n_nodes, n_nodes)
    ).tocsr()
    b = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(b, i_arr, -w_arr * g_arr)
    np.add.at(b, j_arr, w_arr * g_arr)

    if anchor_mask is None:
        anchor_mask = np.zeros(grid_shape, dtype=bool)
        for axis in range(ndim):
            if axis in periodic_axes:
                continue
            sl0 = [slice(None)] * ndim
            sl0[axis] = 0
            sl1 = [slice(None)] * ndim
            sl1[axis] = grid_shape[axis] - 1
            anchor_mask[tuple(sl0)] = True
            anchor_mask[tuple(sl1)] = True

    node_id = np.arange(n_nodes, dtype=np.int64).reshape(grid_shape)
    anchor_ids = node_id[anchor_mask].ravel()
    anchor_matrix = coo_matrix(
        (np.full(anchor_ids.shape, ANCHOR_WEIGHT), (anchor_ids, anchor_ids)),
        shape=(n_nodes, n_nodes),
    )
    system = (
        laplacian + anchor_matrix + lambda_reg * speye(n_nodes, format="csr")
    ).tocsr()

    solved, info = _solve_sparse_cg(
        system, b, rtol=CG_RTOL, maxiter=CG_MAXITER
    )
    residual_norm = float(np.linalg.norm(b - system @ solved))
    b_norm = float(np.linalg.norm(b))
    relative_residual = residual_norm / b_norm if b_norm > 0.0 else residual_norm
    cg_converged = _cg_converged_from_residual(relative_residual, CG_RTOL)

    w = solved.reshape(grid_shape)
    rounded = quantize_field(w)
    violations = non_crossing_violations(rounded.ravel(), edges)
    instances = connected_instances(rounded, edges, periodic_axes)
    return {
        "w": np.array(w, dtype=np.float64, copy=True),
        "rounded": rounded,
        "instances": instances,
        "gwn": np.array(gwn, dtype=np.float64, copy=True),
        "points": np.array(points, dtype=np.float64, copy=True),
        "normals": np.array(normals, dtype=np.float64, copy=True),
        "confidence": np.array(confidence, dtype=np.float64, copy=True),
        "area_weight": np.array(area_weight, dtype=np.float64, copy=True),
        "cg_converged": cg_converged,
        "cg_info": int(info),
        "non_crossing_violations": violations,
        "n_points": int(len(points)),
        "n_crossing_edges": int(has_cross.sum()),
        "n_edges": int(len(i_arr)),
    }


def run_pipeline(
    volume: np.ndarray,
    periodic_axes: tuple[int, ...] = (),
    anchor_mask: np.ndarray | None = None,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    area_weight: np.ndarray | None = None,
    truncation_radius: float | None = None,
    jump_sign: float = 1.0,
    use_unsigned_gwn: bool = False,
    alpha0: float = ALPHA0,
    lambda_reg: float = LAMBDA_REG,
    embed_points: np.ndarray | None = None,
    embed_normals: np.ndarray | None = None,
) -> dict[str, object]:
    """Unchunked entry point equivalent to `run_pipeline_chunked(..., voxel_chunk=None)`."""
    return run_pipeline_chunked(
        volume,
        periodic_axes=periodic_axes,
        anchor_mask=anchor_mask,
        points=points,
        normals=normals,
        confidence=confidence,
        area_weight=area_weight,
        truncation_radius=truncation_radius,
        jump_sign=jump_sign,
        use_unsigned_gwn=use_unsigned_gwn,
        alpha0=alpha0,
        lambda_reg=lambda_reg,
        embed_points=embed_points,
        embed_normals=embed_normals,
        voxel_chunk=None,
    )


def _ambiguity_mask(
    w: np.ndarray, rounded: np.ndarray, threshold: float
) -> np.ndarray:
    return (
        np.abs(
            np.asarray(w, dtype=np.float64)
            - np.asarray(rounded, dtype=np.float64)
        )
        >= threshold
    )


def solve(
    volume: np.ndarray,
    config: SolverSConfig,
    *,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    area_weight: np.ndarray | None = None,
    voxel_chunk: int | None = GWN_VOXEL_CHUNK,
) -> UnrollOutput:
    """Solve for the `(w, mask)` winding field over `volume` under `config`."""
    volume_arr = np.asarray(volume)
    if not np.all(np.isfinite(volume_arr)):
        raise ValueError(
            "solve() refuses a volume containing NaN/Inf: a degenerate "
            "input must never silently produce a scored winding field"
        )

    kernel_kwargs = dict(
        periodic_axes=config.periodic_axes,
        points=points,
        normals=normals,
        confidence=confidence,
        area_weight=area_weight,
        truncation_radius=_resolve_truncation_radius(config, volume_arr.shape),
        jump_sign=config.jump_sign,
        alpha0=config.alpha0,
        lambda_reg=config.lambda_reg,
    )
    if voxel_chunk is None:
        result = run_pipeline(volume_arr, **kernel_kwargs)
    else:
        result = run_pipeline_chunked(
            volume_arr, voxel_chunk=voxel_chunk, **kernel_kwargs
        )

    w = np.asarray(result["w"], dtype=np.float64)
    rounded = np.asarray(result["rounded"], dtype=np.int64)
    evidence_points = np.asarray(result["points"], dtype=np.float64)

    mask = np.zeros(w.shape, dtype=bool)
    if config.abstain_on_cg_failure and not bool(result["cg_converged"]):
        mask = np.ones_like(mask)
    else:
        if config.abstain_by_distance:
            if len(evidence_points) == 0:
                mask |= True
            else:
                grid_coords = np.stack(
                    np.meshgrid(
                        *[np.arange(s) for s in w.shape], indexing="ij"
                    ),
                    axis=-1,
                ).reshape(-1, w.ndim)
                tree = cKDTree(evidence_points)
                dist, _ = tree.query(grid_coords)
                far = (dist > config.max_evidence_distance).reshape(w.shape)
                mask |= far
        if config.abstain_by_ambiguity:
            mask |= _ambiguity_mask(w, rounded, config.ambiguity_threshold)

    diagnostics = {
        "cg_converged": bool(result["cg_converged"]),
        "cg_info": int(result["cg_info"]),
        "n_points": int(result["n_points"]),
        "n_crossing_edges": int(result["n_crossing_edges"]),
        "n_edges": int(result["n_edges"]),
        "non_crossing_violations": int(result["non_crossing_violations"]),
    }
    return UnrollOutput(w=w, mask=mask, diagnostics=diagnostics)


def identity(config: SolverSConfig) -> SolverIdentity:
    """Compute a content-addressed `SolverIdentity` digest for `config` and its kernels."""
    config_payload = json.dumps(
        {f.name: getattr(config, f.name) for f in fields(config)},
        sort_keys=True,
        default=str,
    )
    kernel_source = inspect.getsource(run_pipeline) + inspect.getsource(
        quantize_field
    )
    digest = hashlib.sha256(
        (config_payload + "\x00" + kernel_source).encode("utf-8")
    ).hexdigest()
    return SolverIdentity(
        name="solver_s/gwn-laplacian-cg",
        config_digest=digest,
        seed=config.seed,
        kernel_citations=_KERNEL_CITATIONS,
    )
