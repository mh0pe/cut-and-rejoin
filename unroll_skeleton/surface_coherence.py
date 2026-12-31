"""3-D surface-coherence features over oriented point neighborhoods.

Evaluates local neighborhood geometry around candidate crossing-edge midpoints
using only extracted oriented surface points `(points, normals)`:
1. `normal_field_consistency`: mean cosine similarity of `k` nearest normals
   to their local mean normal.
2. `local_plane_flatness`: smallest-to-largest PCA eigenvalue ratio of the `k`
   nearest neighbor positions.
3. `opposing_normal_funnel_score`: axis-projected opposing-normal score between
   the nearest strictly-before and strictly-after evidence points.
4. `combined_confidence`: normalized `[0, 1]` rank-sum composite combining
   valley depth, flatness, and opposing-normal funnel score.

Pure NumPy + SciPy (`cKDTree`, `rankdata`).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

__all__ = [
    "DEFAULT_K",
    "normal_field_consistency",
    "local_plane_flatness",
    "opposing_normal_funnel_score",
    "combined_confidence",
]

DEFAULT_K = 12


def _query_neighbors(
    points: np.ndarray, midpoints: np.ndarray, k: int
) -> tuple[cKDTree, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    mids = np.asarray(midpoints, dtype=np.float64)
    if k < 1 or k > pts.shape[0]:
        raise ValueError(
            f"k must satisfy 1 <= k <= len(points) ({pts.shape[0]}), got {k}"
        )
    tree = cKDTree(pts)
    _dists, nbr_idx = tree.query(mids, k=k)
    nbr_idx = np.asarray(nbr_idx, dtype=np.int64)
    if k == 1 and nbr_idx.ndim == 1:
        nbr_idx = nbr_idx[:, None]
    return tree, nbr_idx


def _gather_rows(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Gather rows along axis 0 with explicit bounds checking."""
    arr = np.asarray(values, dtype=np.float64)
    idx = np.asarray(indices)
    nrows = int(arr.shape[0])
    if idx.dtype.kind in "iu":
        invalid = (idx >= nrows) | (idx < -nrows)
        if np.any(invalid):
            bad = int(idx[invalid].flat[0])
            raise IndexError(
                f"index {bad} is out of bounds for axis 0 with size {nrows}"
            )
    else:
        np.empty((nrows, 0))[idx]
    return arr[idx]


def normal_field_consistency(
    points: np.ndarray,
    normals: np.ndarray,
    midpoints: np.ndarray,
    k: int = DEFAULT_K,
) -> np.ndarray:
    """Mean cosine similarity of the `k` nearest evidence normals to their local mean."""
    _tree, nbr_idx = _query_neighbors(points, midpoints, k)
    nbr_normals = _gather_rows(normals, nbr_idx)
    norm = np.sqrt(np.sum(nbr_normals * nbr_normals, axis=2, keepdims=True))
    unit = nbr_normals / (norm + 1e-12)
    mean_normal = np.mean(unit, axis=1, keepdims=True)
    norm_mean = np.sqrt(
        np.sum(mean_normal * mean_normal, axis=2, keepdims=True)
    )
    mean_unit = mean_normal / (norm_mean + 1e-12)
    cos_sim = np.einsum(
        "nkj,nkj->nk", unit, np.broadcast_to(mean_unit, unit.shape)
    )
    return np.array(np.mean(cos_sim, axis=1), dtype=np.float64, copy=True)


def local_plane_flatness(
    points: np.ndarray,
    midpoints: np.ndarray,
    k: int = DEFAULT_K,
) -> np.ndarray:
    """Smallest-to-largest PCA covariance eigenvalue ratio over the `k` nearest points."""
    _tree, nbr_idx = _query_neighbors(points, midpoints, k)
    nbr_pos = _gather_rows(points, nbr_idx)
    centroid = np.mean(nbr_pos, axis=1, keepdims=True)
    centered = nbr_pos - centroid
    cov_sum = np.einsum("nki,nkj->nij", centered, centered)
    cov = cov_sum / float(k)
    eigvals = np.linalg.eigvalsh(cov)
    return np.array(
        eigvals[:, 0] / (eigvals[:, -1] + 1e-12), dtype=np.float64, copy=True
    )


def opposing_normal_funnel_score(
    points: np.ndarray,
    normals: np.ndarray,
    midpoints: np.ndarray,
    axis_of_edge: np.ndarray,
    k: int = DEFAULT_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(score, valid)` for opposing outward normals flanking each edge midpoint."""
    pts = np.asarray(points, dtype=np.float64)
    mids = np.asarray(midpoints, dtype=np.float64)
    _tree, nbr_idx = _query_neighbors(pts, mids, k)
    nbr_pos = _gather_rows(pts, nbr_idx)
    nbr_normals = _gather_rows(normals, nbr_idx)
    axis_onehot = _gather_rows(np.eye(pts.shape[1], dtype=np.float64), axis_of_edge)

    rel_pos = nbr_pos - mids[:, None, :]
    proj_pos = np.einsum("nkj,nj->nk", rel_pos, axis_onehot)
    proj_normal = np.einsum("nkj,nj->nk", nbr_normals, axis_onehot)

    after_mask = proj_pos >= 0.0
    before_mask = (~after_mask) & (~np.isnan(proj_pos))

    valid = np.any(before_mask, axis=1) & np.any(after_mask, axis=1)
    before_first = np.argmax(before_mask, axis=1)
    after_first = np.argmax(after_mask, axis=1)
    rows = np.arange(proj_normal.shape[0])
    before_normal = np.where(valid, proj_normal[rows, before_first], 0.0)
    after_normal = np.where(valid, proj_normal[rows, after_first], 0.0)

    score = -(before_normal * after_normal)
    return (
        np.array(score, dtype=np.float64, copy=True),
        np.array(valid, dtype=bool, copy=True),
    )


def combined_confidence(
    points: np.ndarray,
    normals: np.ndarray,
    depth: np.ndarray,
    midpoints: np.ndarray,
    axis_of_edge: np.ndarray,
    k: int = DEFAULT_K,
) -> np.ndarray:
    """Normalized `[0, 1]` rank-sum composite of valley depth, flatness, and funnel score."""
    funnel, valid = opposing_normal_funnel_score(
        points, normals, midpoints, axis_of_edge, k
    )
    funnel = np.where(valid, funnel, 0.0)
    flatness = local_plane_flatness(points, midpoints, k)

    def _rank01(x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x.astype(np.float64)
        return rankdata(x) / float(x.size)

    depth_arr = np.asarray(depth, dtype=np.float64)
    composite = _rank01(depth_arr) + _rank01(-flatness) + _rank01(funnel)
    max_composite = float(composite.max()) if composite.size else 0.0
    out = composite / max_composite if max_composite > 0.0 else composite
    return np.asarray(out, dtype=np.float64)
