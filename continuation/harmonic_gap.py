"""Anisotropic harmonic-field gap continuation across hidden slab slices.

Computes structure-tensor sheet normals on smoothed 3-D CT volumes, builds a
symmetric anisotropic (or isotropic / axis-permuted) 7-point Laplacian stencil
penalizing cross-normal diffusion, solves boundary-clamped harmonic fields via
Jacobi-preconditioned conjugate gradients with iterative defect correction, and
reconstructs interior sheet masks under deterministic linear area quotas.

Pure NumPy + SciPy (`scipy.ndimage`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

TOLERANCE = 1e-7
HALO = 13
ARMS = ("anisotropic", "isotropic", "nearest", "axis_permuted")
SPACING_UM = 7.91

__all__ = [
    "ARMS",
    "HALO",
    "SPACING_UM",
    "Stencil",
    "TOLERANCE",
    "area_quotas",
    "cpu_correction",
    "distances",
    "edge_weights",
    "nearest_scores",
    "normal_axes",
    "occupancy",
    "reconstruct",
    "solve",
]


def normal_axes(ct: np.ndarray, window=slice(None)) -> tuple[np.ndarray, int]:
    """Compute structure-tensor unoriented principal normal axes over `window`."""
    smooth = gaussian_filter(
        np.asarray(ct, dtype=np.float64), sigma=1, radius=4, mode="nearest"
    )
    padded = np.pad(smooth, 1, mode="edge")
    dz = (padded[2:, 1:-1, 1:-1] - padded[:-2, 1:-1, 1:-1]) / 2.0
    dy = (padded[1:-1, 2:, 1:-1] - padded[1:-1, :-2, 1:-1]) / 2.0
    dx = (padded[1:-1, 1:-1, 2:] - padded[1:-1, 1:-1, :-2]) / 2.0
    derivatives = (dz, dy, dx)
    tensor = np.empty(smooth[window].shape + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            product = gaussian_filter(
                derivatives[a] * derivatives[b],
                sigma=2,
                radius=8,
                mode="nearest",
            )[window]
            tensor[..., a, b] = product
            tensor[..., b, a] = product
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    top = eigenvalues[..., -1]
    tied = top - eigenvalues[..., -2] <= 1e-12 * np.maximum(1.0, np.abs(top))
    normals = eigenvectors[..., :, -1].copy()
    normals[tied] = 0.0
    return normals, int(np.count_nonzero(tied))


def edge_weights(
    normals: np.ndarray, arm: str = "anisotropic"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(wz, wy, wx)` face conductances from `normals` under `arm`."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    nrm = np.asarray(normals, dtype=np.float64)
    if arm == "axis_permuted":
        nrm = nrm[..., [1, 2, 0]]
    nodes = np.ones(nrm.shape, dtype=np.float64)
    if arm != "isotropic":
        nodes -= 0.95 * (nrm**2)
    return (
        (nodes[:-1, ..., 0] + nodes[1:, ..., 0]) / 2.0,
        (nodes[:, :-1, :, 1] + nodes[:, 1:, :, 1]) / 2.0,
        (nodes[:, :, :-1, 2] + nodes[:, :, 1:, 2]) / 2.0,
    )


@dataclass
class Stencil:
    """Symmetric 7-point weighted Laplacian stencil over interior slab planes."""

    diagonal: np.ndarray
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    face_edges: tuple[np.ndarray, np.ndarray]

    @classmethod
    def from_weights(
        cls, weights: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> "Stencil":
        wz, wy, wx = weights
        interior_edges = (wz[1:-1], wy[1:-1], wx[1:-1])
        diagonal = (wz[:-1] + wz[1:]).copy()
        diagonal[:, :-1] += interior_edges[1]
        diagonal[:, 1:] += interior_edges[1]
        diagonal[:, :, :-1] += interior_edges[2]
        diagonal[:, :, 1:] += interior_edges[2]
        return cls(diagonal, interior_edges, (wz[0], wz[-1]))

    def rhs(self, faces: np.ndarray) -> np.ndarray:
        face_arr = np.asarray(faces, dtype=np.float64)
        result = np.zeros_like(self.diagonal)
        result[0] = self.face_edges[0] * face_arr[0]
        result[-1] += self.face_edges[1] * face_arr[1]
        return result

    def apply(self, values: np.ndarray) -> np.ndarray:
        wz, wy, wx = self.edges
        result = self.diagonal * values
        result[:-1] -= wz * values[1:]
        result[1:] -= wz * values[:-1]
        result[:, :-1] -= wy * values[:, 1:]
        result[:, 1:] -= wy * values[:, :-1]
        result[:, :, :-1] -= wx * values[:, :, 1:]
        result[:, :, 1:] -= wx * values[:, :, :-1]
        return result


def _dot(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.einsum("ijk,ijk->", left, right))


def cpu_correction(
    stencil: Stencil,
    rhs: np.ndarray,
    tolerance: float = TOLERANCE,
    *,
    max_iterations: int = 2048,
) -> tuple[np.ndarray, int]:
    """Jacobi-preconditioned CG solve on `stencil` to infinity-norm `tolerance`."""
    values = np.zeros_like(rhs, dtype=np.float64)
    residual = np.array(rhs, dtype=np.float64, copy=True)
    direction = residual / stencil.diagonal
    rz = _dot(residual, direction)
    iterations = 0
    while (
        np.max(np.abs(residual)) > tolerance
        and iterations < max_iterations
        and rz != 0.0
    ):
        product = stencil.apply(direction)
        denom = _dot(direction, product)
        if denom == 0.0:
            break
        step = rz / denom
        values += step * direction
        residual -= step * product
        scaled = residual / stencil.diagonal
        rz_next = _dot(residual, scaled)
        direction = scaled + (rz_next / rz) * direction
        rz = rz_next
        iterations += 1
    return values, iterations


def solve(
    stencil: Stencil,
    faces: np.ndarray,
    backend: str = "cpu",
    *,
    max_outer: int = 12,
    max_inner: int = 2048,
) -> tuple[np.ndarray, dict[str, object]]:
    """Solve the boundary-clamped harmonic continuation field on CPU."""
    if backend != "cpu":
        raise ValueError(
            f"Only pure-NumPy 'cpu' backend is supported, got {backend!r}"
        )
    rhs = stencil.rhs(faces)
    values = np.zeros_like(rhs)
    iterations: list[int] = []
    residual = rhs
    for _ in range(max_outer):
        norm = float(np.max(np.abs(residual)))
        if norm <= TOLERANCE:
            return values, {
                "residual_max_abs": norm,
                "iterations": sum(iterations),
                "iterations_by_correction": iterations,
            }
        update, count = cpu_correction(
            stencil, residual, TOLERANCE, max_iterations=max_inner
        )
        values += update
        iterations.append(count)
        residual = rhs - stencil.apply(values)
        if not np.all(np.isfinite(residual)):
            raise ArithmeticError("Nonfinite harmonic residual")
    raise ArithmeticError(
        f"Harmonic iteration did not converge, residual {np.max(np.abs(residual))}"
    )


def nearest_scores(faces: np.ndarray, hidden_planes: int) -> np.ndarray:
    """Isotropic nearest-boundary signed distance baseline over `hidden_planes`."""
    face_arr = np.asarray(faces, dtype=bool)
    if not np.all(face_arr.any(axis=(1, 2))):
        raise ValueError("Nearest face ranking needs both boundary masks")
    dists = [-distance_transform_edt(~mask) for mask in face_arr]
    return np.stack(
        [
            dists[int(2 * z > hidden_planes + 1)]
            for z in range(1, hidden_planes + 1)
        ]
    )


def area_quotas(faces: np.ndarray, hidden_planes: int) -> np.ndarray:
    """Linearly interpolated per-slice foreground voxel quotas across `hidden_planes`."""
    face_arr = np.asarray(faces, dtype=bool)
    areas = face_arr.sum(axis=(1, 2), dtype=np.int64)
    z = np.arange(1, hidden_planes + 1, dtype=np.int64)
    width = hidden_planes + 1
    numerator = (width - z) * areas[0] + z * areas[1]
    return (2 * numerator + width) // (2 * width)


def reconstruct(
    scores: np.ndarray, quotas: np.ndarray, reverse: bool = False
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Threshold each slice of `scores` to select exactly `quotas[z]` top voxels."""
    score_arr = np.asarray(scores, dtype=np.float64)
    masks = np.zeros(score_arr.shape, dtype=bool)
    cutoffs: list[dict[str, object]] = []
    for z, (plane, quota_raw) in enumerate(zip(score_arr, quotas)):
        quota = int(quota_raw)
        flat = plane.ravel()
        if not 0 <= quota <= flat.size or not np.all(np.isfinite(flat)):
            raise ValueError("Invalid quota or nonfinite score")
        if quota == 0:
            cutoffs.append({"quota": 0, "tied": 0, "taken": 0, "score": None})
            continue
        if reverse:
            ranks = flat.size - 1 - np.argsort(-flat[::-1], kind="stable")
        else:
            ranks = np.argsort(-flat, kind="stable")
        masks[z].flat[ranks[:quota]] = True
        cutoff = flat[ranks[quota - 1]]
        cutoffs.append(
            {
                "quota": quota,
                "tied": int(np.count_nonzero(flat == cutoff)),
                "taken": int(quota - np.count_nonzero(flat > cutoff)),
                "score": float(cutoff),
            }
        )
    return masks, cutoffs


def distances(
    source: np.ndarray, target: np.ndarray, *, spacing_um: float = SPACING_UM
) -> dict[str, object]:
    """Per-slice 2-D Euclidean distance summary (`median_um`, `p95_um`) from `source` to `target`."""
    src = np.asarray(source, dtype=bool)
    tgt = np.asarray(target, dtype=bool)
    finite = []
    missed = 0
    source_empty = 0
    for lhs, rhs in zip(src, tgt):
        if not lhs.any():
            source_empty += 1
        elif rhs.any():
            finite.append(distance_transform_edt(~rhs)[lhs])
        else:
            missed += int(lhs.sum())
    values = (
        np.concatenate(finite) * float(spacing_um)
        if finite
        else np.empty(0, dtype=np.float64)
    )
    return {
        "finite_count": int(values.size),
        "missing_count": missed,
        "empty_source_planes": source_empty,
        "total_planes": int(len(src)),
        "median_um": float(np.median(values)) if values.size else None,
        "p95_um": float(np.percentile(values, 95)) if values.size else None,
    }


def occupancy(
    proposed: np.ndarray, truth: np.ndarray, label: int, other: int
) -> dict[str, object]:
    """Compute recall, rival-sheet leakage, and bidirectional slice distances."""
    prop = np.asarray(proposed, dtype=bool)
    tr = np.asarray(truth)
    own = tr == label
    unknown = tr == 0
    alternative = tr == other
    extra = ~(own | unknown | alternative)
    total = int(own.sum())
    selected = int(prop.sum())
    recovered = int(np.count_nonzero(prop & own))
    wrong = int(np.count_nonzero(prop & alternative))
    return {
        "recovered": recovered,
        "manual_total": total,
        "recall": (recovered / total) if total > 0 else 0.0,
        "proposed": selected,
        "other_nominated": wrong,
        "leakage": (wrong / selected) if selected > 0 else 0.0,
        "annotation_zero": int(np.count_nonzero(prop & unknown)),
        "other_positive": int(np.count_nonzero(prop & extra)),
        "truth_to_prediction": distances(own, prop),
        "prediction_to_truth_descriptive": distances(prop, own),
    }
