"""Crossing-edge classifiers over 1-D intensity valleys on 2-D/3-D voxel grids.

Detects inter-sheet intensity minima directly along grid scan lines so edge
classification targets sheet boundaries (intensity valleys between denser
papyrus layers) rather than sheet centers. Provides binary valley detection
(with optional periodic wrap edges), continuous depth-squared confidence
weighting, and 3-point sub-voxel parabolic valley refinement.

Pure NumPy (IEEE binary64). Zero accelerator or network dependencies.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "SubnormalDomainError",
    "intensity_valley_edges",
    "intensity_valley_edges_depth_weighted",
    "parabolic_valley_refinement",
    "parabolic_valley_refinement_eager",
]


class SubnormalDomainError(ValueError):
    """Legacy exception class retained for caller compatibility; finite inputs are accepted."""


def _sl(ndim: int, axis: int, lo: int, hi: int) -> tuple[slice, ...]:
    out = [slice(None)] * ndim
    out[axis] = slice(lo, hi)
    return tuple(out)


def _validate_volume_and_shape(
    volume: np.ndarray, grid_shape: tuple[int, ...], fn_name: str
) -> np.ndarray:
    volume_arr = np.asarray(volume)
    if not np.all(np.isfinite(volume_arr)):
        raise ValueError(
            f"{fn_name} refuses a volume containing NaN/Inf: a degenerate "
            "input must never silently produce a crossing-edge classification"
        )
    if tuple(volume_arr.shape) != tuple(grid_shape):
        raise ValueError(
            f"volume shape {volume_arr.shape!r} != grid_shape {grid_shape!r}"
        )
    return volume_arr.astype(np.float64, copy=False)


def intensity_valley_edges(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(has_cross, conf_edge)` in axis-major `build_axis_edges` order.

    An interior edge `(i, i + 1)` along `axis` is marked crossing iff the
    previous difference `v[i] - v[i - 1] < 0` and the edge difference
    `v[i + 1] - v[i] >= 0` (local scan-line minimum at `i`). On periodic axes,
    the trailing wrap edge `(size - 1 -> 0)` is classified symmetrically using
    the wraparound difference `v[0] - v[size - 1]`.
    """
    v = _validate_volume_and_shape(volume, grid_shape, "intensity_valley_edges")
    ndim = len(grid_shape)

    has_cross_axes: list[np.ndarray] = []
    conf_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = grid_shape[axis]
            d = np.diff(v, axis=axis)
            if d.shape[axis] == 0:
                valley = np.zeros(d.shape, dtype=bool)
            else:
                pad_shape = list(d.shape)
                pad_shape[axis] = 1
                pad = np.full(pad_shape, np.nan, dtype=np.float64)
                d_prev = np.concatenate(
                    [pad, d[_sl(ndim, axis, 0, d.shape[axis] - 1)]], axis=axis
                )
                valley = (d_prev < 0.0) & (d >= 0.0)
            has_cross_axes.append(valley.ravel())
            conf_axes.append(valley.ravel().astype(np.float64))

            if axis in periodic_axes and size >= 2:
                d_wrap = np.take(v, 0, axis=axis) - np.take(v, size - 1, axis=axis)
                d_before_wrap = np.take(d, d.shape[axis] - 1, axis=axis)
                wrap_valley = (d_before_wrap < 0.0) & (d_wrap >= 0.0)
                has_cross_axes.append(wrap_valley.ravel())
                conf_axes.append(wrap_valley.ravel().astype(np.float64))

    if not has_cross_axes:
        return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.float64)
    has_cross = np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True)
    conf_edge = np.array(np.concatenate(conf_axes), dtype=np.float64, copy=True)
    return has_cross, conf_edge


def intensity_valley_edges_depth_weighted(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(has_cross, conf_edge)` with normalized depth-squared edge weights.

    Marks the same edges as `intensity_valley_edges` (for non-periodic grids),
    weighting each marked valley by `(min(-d_prev, d) / max_depth) ** 2`.
    Raises `NotImplementedError` if `periodic_axes` is non-empty.
    """
    if periodic_axes:
        raise NotImplementedError(
            "intensity_valley_edges_depth_weighted does not define a depth "
            "measure for periodic wrap edges; pass periodic_axes=()"
        )
    v = _validate_volume_and_shape(
        volume, grid_shape, "intensity_valley_edges_depth_weighted"
    )
    ndim = len(grid_shape)

    has_cross_axes: list[np.ndarray] = []
    depth_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            d = np.diff(v, axis=axis)
            if d.shape[axis] == 0:
                valley = np.zeros(d.shape, dtype=bool)
                depth_arr = np.zeros(d.shape, dtype=np.float64)
            else:
                pad_shape = list(d.shape)
                pad_shape[axis] = 1
                pad = np.full(pad_shape, np.nan, dtype=np.float64)
                d_prev = np.concatenate(
                    [pad, d[_sl(ndim, axis, 0, d.shape[axis] - 1)]], axis=axis
                )
                valley = (d_prev < 0.0) & (d >= 0.0)
                depth_arr = np.where(valley, np.minimum(-d_prev, d), 0.0)
            has_cross_axes.append(valley.ravel())
            depth_axes.append(depth_arr.ravel())

    if not has_cross_axes:
        return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.float64)
    has_cross = np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True)
    depth = np.array(np.concatenate(depth_axes), dtype=np.float64, copy=True)
    max_depth = float(depth.max()) if bool(depth.any()) else 0.0
    normalized = depth / max_depth if max_depth > 0.0 else depth
    conf_edge = np.asarray(normalized**2, dtype=np.float64)
    return has_cross, conf_edge


def parabolic_valley_refinement(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    *,
    impl: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(has_cross, subvoxel_offset, parabolic_depth)` in axis-major order.

    Accepts `impl` in `{"auto", "fused", "eager"}`, all backed by exact IEEE
    float64 NumPy arithmetic in this portable CPU implementation.
    """
    if impl not in ("auto", "fused", "eager"):
        raise ValueError(f"impl must be 'auto', 'fused' or 'eager', got {impl!r}")
    return parabolic_valley_refinement_eager(volume, grid_shape)


def parabolic_valley_refinement_eager(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-voxel 3-point parabolic valley interpolation along each grid axis.

    Fits a parabola through `(f(i - 1), f(i), f(i + 1))` around every marked
    crossing edge `(i, i + 1)`, returning `(has_cross, subvoxel_offset,
    parabolic_depth)` with `subvoxel_offset` clipped to `[-0.5, 0.5]` and zeros
    at unmarked edges.
    """
    v = _validate_volume_and_shape(
        volume, grid_shape, "parabolic_valley_refinement"
    )
    ndim = len(grid_shape)

    has_cross_axes: list[np.ndarray] = []
    offset_axes: list[np.ndarray] = []
    depth_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = grid_shape[axis]
            n_edges = size - 1
            if n_edges < 0:
                raise ValueError("negative dimensions are not allowed")

            full_shape = list(grid_shape)
            full_shape[axis] = n_edges
            has_cross_full = np.zeros(full_shape, dtype=bool)
            offset_full = np.zeros(full_shape, dtype=np.float64)
            depth_full = np.zeros(full_shape, dtype=np.float64)

            if size >= 3:
                f_minus = v[_sl(ndim, axis, 0, size - 2)]
                f_zero = v[_sl(ndim, axis, 1, size - 1)]
                f_plus = v[_sl(ndim, axis, 2, size)]

                d_prev = f_zero - f_minus
                d_next = f_plus - f_zero
                valley_at_i = (d_prev < 0.0) & (d_next >= 0.0)

                denom = (f_minus - 2.0 * f_zero) + f_plus
                safe_denom = np.where(denom != 0.0, denom, 1.0)
                flank_difference = f_minus - f_plus
                offset = np.clip((0.5 * flank_difference) / safe_denom, -0.5, 0.5)
                f_interp_min = f_zero - (0.25 * flank_difference) * offset
                depth = 0.5 * (f_minus + f_plus) - f_interp_min

                sl = _sl(ndim, axis, 1, size - 1)
                has_cross_full[sl] = valley_at_i
                offset_full[sl] = np.where(valley_at_i, offset, 0.0)
                depth_full[sl] = np.where(valley_at_i, depth, 0.0)

            has_cross_axes.append(has_cross_full.ravel())
            offset_axes.append(offset_full.ravel())
            depth_axes.append(depth_full.ravel())

    if not has_cross_axes:
        return (
            np.zeros(0, dtype=np.bool_),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True),
        np.array(np.concatenate(offset_axes), dtype=np.float64, copy=True),
        np.array(np.concatenate(depth_axes), dtype=np.float64, copy=True),
    )
