"""Finite 3-D normal-dyad column tracing in `(z, y, x)` voxel coordinates.

Interpolates the 6 unique entries of the normalized unoriented surface-normal
dyad `n (x) n` across trilinear voxel corners, extracts the principal top
eigenvector when the relative eigengap is positive, transports normal sign
continuity step-by-step, and records stop reasons and `> 60` degree turn events
over up to `STEPS = 160` unit advances.

Pure NumPy. Zero accelerator or network dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

STEPS = 160
COLUMNS = 256
ADMIT_MIN = 205
DYAD_COMPONENTS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
CORNERS = tuple(product((0, 1), repeat=3))
RELATIVE_EIGENGAP = 64 * np.finfo(np.float64).eps

__all__ = [
    "ADMIT_MIN",
    "COLUMNS",
    "CORNERS",
    "ColumnTrace",
    "DYAD_COMPONENTS",
    "RELATIVE_EIGENGAP",
    "STEPS",
    "admit_cube",
    "dyad_axis",
    "orient_column_normal",
    "trace_column",
]


def orient_column_normal(axis, previous=None, *, array_module=np):
    """Normalize an unoriented normal axis and orient it consistently with `previous`.

    Accepts shape `(3,)` (single vector) or `(3, N)` (batched column vectors).
    Returns `((z, y, x), usable)`.
    """
    xp = array_module
    arr = xp.asarray(axis, dtype=np.float64)
    scale = xp.max(xp.abs(arr), axis=0)
    usable = xp.all(xp.isfinite(arr), axis=0) & (scale > 0.0)
    safe_scale = xp.where(usable, scale, 1.0)
    scaled = xp.where(usable, arr, 0.0) / safe_scale
    norm = xp.linalg.norm(scaled, axis=0)
    usable = usable & (norm > 0.0)
    unit = scaled / xp.where(usable, norm, 1.0)

    if previous is None:
        dom = xp.argmax(xp.abs(unit), axis=0)
        if arr.ndim == 1:
            dom_val = unit[int(dom)]
            sign = -1.0 if float(dom_val) < 0.0 else 1.0
        else:
            cols = xp.arange(unit.shape[1])
            dom_val = unit[dom, cols]
            sign = xp.where(dom_val < 0.0, -1.0, 1.0)
        oriented = unit * sign
    else:
        prev = xp.asarray(previous, dtype=np.float64)
        p_scale = xp.max(xp.abs(prev), axis=0)
        p_usable = xp.all(xp.isfinite(prev), axis=0) & (p_scale > 0.0)
        p_scaled = xp.where(p_usable, prev, 0.0) / xp.where(
            p_usable, p_scale, 1.0
        )
        p_norm = xp.linalg.norm(p_scaled, axis=0)
        p_usable = p_usable & (p_norm > 0.0)
        p_unit = p_scaled / xp.where(p_usable, p_norm, 1.0)
        dot = xp.sum(unit * p_unit, axis=0)
        usable = usable & p_usable & (xp.abs(dot) > 0.0)
        sign = xp.where(dot < 0.0, -1.0, 1.0)
        oriented = unit * sign

    oriented = xp.where(usable, oriented, 0.0)
    if arr.ndim == 1:
        return (
            (float(oriented[0]), float(oriented[1]), float(oriented[2])),
            bool(usable),
        )
    return (oriented[0], oriented[1], oriented[2]), usable


@dataclass(frozen=True)
class ColumnTrace:
    """Finite column trace prefix with stop diagnostics and turn-angle flag."""

    positions_zyx: np.ndarray
    directions_zyx: np.ndarray
    stop_reason: str | None
    stop_step: int | None
    first_turn_gt60: int | None

    @property
    def passes_original_style_gate(self) -> bool:
        return (
            self.directions_zyx.shape[0] == STEPS
            and self.stop_reason is None
            and self.first_turn_gt60 is None
        )


def admit_cube(columns) -> bool:
    """Return `True` when at least `ADMIT_MIN` (205) of `COLUMNS` (256) traces pass."""
    if len(columns) != COLUMNS:
        raise ValueError(f"Expected exactly {COLUMNS} seed columns")
    return (
        sum(column.passes_original_style_gate for column in columns)
        >= ADMIT_MIN
    )


def dyad_axis(field: np.ndarray, support: np.ndarray | None, position: np.ndarray):
    """Interpolate the trilinear normalized unoriented dyad and return `(top_eigvec, stop_reason)`."""
    lower = np.floor(position).astype(np.intp)
    fraction = position - lower
    components = np.zeros(6, dtype=np.float64)
    for corner in CORNERS:
        weight = 1.0
        for axis, upper in enumerate(corner):
            weight *= fraction[axis] if upper else 1.0 - fraction[axis]
        if weight == 0.0:
            continue
        address = tuple(
            int(index + offset) for index, offset in zip(lower, corner)
        )
        if support is not None and not support[address]:
            return None, "absent_support"
        normal = np.asarray(field[address], dtype=np.float64)
        scale = np.max(np.abs(normal))
        if not np.isfinite(scale) or scale == 0.0:
            return None, "invalid_direction"
        normal = normal / scale
        normal = normal / np.linalg.norm(normal)
        components += weight * np.array(
            [normal[i] * normal[j] for i, j in DYAD_COMPONENTS]
        )

    zz, zy, zx, yy, yx, xx = components
    matrix = np.array(((zz, zy, zx), (zy, yy, yx), (zx, yx, xx)))
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if eigenvalues[-1] - eigenvalues[-2] <= RELATIVE_EIGENGAP * np.max(
        np.abs(eigenvalues)
    ):
        return None, "degenerate_top_eigenspace"
    return eigenvectors[:, -1], None


def trace_column(principal, seed_zyx, *, support=None) -> ColumnTrace:
    """Advance up to `STEPS` unit normal steps from `seed_zyx`, halting on first support refusal."""
    field = np.asarray(principal)
    if (
        field.ndim != 4
        or field.shape[-1] != 3
        or min(field.shape[:3]) < 1
        or field.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected a nonempty real [Z,Y,X,3] principal field")
    if support is not None:
        support = np.asarray(support)
        if support.dtype != np.bool_ or support.shape != field.shape[:3]:
            raise ValueError("Expected a Boolean [Z,Y,X] support mask")
    position = np.asarray(seed_zyx, dtype=np.float64)
    if position.shape != (3,):
        raise ValueError("Expected a ZYX seed coordinate")
    limit = np.array(field.shape[:3]) - 1
    empty = np.empty((0, 3), dtype=np.float64)
    if (
        not np.isfinite(position).all()
        or np.any(position < 0)
        or np.any(position > limit)
    ):
        return ColumnTrace(empty, empty.copy(), "seed_outside_volume", 0, None)
    axis, reason = dyad_axis(field, support, position)
    if reason is not None:
        return ColumnTrace(empty, empty.copy(), reason, 0, None)

    positions = [position.copy()]
    directions = []
    first_turn = None
    stop_step = None
    previous = None
    for step in range(STEPS):
        components, usable = orient_column_normal(axis, previous)
        if not usable:
            reason, stop_step = "invalid_direction", step
            break
        direction = np.asarray(components, dtype=np.float64)
        next_position = position + direction
        if np.any(next_position < 0) or np.any(next_position > limit):
            reason, stop_step = "step_outside_volume", step
            break
        if np.linalg.norm(next_position - position) <= 0.0:
            reason, stop_step = "zero_step", step
            break
        next_axis, reason = dyad_axis(field, support, next_position)
        if reason is not None:
            stop_step = step
            break
        if previous is not None and first_turn is None:
            before = previous / np.linalg.norm(previous)
            after = direction / np.linalg.norm(direction)
            angle = np.degrees(
                np.arccos(np.clip(np.sum(before * after), -1.0, 1.0))
            )
            if angle > 60.0:
                first_turn = step

        directions.append(direction)
        positions.append(next_position)
        position, previous, axis = next_position, direction, next_axis

    return ColumnTrace(
        np.asarray(positions, dtype=np.float64),
        np.asarray(directions, dtype=np.float64).reshape((-1, 3)),
        reason,
        stop_step,
        first_turn,
    )
