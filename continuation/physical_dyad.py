"""Vectorized batched finite-dyad column scan with cross-product eigenvector refinement.

Provides a pure-NumPy vectorized multi-seed stepper (`finite_dyad_scan` and
`make_finite_dyad_scan`) matching `finite_columns.trace_column`'s support,
eigengap, bounds, and 60-degree turn gates, plus two-pass Rayleigh-quotient +
row-cross-product top-eigenvector refinement (`refine_principal_axis`).

Pure NumPy. Zero accelerator or network dependencies.
"""

from __future__ import annotations

import numpy as np

from continuation.finite_columns import (
    CORNERS,
    DYAD_COMPONENTS,
    RELATIVE_EIGENGAP,
    STEPS,
    orient_column_normal,
)

STOP_REASONS = (
    "complete",
    "seed_outside_volume",
    "absent_support",
    "invalid_direction",
    "degenerate_top_eigenspace",
    "step_outside_volume",
    "zero_step",
)
COMPLETE, SEED_OUTSIDE, ABSENT, INVALID, DEGENERATE, STEP_OUTSIDE, ZERO_STEP = (
    range(len(STOP_REASONS))
)

__all__ = [
    "ABSENT",
    "COMPLETE",
    "DEGENERATE",
    "INVALID",
    "SEED_OUTSIDE",
    "STEP_OUTSIDE",
    "STOP_REASONS",
    "ZERO_STEP",
    "finite_dyad_scan",
    "make_finite_dyad_scan",
    "refine_principal_axis",
]


def refine_principal_axis(
    matrix: np.ndarray,
    eigenvalues: np.ndarray,
    axes: np.ndarray,
    *,
    array_module=np,
) -> np.ndarray:
    """Refine top eigenvectors via shifted row cross products without altering the eigengap gate."""
    xp = array_module
    identity = xp.eye(3, dtype=matrix.dtype)
    midpoint = (
        eigenvalues[:, -2] + (eigenvalues[:, -1] - eigenvalues[:, -2]) / 2.0
    )

    def measure(vector):
        product = xp.sum(matrix * vector[:, None, :], axis=-1)
        value = xp.sum(vector * product, axis=-1)
        residual = xp.linalg.norm(product - value[:, None] * vector, axis=-1)
        return value, residual

    for _ in range(2):
        value, residual = measure(axes)
        shifted = matrix - value[:, None, None] * identity
        r0, r1, r2 = (shifted[:, index, :] for index in range(3))
        candidates = xp.stack(
            (xp.cross(r0, r1), xp.cross(r0, r2), xp.cross(r1, r2)), axis=1
        )
        norms = xp.linalg.norm(candidates, axis=-1)
        best = xp.argmax(norms, axis=-1)
        row_ids = xp.arange(matrix.shape[0])
        selected = candidates[row_ids, best]
        norm = norms[row_ids, best]
        candidate = selected / xp.where(norm > 0.0, norm, 1.0)[:, None]
        candidate_value, candidate_residual = measure(candidate)
        improved = (
            (norm > 0.0)
            & (candidate_value > midpoint)
            & (candidate_residual < residual)
        )
        axes = xp.where(improved[:, None], candidate, axes)
    return axes


def finite_dyad_scan(
    field: np.ndarray,
    support: np.ndarray | None,
    seeds: np.ndarray,
    *,
    steps: int = STEPS,
) -> dict[str, np.ndarray]:
    """Run vectorized `steps`-step finite-dyad column tracing over `(N, 3)` `seeds`."""
    field_arr = np.asarray(field, dtype=np.float64)
    if (
        field_arr.ndim != 4
        or field_arr.shape[-1] != 3
        or min(field_arr.shape[:3]) < 1
    ):
        raise ValueError("Expected a nonempty [Z,Y,X,3] principal field")
    if support is None:
        support_arr = np.ones(field_arr.shape[:3], dtype=bool)
    else:
        support_arr = np.asarray(support)
        if support_arr.dtype != np.bool_ or support_arr.shape != field_arr.shape[:3]:
            raise ValueError("Expected a Boolean [Z,Y,X] support mask")
    seeds_arr = np.asarray(seeds, dtype=np.float64)
    if seeds_arr.ndim != 2 or seeds_arr.shape[1] != 3:
        raise ValueError("Expected seeds of shape (N, 3)")

    n_seeds = seeds_arr.shape[0]
    if n_seeds == 0:
        return {
            "positions_zyx": np.zeros((0, steps + 1, 3), dtype=np.float64),
            "directions_zyx": np.zeros((0, steps, 3), dtype=np.float64),
            "seed_supported": np.zeros(0, dtype=bool),
            "steps": np.zeros(0, dtype=np.int32),
            "stop_reason": np.zeros(0, dtype=np.int32),
            "stop_step": np.zeros(0, dtype=np.int32),
            "first_turn_gt60": np.zeros(0, dtype=np.int32),
            "passes_original_style_gate": np.zeros(0, dtype=bool),
        }

    upper = np.asarray(field_arr.shape[:3], dtype=np.int32) - 1
    corners = np.asarray(CORNERS, dtype=np.int32)

    def containing(position: np.ndarray) -> np.ndarray:
        return np.all(
            np.isfinite(position) & (position >= 0.0) & (position <= upper),
            axis=-1,
        )

    def dyad(position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clipped = np.clip(
            np.where(np.isfinite(position), position, 0.0), 0.0, upper
        )
        lower = np.floor(clipped).astype(np.int32)
        fraction = clipped - lower
        addresses = np.minimum(lower[:, None, :] + corners[None, :, :], upper)
        z, y, x = (addresses[..., ax] for ax in range(3))
        raw = field_arr[z, y, x]
        weights = np.prod(
            np.where(corners[None, :, :], fraction[:, None, :], 1.0 - fraction[:, None, :]),
            axis=-1,
        )
        scale = np.max(np.abs(raw), axis=-1)
        usable = np.all(np.isfinite(raw), axis=-1) & (scale > 0.0)
        supported = support_arr[z, y, x]
        bad = (weights > 0.0) & (~supported | ~usable)
        first_bad = np.argmax(bad, axis=1)
        any_bad = np.any(bad, axis=1)
        first_supported = np.take_along_axis(
            supported, first_bad[:, None], axis=1
        )[:, 0]
        failed_corner = np.where(first_supported, INVALID, ABSENT)
        safe_scale = np.where(usable, scale, 1.0)
        normal = np.where(usable[..., None], raw, 0.0) / safe_scale[..., None]
        norm = np.linalg.norm(normal, axis=-1)
        normal = normal / np.where(usable, norm, 1.0)[..., None]
        six = [
            np.sum(weights * normal[..., left] * normal[..., right], axis=1)
            for left, right in DYAD_COMPONENTS
        ]
        zz, zy, zx, yy, yx, xx = six
        matrix = np.stack(
            (
                np.stack((zz, zy, zx), axis=-1),
                np.stack((zy, yy, yx), axis=-1),
                np.stack((zx, yx, xx), axis=-1),
            ),
            axis=-2,
        )
        values, axes = np.linalg.eigh(matrix)
        gap = values[:, -1] - values[:, -2]
        tied = gap <= RELATIVE_EIGENGAP * np.max(np.abs(values), axis=-1)
        reason_code = np.where(
            any_bad, failed_corner, np.where(tied, DEGENERATE, COMPLETE)
        )
        refined = refine_principal_axis(
            matrix, values, axes[:, :, -1], array_module=np
        )
        return refined, reason_code.astype(np.int32)

    axis, seed_reason = dyad(seeds_arr)
    seed_reason = np.where(
        containing(seeds_arr), seed_reason, SEED_OUTSIDE
    ).astype(np.int32)
    seed_supported = seed_reason == COMPLETE
    n_steps = np.zeros(n_seeds, dtype=np.int32)
    unset = np.full(n_seeds, -1, dtype=np.int32)
    stop_step = np.where(seed_supported, unset, n_steps)
    first_turn = unset.copy()
    position = seeds_arr.copy()
    previous = np.zeros_like(seeds_arr)
    reason = seed_reason.copy()

    saved_positions = np.zeros((n_seeds, steps, 3), dtype=np.float64)
    saved_directions = np.zeros((n_seeds, steps, 3), dtype=np.float64)

    for index in range(steps):
        live = reason == COMPLETE
        if index == 0:
            dir_parts, usable = orient_column_normal(axis.T, array_module=np)
        else:
            dir_parts, usable = orient_column_normal(
                axis.T, previous.T, array_module=np
            )
        direction = np.stack(dir_parts, axis=-1)
        next_position = position + direction
        next_axis, endpoint_reason = dyad(next_position)
        zero = np.linalg.norm(next_position - position, axis=-1) <= 0.0
        proposal_reason = np.where(
            ~usable,
            INVALID,
            np.where(
                ~containing(next_position),
                STEP_OUTSIDE,
                np.where(zero, ZERO_STEP, endpoint_reason),
            ),
        ).astype(np.int32)

        accepted = live & (proposal_reason == COMPLETE)
        stopped_here = live & (proposal_reason != COMPLETE)

        previous_norm = np.linalg.norm(previous, axis=-1)
        direction_norm = np.linalg.norm(direction, axis=-1)
        before = previous / np.where(previous_norm > 0.0, previous_norm, 1.0)[:, None]
        after = direction / np.where(direction_norm > 0.0, direction_norm, 1.0)[:, None]
        cosine = np.clip(np.sum(before * after, axis=-1), -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine))
        turn = accepted & (index > 0) & (first_turn < 0) & (angle > 60.0)

        position = np.where(accepted[:, None], next_position, position)
        axis = np.where(accepted[:, None], next_axis, axis)
        previous = np.where(accepted[:, None], direction, previous)
        reason = np.where(stopped_here, proposal_reason, reason)
        stop_step = np.where(stopped_here, np.int32(index), stop_step)
        n_steps = n_steps + accepted.astype(np.int32)
        first_turn = np.where(turn, np.int32(index), first_turn)

        saved_positions[:, index, :] = np.where(
            accepted[:, None], next_position, 0.0
        )
        saved_directions[:, index, :] = np.where(
            accepted[:, None], direction, 0.0
        )

    seed_col = np.where(seed_supported[:, None], seeds_arr, 0.0)[:, None, :]
    all_positions = np.concatenate((seed_col, saved_positions), axis=1)
    return {
        "positions_zyx": all_positions,
        "directions_zyx": saved_directions,
        "seed_supported": seed_supported,
        "steps": n_steps,
        "stop_reason": reason,
        "stop_step": stop_step,
        "first_turn_gt60": first_turn,
        "passes_original_style_gate": (n_steps == steps)
        & (reason == COMPLETE)
        & (first_turn < 0),
    }


def make_finite_dyad_scan(*, steps: int = STEPS):
    """Return a reusable batched `trace(field, support, seeds)` callable."""

    def trace(field: np.ndarray, support: np.ndarray | None, seeds: np.ndarray):
        return finite_dyad_scan(field, support, seeds, steps=steps)

    return trace
