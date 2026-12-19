"""Actual trial admission and bounded second-order correction."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator.projection import projection_equalities
from optimi_lab.operator.qp import active_set_qp

if TYPE_CHECKING:
    from optimi_lab.operator.restoration import RestorationRows

__all__ = []


def _ordered_subsets(stages: Sequence[Sequence[int]], width: int) -> tuple[tuple[int, ...], ...]:
    subsets = tuple(tuple(indices) for indices in stages)
    for indices in subsets:
        if (
            not indices
            or any(type(i) is not int or not 0 <= i < width for i in indices)
            or len(set(indices)) != len(indices)
        ):
            refuse('staged projection needs nonempty subsets of distinct in-range coordinate indices')
    if not subsets:
        refuse('staged projection needs at least one free-coordinate subset')
    return subsets


def _held_affine_basis(
    x: np.ndarray, equalities: tuple[np.ndarray, np.ndarray] | None, atol: float
) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
    if equalities is None:
        return None, None
    a, b = (np.array(value, dtype=float) for value in equalities)
    orthogonal, _ = projection_equalities(a, b, atol=atol)
    if a.shape[1] != x.size or not np.all(np.abs(a @ x - b) <= atol):
        refuse('held affine equalities must hold at the restoration start; supply an affine-feasible seed')
    return (a, b), (orthogonal, np.zeros(len(orthogonal)))


def _shortfall(residual: np.ndarray, members: tuple[tuple[str, ...], ...]) -> float:
    # Counting original names makes the L1 merit invariant to deduping equal rows.
    merit = sum(len(group) * max(0.0, float(value)) for group, value in zip(members, residual, strict=True))
    if not np.isfinite(merit):
        refuse('staged restoration merit is outside the finite range; rescale the residuals')
    return float(merit)


def _snapshot(rows: Callable[[np.ndarray], RestorationRows], width: int, point: np.ndarray) -> RestorationRows:
    found = rows(point.copy())
    if found.jacobian.shape[1] != width:
        refuse('each restoration Jacobian must have one column per design coordinate')
    return found


def _intersect_allowances(current: Mapping[str, float], original: Mapping[str, float]) -> dict[str, float]:
    return {name: min(value, original.get(name, 0.0)) for name, value in current.items()}


def _deadline(seconds: float | None) -> Callable[[], bool]:
    started = time.monotonic()
    return lambda: seconds is not None and time.monotonic() - started >= seconds


def _admitted_trial(
    x: np.ndarray,
    step: np.ndarray,
    *,
    bounds: tuple[np.ndarray, np.ndarray],
    moves: tuple[np.ndarray, np.ndarray],
    equalities: tuple[np.ndarray, np.ndarray] | None,
    affine: tuple[np.ndarray, np.ndarray] | None,
    snapshot: Callable[[np.ndarray], RestorationRows],
    allowance: Callable[[RestorationRows], np.ndarray | float],
    expired: Callable[[], bool],
    atol: float,
    max_corrections: int,
    normalize: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, RestorationRows] | None:
    """Try a model step, permitting a bounded normal correction before backtracking."""
    lo, hi = bounds
    down, up = moves
    fixed = (down == 0.0) & (up == 0.0)
    radius = float(np.max(np.abs(step)))
    with np.errstate(over='ignore'):
        trial = x + np.where(fixed, 0.0, step)
    for attempt in range(max_corrections + 1):
        if expired() or not np.isfinite(trial).all() or not np.all((lo <= trial) & (trial <= hi)):
            break
        if normalize is not None:
            trial = np.array(normalize(trial.copy()), dtype=float)
            if trial.shape != x.shape or not np.isfinite(trial).all() or not np.all((lo <= trial) & (trial <= hi)):
                break
        if expired() or np.any(trial[fixed] != x[fixed]):
            break
        if equalities is not None and not np.all(np.abs(equalities[0] @ trial - equalities[1]) <= atol):
            break
        with np.errstate(over='ignore'):
            move = trial - x
        if not np.all((down - atol <= move) & (move <= up + atol)):
            break
        updated = snapshot(trial)
        if expired():
            break
        limit = allowance(updated)
        if np.all(updated.residual <= limit + atol):
            return trial, updated
        if attempt == max_corrections:
            break
        lower = np.maximum(down - move, -radius - (move - step))
        upper = np.minimum(up - move, radius - (move - step))
        lower[fixed] = upper[fixed] = 0.0
        if np.any(lower > upper):
            break
        a_eq, b_eq = (None, None) if affine is None else affine
        identity = np.eye(x.size)
        result = active_set_qp(
            identity,
            np.zeros(x.size),
            a_eq=a_eq,
            b_eq=b_eq,
            a_in=np.vstack((identity, -identity, updated.jacobian)),
            b_in=np.concatenate((upper, -lower, limit - updated.residual)),
            tolerance=atol,
        )
        if not result.feasible:
            break
        with np.errstate(over='ignore'):
            trial += np.where(fixed, 0.0, result.x)
    return None
