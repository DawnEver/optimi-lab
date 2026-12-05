"""Row admission for staged restoration over the shared active-set QP."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from itertools import product
from types import MappingProxyType

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator import restoration_trial as _trial
from optimi_lab.operator.projection import projection_equalities
from optimi_lab.operator.qp import active_set_qp
from optimi_lab.operator.restoration_objective import _Objective, _objective_direction, _objective_model

__all__ = ['ProjectionResult', 'ProjectionStop', 'RestorationRows', 'staged_projection']


@dataclass(frozen=True, slots=True, init=False)
class RestorationRows:
    """One snapshot of inequality residuals, positive where violated, and their Jacobian.

    Each row owns one or more stable member names; grouping does not change their identities.
    A physical hard row never inherits a shortfall allowance. Mark it independently of which
    affine rows the caller holds in a particular QP. Arrays are copied from the callback.
    """

    members: tuple[tuple[str, ...], ...]
    residual: np.ndarray
    jacobian: np.ndarray
    hard: np.ndarray

    def __init__(
        self,
        members: tuple[tuple[str, ...], ...],
        residual: np.ndarray,
        jacobian: np.ndarray,
        *,
        hard: np.ndarray | None = None,
    ) -> None:
        if any(isinstance(group, str) for group in members):
            refuse('a restoration row needs a group of stable member names, not a string')
        groups = tuple(tuple(group) for group in members)
        names = tuple(name for group in groups for name in group)
        if any(not group for group in groups) or any(not isinstance(name, str) or not name.strip() for name in names):
            refuse('each restoration row needs at least one nonblank stable member name')
        if len(set(names)) != len(names):
            refuse('each restoration member must occur once in the row snapshot')
        count = len(groups)
        values, slopes = np.array(residual, dtype=float), np.array(jacobian, dtype=float)
        mask = np.zeros(count, dtype=bool) if hard is None else np.array(hard)
        if (
            values.shape != (count,)
            or slopes.ndim != 2
            or slopes.shape[0] != count
            or mask.shape != (count,)
            or mask.dtype != np.dtype(bool)
        ):
            refuse('restoration needs one residual, one Jacobian row and one Boolean hard flag per member group')
        if not np.isfinite(values).all() or not np.isfinite(slopes).all():
            refuse('restoration requires finite residuals and Jacobian entries')
        for array in (values, slopes, mask):
            array.setflags(write=False)
        object.__setattr__(self, 'members', groups)
        object.__setattr__(self, 'residual', values)
        object.__setattr__(self, 'jacobian', slopes)
        object.__setattr__(self, 'hard', mask)


def _baseline_allowances(rows: RestorationRows) -> Mapping[str, float]:
    return MappingProxyType({
        name: 0.0 if hard else max(0.0, float(residual))
        for group, residual, hard in zip(rows.members, rows.residual, rows.hard, strict=True)
        for name in group
    })


def _row_allowances(rows: RestorationRows, baseline: Mapping[str, float]) -> np.ndarray:
    return np.array([
        0.0 if hard else min(baseline.get(name, 0.0) for name in group)
        for group, hard in zip(rows.members, rows.hard, strict=True)
    ])


def _restore_direction(
    rows: RestorationRows,
    allowance: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    equalities: tuple[np.ndarray, np.ndarray] | None = None,
    atol: float = 1e-10,
) -> np.ndarray | None:
    """Solve one linearized restoration QP; zero-width move bounds hold inactive coordinates."""
    n = rows.jacobian.shape[1]
    needs_repair = rows.residual > atol
    soft = needs_repair & ~rows.hard
    m = int(np.count_nonzero(soft))
    hold = np.where(soft, allowance, 0.0)
    # Price each positive shortfall by its own nonnegative slack. The allowance,
    # held rows and physical rows are separate hard constraints on the actual step.
    identity = np.eye(n)
    box = np.pad(np.vstack((identity, -identity, rows.jacobian)), ((0, 0), (0, m)))
    hinges = np.column_stack((rows.jacobian[soft], -np.eye(m)))
    nonnegative = np.pad(-np.eye(m), ((0, 0), (n, 0)))
    a_eq, b_eq = None, None
    if equalities is not None:
        a_eq, b_eq = projection_equalities(*equalities, atol=atol)
        a_eq = np.pad(a_eq, ((0, 0), (0, m)))
    # A small proximal term makes ties select the least movement and satisfies
    # the shared solver's positive-curvature contract on any working null space.
    h = 1e-6 * np.eye(n + m)
    prices = np.array([len(group) for group, active in zip(rows.members, soft, strict=True) if active])
    result = active_set_qp(
        h,
        np.concatenate((np.zeros(n), prices)),
        a_eq=a_eq,
        b_eq=b_eq,
        a_in=np.vstack((box, hinges, nonnegative)),
        b_in=np.concatenate((upper, -lower, hold - rows.residual, -rows.residual[soft], np.zeros(m))),
        x0=np.concatenate((np.zeros(n), rows.residual[soft])),
        tolerance=atol,
    )
    return result.x[:n] if result.feasible else None


class ProjectionStop(StrEnum):
    """Why projection stopped; STATIONARY is feasibility plus no remaining stage direction."""

    FEASIBLE = 'feasible'
    STATIONARY = 'stationary'
    SHORTFALL_STATIONARY = 'shortfall_stationary'
    STALLED = 'stalled'
    CAPPED = 'capped'
    DEADLINE = 'deadline'


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Last accepted point, number of QP steps attempted, and stop reason."""

    x: np.ndarray
    steps: int
    stop: ProjectionStop


def staged_projection(
    rows: Callable[[np.ndarray], RestorationRows],
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    stages: Sequence[Sequence[int]],
    baseline: np.ndarray | None = None,
    equalities: tuple[np.ndarray, np.ndarray] | None = None,
    objective: _Objective | None = None,
    atol: float = 1e-10,
    radius: float = 1.0,
    max_steps: int = 50,
    max_backtracks: int = 20,
    seconds: float | None = None,
    max_corrections: int = 3,
    normalize: Callable[[np.ndarray], np.ndarray] | None = None,
    objective_on_shortfall: bool = False,
) -> ProjectionResult:
    """Restore feasibility using ordered subsets, then optionally minimize an objective.

    *baseline* is the immutable original point used only to establish nonlinear
    shortfall allowances. It can lie outside the current move box. A hard row
    never gets such an allowance. An affine equality must already hold at *x0*
    and is preserved by the directions and independently checked on each trial.
    *objective* returns value, gradient and optional PSD curvature. It is only
    evaluated on points that already satisfy all nonlinear and affine rows by default.
    *objective_on_shortfall* explicitly permits one objective pass after exhausted
    restoration, never making any member worse than the last accepted snapshot.
    *max_corrections* bounds normal corrections before backtracking; zero skips them.
    Optional *normalize* maps each trial before admission, without relaxing any held coordinate or bound.
    """
    x, lo, hi = (np.array(value, dtype=float) for value in (x0, lower, upper))
    n = x.size
    if (
        not n
        or x.shape != (n,)
        or lo.shape != x.shape
        or hi.shape != x.shape
        or not np.isfinite(x).all()
        or not np.all((lo <= x) & (x <= hi))
    ):
        refuse('staged projection needs a finite nonempty start inside its ordered bounds')
    if not np.isfinite(atol) or atol < 0.0 or not np.isfinite(radius) or radius <= 0.0:
        refuse('staged projection needs a finite nonnegative tolerance and positive finite move radius')
    if any(type(limit) is not int or limit < 0 for limit in (max_steps, max_backtracks, max_corrections)):
        refuse('staged projection needs nonnegative integer limits on steps, backtracks and corrections')
    if seconds is not None and (not np.isfinite(seconds) or seconds < 0.0):
        refuse('staged projection needs a nonnegative finite time allowance')
    subsets = _trial._ordered_subsets(stages, n)

    original = x.copy() if baseline is None else np.array(baseline, dtype=float)
    if original.shape != x.shape or not np.isfinite(original).all():
        refuse('the original restoration baseline must be finite and match the start shape')
    equalities, affine = _trial._held_affine_basis(x, equalities, atol)

    snapshot = partial(_trial._snapshot, rows, n)
    expired = _trial._deadline(seconds)
    steps = 0

    if expired():
        return ProjectionResult(x, steps, ProjectionStop.DEADLINE)
    current = snapshot(x)
    fixed_allowance = _baseline_allowances(current if np.array_equal(original, x) else snapshot(original))
    model = None
    stationary: list[set[int]] = []
    passes = (False, True) if objective_on_shortfall and objective is not None else (False,)
    compromise_started = False
    for compromise, indices in product(passes, subsets):
        if compromise and not compromise_started:
            if np.all(current.residual <= atol) or np.any(
                current.residual > _row_allowances(current, fixed_allowance) + atol
            ):
                break
            compromise_started = True
        free = np.zeros(n, dtype=bool)
        free[list(indices)] = True
        while True:
            if expired():
                return ProjectionResult(x, steps, ProjectionStop.DEADLINE)
            feasible = bool(np.all(current.residual <= atol))
            optimizing = objective is not None and (feasible or compromise)
            objective_limit = (
                _trial._intersect_allowances(_baseline_allowances(current), fixed_allowance)
                if compromise and not feasible
                else {}
            )
            if feasible and objective is None:
                return ProjectionResult(x, steps, ProjectionStop.FEASIBLE)
            if steps >= max_steps:
                return ProjectionResult(x, steps, ProjectionStop.CAPPED)
            with np.errstate(over='ignore'):
                down = np.where(free, np.maximum(lo - x, -radius), 0.0)
                up = np.where(free, np.minimum(hi - x, radius), 0.0)
            if optimizing and objective is not None:
                model = _objective_model(objective, x) if model is None else model
                if expired():
                    break
                before, gradient, curvature = model
                step = _objective_direction(
                    curvature,
                    gradient,
                    jacobian=current.jacobian,
                    residual=current.residual - _row_allowances(current, objective_limit),
                    lower=down,
                    upper=up,
                    affine=affine,
                    atol=atol,
                )
                predicted = 0.0 if step is None else float(-(gradient @ step))
            else:
                step = _restore_direction(
                    current, _row_allowances(current, fixed_allowance), down, up, equalities=affine, atol=atol
                )
                before = _trial._shortfall(current.residual, current.members)
                predicted = (
                    0.0
                    if step is None
                    else before - _trial._shortfall(current.residual + current.jacobian @ step, current.members)
                )
            steps += 1
            if expired():
                break
            if step is None or not (np.abs(step).max() > atol):
                if optimizing and step is not None:
                    stationary.append(set(indices))
                break
            if not predicted > atol:
                break
            for attempt in range(max_backtracks + 1):
                if expired():
                    return ProjectionResult(x, steps, ProjectionStop.DEADLINE)
                fraction = 0.5**attempt
                admitted = _trial._admitted_trial(
                    x,
                    fraction * step,
                    bounds=(lo, hi),
                    moves=(down, up),
                    equalities=equalities,
                    affine=affine,
                    snapshot=snapshot,
                    allowance=lambda row, limits=(objective_limit if optimizing else fixed_allowance): _row_allowances(
                        row, limits
                    ),
                    expired=expired,
                    atol=atol,
                    max_corrections=max_corrections,
                    normalize=normalize,
                )
                if admitted is None:
                    continue
                trial, updated = admitted
                candidate_model = _objective_model(objective, trial) if optimizing and objective is not None else None
                after = (
                    _trial._shortfall(updated.residual, updated.members)
                    if candidate_model is None
                    else candidate_model[0]
                )
                if not expired() and before - after >= 1e-4 * fraction * predicted:
                    x, current, model = trial, updated, candidate_model
                    stationary.clear()
                    break
            else:
                break
    covered = all(any(checked.issuperset(indices) for checked in stationary) for indices in subsets)
    stop = ProjectionStop.STALLED
    if covered:
        stop = ProjectionStop.STATIONARY if np.all(current.residual <= atol) else ProjectionStop.SHORTFALL_STATIONARY
    return ProjectionResult(x, steps, ProjectionStop.DEADLINE if expired() else stop)
