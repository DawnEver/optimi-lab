"""Row admission for staged restoration over the shared active-set QP."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator.projection import projection_equalities
from optimi_lab.operator.qp import active_set_qp

__all__ = ['RestorationRows']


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
    result = active_set_qp(
        h,
        np.concatenate((np.zeros(n), np.ones(m))),
        a_eq=a_eq,
        b_eq=b_eq,
        a_in=np.vstack((box, hinges, nonnegative)),
        b_in=np.concatenate((upper, -lower, hold - rows.residual, -rows.residual[soft], np.zeros(m))),
        x0=np.concatenate((np.zeros(n), rows.residual[soft])),
        tolerance=atol,
    )
    return result.x[:n] if result.feasible else None
