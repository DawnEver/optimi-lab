"""Feasible objective models for the staged projection driver."""

from collections.abc import Callable

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator.qp import active_set_qp

__all__ = []

_Objective = Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray | None]]


def _objective_model(objective: _Objective, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    value, slope, curvature = objective(x.copy())
    g = np.array(slope, dtype=float)
    h = np.eye(x.size) if curvature is None else np.array(curvature, dtype=float)
    if not np.isfinite(value) or g.shape != x.shape or not np.isfinite(g).all():
        refuse('projection objective needs a finite value and gradient with one entry per coordinate')
    if h.shape != (x.size, x.size) or not np.isfinite(h).all() or not np.array_equal(h, h.T):
        refuse('projection objective curvature must be finite, square and symmetric')
    scale = float(np.max(np.abs(h)))
    roundoff = np.finfo(float).eps * x.size
    # PSD is a scale-invariant admission check, separate from the QP's ridge.
    eigen_floor = float(np.linalg.eigvalsh(h / scale)[0]) if scale else 0.0
    if eigen_floor < -roundoff:
        refuse('projection objective curvature must be positive semidefinite')
    # Add only the curvature missing from the common QP's working null space.
    floor = eigen_floor * scale
    target = 8.0 * roundoff * max(1.0, scale)
    if floor < target:
        with np.errstate(over='ignore'):
            h += (target - floor) * np.eye(x.size)
        if not np.isfinite(h).all():
            refuse('QP-regularized projection curvature is outside the finite range; rescale the objective')
    return float(value), g, h


def _objective_direction(
    h: np.ndarray,
    g: np.ndarray,
    *,
    jacobian: np.ndarray,
    residual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    affine: tuple[np.ndarray, np.ndarray] | None,
    atol: float,
) -> np.ndarray | None:
    identity = np.eye(g.size)
    a_eq, b_eq = (None, None) if affine is None else affine
    result = active_set_qp(
        h,
        g,
        a_eq=a_eq,
        b_eq=b_eq,
        a_in=np.vstack((identity, -identity, jacobian)),
        b_in=np.concatenate((upper, -lower, -residual)),
        tolerance=atol,
    )
    return result.x if result.feasible else None
