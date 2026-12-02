"""Affine constraints for a projection; dependent equalities must agree before rank reduction."""

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator.qp import QPSolution, active_set_qp

__all__ = ['bounded_projection', 'projection_equalities']


def bounded_projection(
    h: np.ndarray,
    g: np.ndarray,
    *,
    rows: np.ndarray,
    rhs: np.ndarray,
    tolerance: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    a_in: np.ndarray | None = None,
    b_in: np.ndarray | None = None,
    atol: float = 1e-10,
) -> QPSolution:
    """Minimize one quadratic in a box: prefer exact targets, then their original residual bands.

    Inequality multipliers follow the upper box, lower box, fixed halfspaces, upper and lower target rows.
    Solver refusals propagate; a failed numerical iteration does not establish infeasibility.
    """
    a, b, widths, lo, hi = (np.asarray(value, dtype=float) for value in (rows, rhs, tolerance, lower, upper))
    n = np.size(g)
    if a.ndim != 2 or a.shape[1] != n or b.shape != (len(a),) or widths.shape != b.shape:
        refuse('each projection target needs one row, right-hand side and residual band')
    if lo.shape != (n,) or hi.shape != (n,) or np.any(lo > hi):
        refuse('projection bounds must be ordered and match the decision vector')
    if not all(np.isfinite(v).all() for v in (a, b, widths, lo, hi, atol)) or np.any(widths < 0) or atol < 0:
        refuse('projection data must be finite and tolerances nonnegative')
    hard = np.empty((0, n)) if a_in is None else np.asarray(a_in, dtype=float)
    limits_in = np.empty(0) if b_in is None else np.asarray(b_in, dtype=float)
    if hard.ndim != 2 or hard.shape[1] != n or limits_in.shape != (len(hard),):
        refuse('projection halfspaces need one row per upper limit')
    if not np.isfinite(hard).all() or not np.isfinite(limits_in).all():
        refuse('projection halfspaces and their limits must be finite')
    inequalities = np.vstack((np.eye(n), -np.eye(n), hard, a, -a))

    def solve(width: np.ndarray) -> QPSolution:
        limits = np.concatenate((hi, -lo, limits_in, b + width, -b + width))
        return active_set_qp(h, g, a_in=inequalities, b_in=limits, tolerance=atol)

    exact = solve(np.zeros_like(widths))

    def qualified(solution: QPSolution, width: np.ndarray) -> bool:
        x = solution.x
        return bool(
            np.all(lo - x <= atol)
            and np.all(x - hi <= atol)
            and np.all(hard @ x - limits_in <= atol)
            and np.all(np.abs(a @ x - b) - width <= atol)
        )

    if exact.feasible and qualified(exact, np.zeros_like(widths)):
        return exact
    band = solve(widths) if np.any(widths) else exact
    if band.feasible and not qualified(band, widths):
        refuse('no bounded projection witness found within the original residual bands and bounds')
    return band


def projection_equalities(rows: np.ndarray, rhs: np.ndarray, *, atol: float) -> tuple[np.ndarray, np.ndarray]:
    """Return equivalent orthonormal rows; refuse an inconsistent affine system in original residual units."""
    a = np.asarray(rows, dtype=float)
    b = np.asarray(rhs, dtype=float)
    if a.ndim != 2 or b.shape != (a.shape[0],):
        msg = 'projection requires a matrix and one right-hand side per hard equality'
        refuse(msg)
    if not np.isfinite(atol) or atol < 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        msg = 'hard equality data must be finite and the residual tolerance nonnegative'
        refuse(msg)
    # Rank compares directions, not the units used to state each equality.
    scale = np.max(np.abs(a), axis=1, initial=0.0)
    scale[scale == 0.0] = 1.0
    with np.errstate(over='ignore'):
        scaled_rhs = b / scale
    if not np.isfinite(scaled_rhs).all():
        refuse('hard equality right-hand side exceeds the representable row scale')
    u, s, vt = np.linalg.svd(a / scale[:, None], full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * max(a.shape) * s.max(initial=0.0)))
    rows_out = vt[:rank]
    left = u[:, :rank].T
    rhs_out = (left @ scaled_rhs) / s[:rank]
    # Judge the witness the caller can reconstruct, not U @ U.T @ scaled_rhs:
    # the two paths round differently, which matters in the original row units.
    previous = np.inf
    while True:
        with np.errstate(over='ignore', invalid='ignore'):
            residual = b - a @ (rows_out.T @ rhs_out)
            largest = np.max(np.abs(residual), initial=0.0)
            if largest <= atol:
                return rows_out, rhs_out
            if not np.isfinite(largest) or largest >= previous:
                refuse('no hard QP equality witness found at the requested residual tolerance')
            previous = largest
            rhs_out = rhs_out + (left @ (residual / scale)) / s[:rank]
