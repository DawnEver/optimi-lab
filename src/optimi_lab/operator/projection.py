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
    soft_a_in: np.ndarray | None = None,
    soft_b_in: np.ndarray | None = None,
    soft_weights: np.ndarray | None = None,
    atol: float = 1e-10,
) -> QPSolution:
    """Minimize a quadratic in a box: prefer exact targets, then their original residual bands.

    Supply all three soft arguments to add ``0.5 * sum(soft_weights * max(soft_a_in @ x - soft_b_in, 0)**2)``.
    Zero weights and constant penalties do not affect the minimizer.
    The lift prices only violations and never relaxes a hard row or bound.
    A soft equality ``a @ x = b`` is the pair ``(a, b)``, ``(-a, -b)`` with the same weight on both rows:
    exactly one hinge contributes away from the target. Rescaling a row and its limit by a positive factor
    preserves the penalty if its weight is divided by the square of that factor.

    Inequality multipliers follow the upper box, lower box, fixed halfspaces, upper and lower target rows.
    Internal slack variables and their multipliers are not returned. Solver refusals propagate;
    a failed numerical iteration does not establish infeasibility.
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
    original_rows = len(inequalities)
    soft, soft_limits, prices = _soft_halfspaces(n, soft_a_in, soft_b_in, soft_weights)
    lifted = None
    m = len(soft)
    if m:
        quadratic, linear = np.asarray(h, dtype=float), np.asarray(g, dtype=float)
        if (
            quadratic.shape != (n, n)
            or linear.shape != (n,)
            or not np.isfinite(quadratic).all()
            or not np.isfinite(linear).all()
        ):
            refuse('soft projection needs a finite quadratic matrix and linear vector matching the decision variables')
        # Solve and check the slack in row-scaled units. The transformed prices preserve the original objective.
        scale = np.maximum(np.max(np.abs(soft), axis=1, initial=0.0), np.abs(soft_limits))
        scale[scale == 0.0] = 1.0
        soft, soft_limits = soft / scale[:, None], soft_limits / scale
        with np.errstate(over='ignore', under='ignore'):
            prices = (prices * scale) * scale
        if np.any(~np.isfinite(prices) | (prices <= 0.0)):
            refuse('soft projection row-scaled prices are not representable; supply representable weighted residuals')
        h_lift = np.pad(quadratic, ((0, m), (0, m)))
        h_lift[n:, n:] = np.diag(prices)
        g_lift = np.pad(linear, (0, m))
        lifted = np.vstack((np.pad(inequalities, ((0, 0), (0, m))), np.column_stack((soft, -np.eye(m)))))

    def original_residual(x: np.ndarray, width: np.ndarray) -> float:
        return float(
            np.max(
                np.concatenate((lo - x, x - hi, hard @ x - limits_in, np.abs(a @ x - b) - width)),
                initial=0.0,
            )
        )

    def hinge(x: np.ndarray) -> np.ndarray:
        return np.maximum(soft @ x - soft_limits, 0.0)

    def solve(width: np.ndarray) -> QPSolution:
        limits = np.concatenate((hi, -lo, limits_in, b + width, -b + width))
        if lifted is None:
            return active_set_qp(h, g, a_in=inequalities, b_in=limits, tolerance=atol)
        start, spent = np.zeros(n), 0
        if np.any(-limits > atol):
            # Phase I must see only the original rows: even large, legal soft slacks must not affect feasibility.
            witness = active_set_qp(np.eye(n), start, a_in=inequalities, b_in=limits, tolerance=atol)
            if not witness.feasible:
                return witness
            if witness.x.shape != (n,) or not np.isfinite(witness.x).all():
                refuse('soft projection phase-one witness must be finite and match the decision vector; inspect the QP')
            if np.any(inequalities @ witness.x - limits > atol):
                return witness
            start, spent = witness.x, witness.iterations
        slack = hinge(start)
        found = active_set_qp(
            h_lift,
            g_lift,
            a_in=lifted,
            b_in=np.concatenate((limits, soft_limits)),
            x0=np.concatenate((start, slack)),
            tolerance=atol,
        )
        if not found.feasible:
            # A witnessed original system always admits the lift: s = max(A*x - b, 0).
            refuse(f'the soft projection solver lost a feasible start at atol={atol:g}; inspect the lifted QP solve')
        x = found.x[:n]
        residual = original_residual(x, width)
        if not residual <= atol:
            refuse(
                f'soft projection lost its original witness (residual {residual:g}, atol={atol:g}); inspect the QP solve'
            )
        error = np.max(np.abs(hinge(x) - found.x[n:]), initial=0.0)
        if not error <= atol:
            refuse(
                f'soft hinge slack does not price only the violation (scaled error {error:g}, atol={atol:g}); '
                'inspect the lifted QP solve'
            )
        return QPSolution(
            x, found.multipliers_eq, found.multipliers_in[:original_rows], found.feasible, spent + found.iterations
        )

    exact = solve(np.zeros_like(widths))

    if exact.feasible and original_residual(exact.x, np.zeros_like(widths)) <= atol:
        return exact
    band = solve(widths) if np.any(widths) else exact
    if band.feasible and not (residual := original_residual(band.x, widths)) <= atol:
        refuse(
            f'no bounded projection witness found within the original residual bands and bounds '
            f'(residual {residual:g}, atol={atol:g}); inspect the original rows and solver accuracy'
        )
    return band


def _soft_halfspaces(
    n: int, rows: np.ndarray | None, limits: np.ndarray | None, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows is None and limits is None and weights is None:
        return np.empty((0, n)), np.empty(0), np.empty(0)
    if rows is None or limits is None or weights is None:
        refuse('soft projection halfspaces require rows, upper limits and weights together')
    a, b, prices = (np.asarray(value, dtype=float) for value in (rows, limits, weights))
    if a.ndim != 2 or a.shape[1] != n or b.shape != (len(a),) or prices.shape != b.shape:
        refuse('soft projection halfspaces need one upper limit and weight per row')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        refuse('soft projection halfspaces and their limits must be finite')
    if not np.isfinite(prices).all() or np.any(prices < 0):
        refuse('soft weights must be finite and nonnegative')
    # A zero direction contributes only an additive constant, which the
    # minimizer and returned hard-row multipliers do not depend on.
    on = (prices > 0) & np.any(a != 0.0, axis=1)
    return a[on], b[on], prices[on]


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
