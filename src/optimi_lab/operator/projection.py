"""Affine constraints for a projection; dependent equalities must agree before rank reduction."""

import numpy as np

from optimi_lab.core.errors import refuse

__all__ = ['projection_equalities']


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
