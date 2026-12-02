"""Affine constraints for a projection; dependent equalities must agree before rank reduction."""

import numpy as np


def projection_equalities(rows: np.ndarray, rhs: np.ndarray, *, atol: float) -> tuple[np.ndarray, np.ndarray]:
    """Return equivalent orthonormal rows; refuse an inconsistent affine system in original residual units."""
    a = np.asarray(rows, dtype=float)
    b = np.asarray(rhs, dtype=float)
    if a.ndim != 2 or b.shape != (a.shape[0],):
        msg = 'projection requires a matrix and one right-hand side per hard equality'
        raise ValueError(msg)
    if not np.isfinite(atol) or atol < 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        msg = 'hard equality data must be finite and the residual tolerance nonnegative'
        raise ValueError(msg)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * max(a.shape) * s.max(initial=0.0)))
    basis = u[:, :rank]
    coords = basis.T @ b
    if np.max(np.abs(b - basis @ coords), initial=0.0) > atol:
        msg = 'the hard QP equalities are inconsistent'
        raise ValueError(msg)
    return vt[:rank], coords / s[:rank]
