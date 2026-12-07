"""Cell arrays at the design-domain boundary: frozen, shaped and range-checked before a domain holds them.

A caller's array becomes a read-only copy (:func:`frozen`); a per-cell vector must be finite and positive
(:func:`positive_vector`), a passive mask one entry per cell (:func:`passive_mask`); an index array names only
existing cells or nodes (:func:`indices`), and an adjacency joins distinct cells at most once
(:func:`adjacent_cells`). Each refuses with the shape or the entry that is wrong.
"""

from __future__ import annotations

import numpy as np

from optimi_lab.core.errors import refuse

__all__ = ['adjacent_cells', 'frozen', 'indices', 'passive_mask', 'positive_vector']


def frozen(value, dtype, shape_head: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.array(value, dtype=dtype)
    if shape_head is not None and array.shape[: len(shape_head)] != shape_head:
        refuse(f'expected an array of leading shape {shape_head}, got {array.shape}')
    array.setflags(write=False)
    return array


def positive_vector(value: np.ndarray, count: int, what: str) -> np.ndarray:
    array = frozen(value, float)
    if array.shape != (count,):
        refuse(f'{what} must be one-dimensional with {count} entries; got {array.shape}')
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        refuse(f'{what} must be finite and positive')
    return array


def passive_mask(value: np.ndarray | None, count: int, what: str) -> np.ndarray:
    mask = frozen(np.zeros(count, bool) if value is None else value, bool)
    if mask.shape != (count,):
        refuse(f'{what} mask must have one entry per cell; expected ({count},), got {mask.shape}')
    return mask


def indices(value: np.ndarray, count: int, what: str, *, entity: str = 'cell', pairs: bool = False) -> np.ndarray:
    indices = np.asarray(value)
    if pairs and indices.shape == (0,):
        indices = indices.reshape(0, 2)
    if (pairs and (indices.ndim != 2 or indices.shape[1] != 2)) or (not pairs and indices.ndim != 1):
        shape = '(k, 2)' if pairs else '(k,)'
        refuse(f'{what} must have shape {shape}; got {indices.shape}')
    if indices.size:
        if not np.issubdtype(indices.dtype, np.integer):
            refuse(f'{what} must contain integer {entity} indices')
        if indices.min() < 0 or indices.max() >= count:
            refuse(f'{what} names a {entity} outside 0..{count - 1}')
    return frozen(indices, int)


def adjacent_cells(value: np.ndarray, count: int) -> np.ndarray:
    adjacency = indices(value, count, 'adjacency', pairs=True)
    loops = np.flatnonzero(adjacency[:, 0] == adjacency[:, 1])
    if loops.size:
        row = loops[0]
        refuse(f'adjacency row {row} is a self-loop at cell {adjacency[row, 0]}')
    # Check unordered pairs without changing their stored orientation or the order of the face measures.
    pairs, multiplicity = np.unique(np.sort(adjacency, axis=1), axis=0, return_counts=True)
    repeated = pairs[multiplicity > 1]
    if repeated.size:
        left, right = repeated[0]
        refuse(f'adjacency repeats the pair of cells {left} and {right}')
    return adjacency
