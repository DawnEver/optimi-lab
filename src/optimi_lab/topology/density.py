"""Design variables -> physical density: tie, FILTER, PROJECT, hold passive cells -- with the exact adjoint.

``z`` (design variables) -> ``x = expand(z)`` (one per cell, :class:`~.domain.DesignDomain`; a passive
``solid``/``void`` cell is no variable and enters at 1/0, so its neighbors filter its declared state) -> FILTER
``x~`` -> PROJECTION ``x^ = (tanh(b eta) + tanh(b (x~ - eta))) / (tanh(b eta) + tanh(b (1 - eta)))``
(smoothed Heaviside; ``b`` raised by continuation) -> passive cells held at 1/0 (zero slope). The
physics reads ``x^``; :meth:`DesignChain.pull_back` carries ``d f / d x^`` back to ``d f / d z``.

Two filters, both LINEAR and both with a radius in the domain's length unit:

* :class:`DensityFilter` -- cone weights ``w_ij = max(0, r - |c_i - c_j|) V_j``, rows normalized
  (Bruns and Tortorelli 2001; Bourdin 2001). *void_padding* normalizes every row by the largest row sum,
  as if the domain sat in void (Clausen and Andreassen 2017), so a boundary cell does not filter to 1.
* :class:`HelmholtzFilter` -- the PDE filter ``-r_h^2 lap x~ + x~ = x`` with ``r_h = r / (2 sqrt 3)``
  (Lazarov and Sigmund 2011), discretised on the cell graph by two-point fluxes
  ``face_ij / |c_i - c_j|``, zero-flux on the boundary: ``(M + r_h^2 L) x~ = M x``. Its cost is one
  sparse solve per map, not a neighbor search, so it scales to large 3-D domains.

ROBUST length scale: one filter, projections at ``eta`` eroded / nominal / dilated (:data:`ROBUST_ETAS`;
Wang, Lazarov and Sigmund 2011). Asking the eroded and dilated realizations to perform too gives the
nominal design a minimum solid and void feature set by the radius and the threshold gap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numerics_lab.linear import solve_linear_system

from optimi_lab.core.errors import refuse
from optimi_lab.topology.domain import DesignDomain

__all__ = [
    'BUILT_READ',
    'NOMINAL_ETA',
    'ROBUST_ETAS',
    'DensityFilter',
    'DesignChain',
    'HelmholtzFilter',
    'LengthScale',
    'Threshold',
    'built',
    'grayness',
    'length_scale',
    'minimum_size_per_radius',
    'project',
]

#: Eroded / nominal / dilated projection thresholds of the robust formulation.
ROBUST_ETAS = (0.7, 0.5, 0.3)
#: The nominal threshold (the middle robust one): a cell whose physical density exceeds it is BUILT.
NOMINAL_ETA = ROBUST_ETAS[len(ROBUST_ETAS) // 2]
#: The ratio of the equivalent cone radius to the PDE filter's exponential length.
_HELMHOLTZ_RADIUS_FACTOR = 2.0 * math.sqrt(3.0)
#: A threshold any closer to nominal cannot serve as a distinct robust size control.
_MIN_ROBUST_GAP = 0.05
_LENGTH_SCALE_FILTERS = ('cone', 'helmholtz')
_CHUNK = 2048


def minimum_size_per_radius(eta: float, *, filter_kind: str = 'cone') -> float:
    """The dimensionless nominal width of a straight bar just surviving erosion at *eta*.

    For a cone, with its triangular kernel, the squared nominal half-width divided by
    the squared radius is ``eta - 1/2`` (within the cone's closed-form regime). In the
    Helmholtz case the exponential kernel instead gives ``cosh(half_width / r_h) = 1/[2(1-eta)]``.
    A void gap obeys the same result on the complement, with erosion threshold ``1 - eta_dilated``.
    """
    if filter_kind not in _LENGTH_SCALE_FILTERS:
        refuse(f'no length-scale mapping for filter {filter_kind!r}; choose one of {_LENGTH_SCALE_FILTERS}')
    if filter_kind == 'cone':
        if not NOMINAL_ETA < eta <= 0.75:
            refuse(f'the cone length-scale mapping needs an erosion threshold in (0.5, 0.75], got {eta}')
        return 2.0 * math.sqrt(eta - NOMINAL_ETA)
    if not NOMINAL_ETA < eta < 1.0:
        refuse(f'the Helmholtz length-scale mapping needs an erosion threshold in (0.5, 1), got {eta}')
    return 2.0 * math.acosh(NOMINAL_ETA / (1.0 - eta)) / _HELMHOLTZ_RADIUS_FACTOR


def _eta_for_size(size_per_radius: float, filter_kind: str) -> float:
    """Invert the selected straight-bar relation on its erosion side."""
    if filter_kind == 'cone':
        return NOMINAL_ETA + (size_per_radius / 2.0) ** 2
    return 1.0 - NOMINAL_ETA / math.cosh(size_per_radius * _HELMHOLTZ_RADIUS_FACTOR / 2.0)


@dataclass(frozen=True, slots=True)
class LengthScale:
    """The declared sizes' radius and robust ``(eroded, nominal, dilated)`` projection thresholds."""

    radius: float
    etas: tuple[float, float, float]


def length_scale(
    *, min_solid: float | None = None, min_void: float | None = None, filter_kind: str = 'cone'
) -> LengthScale | None:
    """Map declared straight solid/void sizes to the filter radius in the same length unit.

    The larger size fixes the radius at the library's default robust threshold; only the smaller
    size moves its threshold toward nominal. A ratio too small for a distinct threshold is refused.
    Both realizations must remain in the robust problem for this mapping to apply; it does not
    measure the built design or replace any explicitly supplied radius or thresholds. Without a
    size declaration it returns ``None``.
    """
    declared = {name: size for name, size in (('min_solid', min_solid), ('min_void', min_void)) if size is not None}
    if not declared:
        return None
    for name, size in declared.items():
        if not math.isfinite(size) or size <= 0.0:
            refuse(f'{name} must be a finite positive length, got {size!r}')
    eroded, nominal, dilated = ROBUST_ETAS
    reference = minimum_size_per_radius(eroded, filter_kind=filter_kind)
    largest = max(declared.values())
    radius = largest / reference
    if not math.isfinite(radius):
        refuse('the derived filter radius is not finite; use a length unit that can represent it')
    min_ratio = minimum_size_per_radius(nominal + _MIN_ROBUST_GAP, filter_kind=filter_kind) / reference
    for name, size in declared.items():
        ratio = size / largest
        if ratio < min_ratio:
            refuse(
                f'{name}={size:g} needs a robust threshold within {_MIN_ROBUST_GAP:g} of nominal {nominal:g}; '
                f'the smaller size must be at least {min_ratio:.4g} times the larger for {filter_kind}'
            )
        if size == largest:
            continue
        eta = _eta_for_size(reference * ratio, filter_kind)
        if name == 'min_solid':
            eroded = eta
        else:
            dilated = 1.0 - eta
    return LengthScale(radius, (eroded, nominal, dilated))


def _positive_radius(domain: DesignDomain, radius: float, unit: str) -> float:
    domain.require_unit(unit, 'the filter radius')
    if not radius > 0.0:
        refuse(f'the filter radius must be a positive length, got {radius!r}')
    return float(radius)


class DensityFilter:
    """The cone density filter over a physical *radius* (in *unit*); see the module docstring."""

    def __init__(self, domain: DesignDomain, radius: float, *, unit: str, void_padding: bool = False) -> None:
        radius = _positive_radius(domain, radius, unit)
        c, n = domain.centroids, domain.n_cells
        rows, cols, vals = [], [], []
        for start in range(0, n, _CHUNK):
            block = c[start : start + _CHUNK]
            dist = np.sqrt(((block[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
            i, j = np.nonzero(dist < radius)
            rows.append(i + start)
            cols.append(j)
            vals.append((radius - dist[i, j]) * domain.measures[j])
        h = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        sums = np.asarray(h.sum(axis=1)).ravel()
        self.domain, self.radius, self.kind = domain, radius, 'cone'
        self.matrix = sp.diags(1.0 / (np.full_like(sums, sums.max()) if void_padding else sums)) @ h

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.matrix @ x

    def pull_back(self, d_filtered: np.ndarray) -> np.ndarray:
        return self.matrix.T @ d_filtered


class HelmholtzFilter:
    """The PDE (Helmholtz) filter on the cell graph; *radius* is the equivalent cone radius in *unit*."""

    def __init__(self, domain: DesignDomain, radius: float, *, unit: str) -> None:
        radius = _positive_radius(domain, radius, unit)
        a, b = domain.adjacency.T
        w = domain.faces / np.linalg.norm(domain.centroids[a] - domain.centroids[b], axis=1)
        n = domain.n_cells
        laplacian = sp.coo_matrix(
            (np.concatenate([w, w, -w, -w]), (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), (n, n)
        )
        self.domain, self.radius, self.kind = domain, radius, 'helmholtz'
        self.mass = domain.measures
        self.operator = (sp.diags(self.mass) + (radius / _HELMHOLTZ_RADIUS_FACTOR) ** 2 * laplacian).tocsc()

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        return np.asarray(solve_linear_system(self.operator, rhs), dtype=float).reshape(-1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._solve(self.mass * x)

    def pull_back(self, d_filtered: np.ndarray) -> np.ndarray:
        return self.mass * self._solve(d_filtered)  # the operator is symmetric


def project(x: np.ndarray, beta: float, eta: float = NOMINAL_ETA) -> tuple[np.ndarray, np.ndarray]:
    """``(x^, d x^ / d x~)`` of the smoothed Heaviside projection; ``beta = 0`` is the identity."""
    x = np.asarray(x, dtype=float)
    if beta == 0.0:
        return x.copy(), np.ones_like(x)
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    t = np.tanh(beta * (x - eta))
    return (np.tanh(beta * eta) + t) / den, beta * (1.0 - t**2) / den


def built(physical: np.ndarray, eta: float = NOMINAL_ETA) -> np.ndarray:
    """The 0/1 design a physical density builds: the cells above *eta*."""
    return np.asarray(physical, dtype=float) > eta


@dataclass(frozen=True, slots=True)
class Threshold:
    """A smoothed threshold ``H(x; beta, eta)`` (:func:`project`) a measure reads instead of the density.

    Read on the density, gray cells act as material; read on this threshold, a cell that builds to void
    (``x < eta``) acts as void, and the gradient is the measure's chained by ``dH``. ``beta`` is FIXED: no
    continuation stage jumps the response.
    """

    beta: float = 16.0
    eta: float = NOMINAL_ETA

    def __post_init__(self) -> None:
        if not self.beta > 0.0 or not 0.0 < self.eta < 1.0:
            refuse(f'a threshold needs beta > 0 and eta in (0, 1), got {self.beta} and {self.eta}')

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(H(x), dH / dx)``."""
        return project(x, self.beta, self.eta)


#: The BUILT read. At beta 16 a 0.45 cell conducts ~2 % of solid and a 0.55 one ~98 %: a grid joined only by a
#: bridge of 0.45 is refused by the virtual temperature read on it, one of 0.55 met, where the density read is
#: fooled by the 0.45 bridge (``tests/unit/topology/test_built_reads_and_bounds.py``).
BUILT_READ = Threshold()


def grayness(x: np.ndarray) -> float:
    """``4 mean(x (1 - x))``: 0 for a 0/1 design, 1 for all-0.5."""
    x = np.asarray(x, dtype=float)
    return float(4.0 * np.mean(x * (1.0 - x)))


class DesignChain:
    """Tie -> *density_filter* -> one projection per *eta* -> passive cells; ``beta`` is set by continuation."""

    def __init__(
        self, density_filter: DensityFilter | HelmholtzFilter, *, beta: float = 1.0, etas: Sequence[float] = (0.5,)
    ) -> None:
        if not etas or any(not 0.0 < e < 1.0 for e in etas):
            refuse(f'projection thresholds must lie in (0, 1), got {tuple(etas)}')
        self.filter = density_filter
        self.domain = density_filter.domain
        self.beta = float(beta)
        self.etas = tuple(float(e) for e in etas)
        self._slopes: list[np.ndarray] = []

    @property
    def nominal(self) -> int:
        """The index of the nominal realization (the middle threshold)."""
        return len(self.etas) // 2

    def filtered(self, design: np.ndarray) -> np.ndarray:
        """The filtered field at *design*: passive cells enter the filter at their state and leave it there."""
        out = self.filter.forward(self.domain.expand(design))
        out[self.domain.solid], out[self.domain.void] = 1.0, 0.0
        return out

    def forward(self, design: np.ndarray) -> tuple[np.ndarray, ...]:
        """One physical density per threshold, at *design* (the design variables)."""
        filtered = self.filtered(design)
        passive = self.domain.solid | self.domain.void
        out, self._slopes = [], []
        for eta in self.etas:
            value, slope = project(filtered, self.beta, eta)
            value[self.domain.solid], value[self.domain.void] = 1.0, 0.0
            slope[passive] = 0.0
            out.append(value)
            self._slopes.append(slope)
        return tuple(out)

    def pull_back(self, d_physical: Sequence[np.ndarray | None]) -> np.ndarray:
        """``d f / d z`` from one ``d f / d x^`` per realization (``None``: not read), at the last forward point."""
        if len(d_physical) != len(self._slopes):
            refuse(f'{len(d_physical)} sensitivities for {len(self._slopes)} realizations')
        total = np.zeros(self.domain.n_cells)
        for d, slope in zip(d_physical, self._slopes, strict=True):
            if d is not None:
                total += np.asarray(d, dtype=float) * slope
        return self.domain.reduce(self.filter.pull_back(total))
