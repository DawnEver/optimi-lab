"""PROPOSED (motronics B52 PA-013 S4): minimum feature sizes as differentiable CONSTRAINTS on the nominal design.

WHY: the robust formulation (:func:`~.density.length_scale`) only holds members the ERODED realization keeps. A
nominal-only sliver that the eroded realization drops, and that the objective ignores, survives into the 0/1
design (motronics v0, HPC topo30: 0.46 mm iron and a 0.70 mm hole against a declared 1 mm). Nothing in the robust
objective sees it; these rows do.

THE MEASURE: Zhou, Lazarov, Wang & Sigmund 2015 (CMAME 293), "Minimum length scale in topology optimization by
geometric constraints", read on the NOMINAL physical field ``x^`` re-filtered by the run's own filter,
``x^^ = F(x^)``. A 0/1 straight bar of width ``b`` filters at its core to :func:`core_value` ``(b)``, so a bar is
at least ``min_solid`` wide iff its core reads at least ``t_s = core_value(min_solid)``; a void gap is at least
``min_void`` wide iff its core reads at most ``t_v = 1 - core_value(min_void)``. The CORE is where ``x^^`` is
flat::

    solid = sum_i w_i E_i x^_i       min(x^^_i - t_s, 0)^2
    void  = sum_i w_i E_i (1 - x^_i) max(x^^_i - t_v, 0)^2,     E_i = exp(-FLATNESS (L |grad x^^|_i)^2)

``w_i = A_i / sum A`` over the FREE cells (a passive cell is the user's, not the optimizer's); ``L`` the filter's
own length (the cone's radius, Helmholtz ``r_h = R / 2 sqrt 3``); ``grad`` the least-squares cell gradient over
the face neighbours (:func:`cell_gradient`). Each row is ``value <= epsilon`` on the nominal realization
(``robust = False``), so a sliver is a violated row whether or not the eroded realization keeps it. The
gradient is exact: every map is linear but the pointwise factors.

GATED BY BETA: on a gray field (early continuation) every cell reads near 1/2 and every row is violated, so the
rows read ``0`` with zero slope while the stage's beta is below ``from_beta`` (Zhou et al.: "impose at the later
stages"). The driver tells the provider each stage's beta (:class:`~.provider.Continued`).

BOUNDARY: both filters have zero flux at the domain boundary, which acts as a mirror: a sliver against a wall
reads as twice its width. The measured :func:`~.measures.feature_sizes` of the built design stays the judge.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from optimi_lab.core.errors import refuse
from optimi_lab.topology.density import _HELMHOLTZ_RADIUS_FACTOR, DensityFilter, HelmholtzFilter
from optimi_lab.topology.domain import DesignDomain
from optimi_lab.topology.provider import ProviderResponse, Role

__all__ = ['FLATNESS', 'FeatureSizeConstraint', 'cell_gradient', 'core_value']

#: ``c`` of the core indicator ``exp(-c (L |grad|)^2)``, dimensionless. A wide bar's edge reads
#: ``L |grad| = 1/2`` (Helmholtz) or ``1`` (cone), so ``E <= exp(-25)`` there; a core reads 0.
FLATNESS = 100.0


def _filter_length(radius: float, filter_kind: str) -> float:
    return radius / _HELMHOLTZ_RADIUS_FACTOR if filter_kind == 'helmholtz' else radius


def core_value(size: float, radius: float, filter_kind: str) -> float:
    """The filtered value at the core of a 0/1 straight bar of width *size* (the radius's unit) in void.

    1-D kernels, as :func:`~.density.minimum_size_per_radius`: the cone ``2 (h - h^2/2)`` with ``h = size / 2R``
    (``1`` once ``h >= 1``); Helmholtz ``1 - exp(-size / 2 r_h)``. A void gap of width *size* in solid filters to
    ``1 -`` this.
    """
    if not (math.isfinite(size) and size > 0.0):
        refuse(f'a minimum feature size must be a finite positive length, got {size!r}')
    if filter_kind not in ('cone', 'helmholtz'):
        refuse(f'no feature-size mapping for filter {filter_kind!r}; choose cone or helmholtz')
    half = 0.5 * size / _filter_length(radius, filter_kind)
    if filter_kind == 'cone':
        return 1.0 if half >= 1.0 else 2.0 * (half - half**2 / 2.0)
    return 1.0 - math.exp(-half)


def cell_gradient(domain: DesignDomain) -> tuple[sp.csr_matrix, ...]:
    """One sparse operator per axis: the least-squares gradient of a cell field over each cell's face neighbours.

    The normal matrix is regularised by ``1e-6`` of its trace, so a cell with collinear neighbours still has its
    least-norm gradient.
    """
    c, n, dim = domain.centroids, domain.n_cells, domain.dimension
    a, b = domain.adjacency.T
    rows, cols = np.concatenate([a, b]), np.concatenate([b, a])
    d = c[cols] - c[rows]
    normal = np.zeros((n, dim, dim))
    np.add.at(normal, rows, d[:, :, None] * d[:, None, :])
    normal += 1e-6 * np.trace(normal, axis1=1, axis2=2)[:, None, None] * np.eye(dim) + 1e-300 * np.eye(dim)
    weights = np.einsum('kij,kj->ki', np.linalg.inv(normal)[rows], d)  # (pairs, dim): the weight of x_j - x_i
    out = []
    for axis in range(dim):
        w = weights[:, axis]
        g = sp.coo_matrix(
            (np.concatenate([w, -w]), (np.concatenate([rows, rows]), np.concatenate([cols, rows]))), (n, n)
        )
        out.append(g.tocsr())
    return tuple(out)


@dataclass(frozen=True, slots=True)
class _Side:
    name: str
    threshold: float
    solid: bool


class FeatureSizeConstraint:
    """The ``solid`` / ``void`` rows of the module docstring, over *density_filter*'s domain.

    *min_solid* / *min_void* (at least one) are lengths in the domain's unit; *epsilon* is each row's bound;
    rows read ``0`` while beta is below *from_beta*. A provider forwards :meth:`at_beta`, declares
    :attr:`responses` and merges ``self(physical)`` into its ``evaluate``.
    """

    def __init__(
        self,
        density_filter: DensityFilter | HelmholtzFilter,
        *,
        min_solid: float | None = None,
        min_void: float | None = None,
        epsilon: float,
        from_beta: float,
        solid_name: str = 'solid_size',
        void_name: str = 'void_size',
    ) -> None:
        if min_solid is None and min_void is None:
            refuse('a feature-size constraint declares min_solid, min_void or both')
        if not (math.isfinite(epsilon) and epsilon > 0.0):
            refuse(f'the feature-size tolerance epsilon must be finite and positive, got {epsilon!r}')
        if not (math.isfinite(from_beta) and from_beta >= 0.0):
            refuse(f'the feature-size gate from_beta must be finite and non-negative, got {from_beta!r}')
        domain = density_filter.domain
        radius, kind = density_filter.radius, density_filter.kind
        self.filter, self.domain = density_filter, domain
        self.epsilon, self.from_beta = float(epsilon), float(from_beta)
        self.length = _filter_length(radius, kind)
        sides = []
        if min_solid is not None:
            sides.append(_Side(solid_name, core_value(min_solid, radius, kind), True))
        if min_void is not None:
            sides.append(_Side(void_name, 1.0 - core_value(min_void, radius, kind), False))
        self.sides = tuple(sides)
        self.gradient = cell_gradient(domain)
        free = domain.free.astype(float) * domain.measures
        self.weight = free / float(free.sum())
        #: The continuation beta of the stage in flight; ``inf`` (ungated) until a driver sets it.
        self.beta = math.inf

    @property
    def responses(self) -> tuple[ProviderResponse, ...]:
        """One nominal (``robust=False``) constraint row ``value <= epsilon`` per declared side."""
        return tuple(ProviderResponse(s.name, Role.CONSTRAINT, bound=self.epsilon, robust=False) for s in self.sides)

    def at_beta(self, beta: float) -> None:
        """Record the stage's projection sharpness (:class:`~.provider.Continued`)."""
        self.beta = float(beta)

    def __call__(self, physical: np.ndarray) -> Mapping[str, tuple[float, np.ndarray]]:
        """``{name: (value, d value / d physical)}`` at the nominal *physical* field."""
        x = np.asarray(physical, dtype=float)
        if x.shape != (self.domain.n_cells,):
            refuse(f'the feature-size constraint reads one density per cell ({self.domain.n_cells}), got {x.shape}')
        if self.beta < self.from_beta:
            return {s.name: (0.0, np.zeros_like(x)) for s in self.sides}
        y = self.filter.forward(x)
        grads = [g @ y for g in self.gradient]
        flat = np.exp(-FLATNESS * self.length**2 * sum(g**2 for g in grads))
        out = {}
        for side in self.sides:
            phase = x if side.solid else 1.0 - x
            gap = np.minimum(y - side.threshold, 0.0) if side.solid else np.maximum(y - side.threshold, 0.0)
            w = self.weight * flat
            value = float(np.sum(w * phase * gap**2))
            d_x = w * gap**2 * (1.0 if side.solid else -1.0)
            d_y = 2.0 * w * phase * gap
            common = w * phase * gap**2 * (-2.0 * FLATNESS * self.length**2)
            for g, gy in zip(self.gradient, grads, strict=True):
                d_y = d_y + g.T @ (common * gy)
            out[side.name] = (value, d_x + self.filter.pull_back(d_y))
        return out
