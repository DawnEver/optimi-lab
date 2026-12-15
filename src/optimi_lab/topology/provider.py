"""The PHYSICS-PROVIDER seam, and the problem the optimizer sees through it.

A provider is the physics and nothing else (:class:`PhysicsProvider`): its ``domain``, its declared
``responses`` and ``evaluate(physical) -> {name: (value, d value / d physical)}`` at ONE physical density
field. It never sees a design variable, a filter, a projection or an optimizer.

:class:`TopologyProblem` owns the rest. At design variables ``z`` it runs the :class:`~.density.DesignChain`,
asks the provider once per realization it needs, and assembles the
:class:`~optimi_lab.operator.Linearization` a gradient method reads:

* the ONE objective is minimized, normalized by its magnitude at the first evaluation. A ``robust``
  objective read on several realizations (eroded / nominal / dilated) is their KS aggregate
  (:func:`~.interpolation.ks`, sharpness *ks_rho*) -- a smooth worst case;
* each constraint ``value <= bound`` becomes ``(value - bound) / scale <= 0`` and ``value >= lower`` becomes
  ``(lower - value) / scale <= 0`` (``scale`` declared, else ``|bound|`` / ``|lower|``, else 1), upper row
  first, once per realization when ``robust``, else on the nominal one;
* every sensitivity is pulled back through projection, filter and symmetry ties to ``d / d z``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np

from optimi_lab.core.errors import refuse
from optimi_lab.operator import Linearization
from optimi_lab.topology.density import DesignChain, grayness
from optimi_lab.topology.domain import DesignDomain
from optimi_lab.topology.interpolation import ks

__all__ = [
    'Continued',
    'PhysicsProvider',
    'ProviderResponse',
    'Role',
    'TopologyPoint',
    'TopologyProblem',
    'constraint_rows',
]


class Role(StrEnum):
    """What the driver does with a response."""

    OBJECTIVE = 'objective'
    CONSTRAINT = 'constraint'


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    """A declared provider output: minimized (``OBJECTIVE``) or held ``lower <= value <= bound`` (``CONSTRAINT``).

    A constraint declares ``bound`` (upper), ``lower`` or both -- each side is its own row. ``robust``: read on
    every projected realization (else on the nominal one only); ``scale``: the constraint's normalization,
    defaulting to the side's ``|bound|`` / ``|lower|`` (or 1 for a zero one).
    """

    name: str
    role: Role
    bound: float | None = None
    scale: float | None = None
    robust: bool = True
    lower: float | None = None


def _realizations(chain: DesignChain, response: ProviderResponse) -> range:
    return range(len(chain.etas)) if response.robust else range(chain.nominal, chain.nominal + 1)


def constraint_rows(
    responses: tuple[ProviderResponse, ...], chain: DesignChain
) -> Iterator[tuple[str, int, float, float]]:
    """Yield ordered (response name, realization, limit, signed scale) rows without evaluating physics."""
    for response in responses:
        if response.role != Role.CONSTRAINT:
            continue
        for limit, sign in ((response.bound, 1.0), (response.lower, -1.0)):
            if limit is not None:
                scale = (response.scale or abs(limit) or 1.0) * sign
                for k in _realizations(chain, response):
                    yield response.name, k, limit, scale


class PhysicsProvider(Protocol):
    """The physics behind a topology problem; see the module docstring."""

    domain: DesignDomain
    responses: tuple[ProviderResponse, ...]

    def evaluate(self, physical: np.ndarray) -> Mapping[str, tuple[float, np.ndarray]]: ...


@runtime_checkable
class Continued(Protocol):
    """PROPOSED (motronics B52 PA-013 S4): a provider told each continuation stage's projection sharpness.

    :func:`~.driver.topology_optimize` calls ``at_beta(beta)`` before the stage's first evaluation, so a
    response gated on the stage (:class:`~.feature_size.FeatureSizeConstraint`) reads it.
    """

    def at_beta(self, beta: float) -> None: ...


@dataclass(frozen=True, slots=True, eq=False)
class TopologyPoint:
    """One evaluation: what the optimizer reads, plus the raw values a record keeps."""

    linearization: Linearization
    objective: float
    constraints: tuple[float, ...]
    physical: tuple[np.ndarray, ...]

    @property
    def grayness(self) -> float:
        """The grayness of the nominal realization."""
        return grayness(self.physical[len(self.physical) // 2])


class TopologyProblem:
    """*provider* seen through *chain*; see the module docstring."""

    def __init__(
        self,
        provider: PhysicsProvider,
        chain: DesignChain,
        *,
        ks_rho: float = 40.0,
        objective_scale: float | None = None,
    ) -> None:
        if chain.domain is not provider.domain:
            refuse("the chain's filter is built on another domain than the provider's")
        objectives = [r for r in provider.responses if r.role == Role.OBJECTIVE]
        if len(objectives) != 1:
            refuse(f'a topology problem has exactly one objective, got {[r.name for r in objectives]}')
        self.constraints = tuple(r for r in provider.responses if r.role == Role.CONSTRAINT)
        for r in self.constraints:
            if r.bound is None and r.lower is None:
                refuse(f'constraint {r.name!r} needs a bound (upper, lower or both)')
        self.provider, self.chain, self.ks_rho = provider, chain, float(ks_rho)
        self.objective = objectives[0]
        self._scale = objective_scale

    @property
    def objective_scale(self) -> float | None:
        """The fixed objective normalization, first set by evaluation unless restored."""
        return self._scale

    def _realizations(self, response: ProviderResponse) -> range:
        return _realizations(self.chain, response)

    def evaluate(self, design: np.ndarray) -> TopologyPoint:
        """The :class:`TopologyPoint` at design variables *design*."""
        physical = self.chain.forward(design)
        needed = sorted({k for r in self.provider.responses for k in self._realizations(r)})
        answers = {k: self.provider.evaluate(physical[k]) for k in needed}
        n = self.chain.domain.n_cells

        def read(k: int, name: str) -> tuple[float, np.ndarray]:
            if name not in answers[k]:
                refuse(f'the provider declared {name!r} but did not return it; it returned {sorted(answers[k])}')
            value, slope = answers[k][name]
            slope = np.asarray(slope, dtype=float)
            if slope.shape != (n,):
                refuse(f'{name!r} carries a sensitivity of shape {slope.shape}; the domain has {n} cells')
            return float(value), slope

        def pull(k: int, slope: np.ndarray) -> np.ndarray:
            per = [None] * len(physical)
            per[k] = slope
            return self.chain.pull_back(per)

        reads = [read(k, self.objective.name) for k in self._realizations(self.objective)]
        values = np.array([v for v, _ in reads])
        if self._scale is None:
            self._scale = abs(float(values[len(values) // 2])) or 1.0
        scaled, weights = ks(values / self._scale, self.ks_rho) if len(reads) > 1 else (values[0] / self._scale, [1.0])
        raw = scaled * self._scale
        per = [None] * len(physical)
        for k, w, (_, slope) in zip(self._realizations(self.objective), weights, reads, strict=True):
            per[k] = w * slope
        df = self.chain.pull_back(per) / self._scale
        c, dc = [], []
        for name, k, limit, scale in constraint_rows(self.constraints, self.chain):
            value, slope = read(k, name)
            c.append((value - limit) / scale)
            dc.append(pull(k, slope) / scale)
        point = Linearization(design, [scaled], df[None, :], c=c, dc=np.array(dc).reshape(len(c), len(design)))
        return TopologyPoint(point, raw, tuple(c), physical)
