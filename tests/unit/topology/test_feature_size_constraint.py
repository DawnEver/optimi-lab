"""The minimum feature-size constraint (motronics B52 PA-013 S4): exact gradient, sliver vs clean, beta gate.

The negative control is motronics v0's (HPC topo30): a NOMINAL-only sliver below the declared 1 mm, which the
eroded realization drops -- so every robust realization is clean of it -- must still violate the nominal row.
"""

from __future__ import annotations

import numpy as np
import pytest

from optimi_lab.core import Refusal
from optimi_lab.topology import (
    Continuation,
    Continued,
    DensityFilter,
    DesignChain,
    DesignDomain,
    FeatureSizeConstraint,
    HelmholtzFilter,
    ProviderResponse,
    Role,
    built,
    fd_check,
    feature_sizes,
    length_scale,
    topology_optimize,
    verify_gradients,
)

EPSILON = 1e-5
SIZE = 1.0  # mm, solid and void


def _domain() -> DesignDomain:
    return DesignDomain.grid((80, 40), spacing=0.1, length_unit='mm')


def _realizations(domain: DesignDomain, z: np.ndarray) -> tuple[np.ndarray, ...]:
    scale = length_scale(min_solid=SIZE, min_void=SIZE)
    chain = DesignChain(DensityFilter(domain, scale.radius, unit='mm'), etas=scale.etas)
    chain.beta = 32.0
    return chain.forward(z)


def _constraint(domain: DesignDomain, **kw) -> FeatureSizeConstraint:
    radius = length_scale(min_solid=SIZE, min_void=SIZE).radius
    kw.setdefault('epsilon', EPSILON)
    kw.setdefault('from_beta', 8.0)
    return FeatureSizeConstraint(DensityFilter(domain, radius, unit='mm'), min_solid=SIZE, min_void=SIZE, **kw)


def _bars(domain: DesignDomain, sliver: float | None) -> np.ndarray:
    x = domain.centroids[:, 0]
    z = ((x > 1.0) & (x < 4.0)).astype(float)  # a 3 mm bar: well above the declared size
    if sliver is not None:
        z += (x > 6.0 - sliver / 2) & (x < 6.0 + sliver / 2)
    return z


@pytest.mark.parametrize('kind', ['cone', 'helmholtz'])
def test_the_gradient_matches_central_differences(kind: str) -> None:
    domain = DesignDomain.grid((14, 10), spacing=0.1, length_unit='mm')
    filt = (DensityFilter if kind == 'cone' else HelmholtzFilter)(domain, 0.35, unit='mm')
    constraint = FeatureSizeConstraint(filt, min_solid=0.3, min_void=0.3, epsilon=EPSILON, from_beta=1.0)
    c = domain.centroids
    x = 0.5 + 0.45 * np.sin(9.0 * c[:, 0]) * np.cos(7.0 * c[:, 1])
    for name in ('solid_size', 'void_size'):
        rows = fd_check(lambda p, name=name: constraint(p)[name], x, range(0, domain.n_cells, 7), step=1e-6)
        analytic, fd = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        assert np.abs(fd).max() > 0.0
        assert np.abs(analytic - fd).max() <= 1e-5 * np.abs(fd).max()


def test_the_gradient_through_the_design_chain() -> None:
    domain = DesignDomain.grid((14, 10), spacing=0.1, length_unit='mm')
    filt = DensityFilter(domain, 0.35, unit='mm')
    constraint = FeatureSizeConstraint(filt, min_solid=0.3, epsilon=EPSILON, from_beta=1.0)

    class Provider:
        def __init__(self) -> None:
            self.domain, self.responses = domain, constraint.responses

        def evaluate(self, physical):
            return constraint(physical)

    chain = DesignChain(filt, etas=(0.5,))
    chain.beta = 4.0
    z = 0.5 + 0.4 * np.sin(11.0 * domain.centroids[:, 0])
    assert verify_gradients(Provider(), chain, z, range(0, domain.n_design, 9)).passed


def test_a_clean_design_satisfies_and_a_sub_size_sliver_violates() -> None:
    domain = _domain()
    constraint = _constraint(domain)
    clean = constraint(_realizations(domain, _bars(domain, None))[1])
    assert all(value <= EPSILON for value, _ in clean.values())
    sliver = constraint(_realizations(domain, _bars(domain, 0.6))[1])
    assert sliver['solid_size'][0] > EPSILON


def test_a_nominal_only_sliver_that_robust_realizations_drop_is_caught() -> None:
    # The v0 negative control: the eroded realization is clean, the nominal design keeps a sub-1 mm member.
    domain = _domain()
    eroded, nominal, _ = _realizations(domain, _bars(domain, 0.8))
    x = domain.centroids[:, 0]
    region = (x > 5.0) & (x < 7.0)
    assert not built(eroded)[region].any()
    assert built(nominal)[region].any()
    assert feature_sizes(domain, built(nominal))[0] < SIZE
    assert _constraint(domain)(nominal)['solid_size'][0] > EPSILON


def test_the_rows_read_zero_below_the_gate_and_are_nominal_constraints() -> None:
    domain = _domain()
    constraint = _constraint(domain)
    gray = np.full(domain.n_cells, 0.5)
    assert isinstance(constraint, Continued)
    constraint.at_beta(4.0)
    assert all(v == 0.0 and not g.any() for v, g in constraint(gray).values())
    constraint.at_beta(8.0)
    assert constraint(gray)['solid_size'][0] > EPSILON
    assert constraint.responses == (
        ProviderResponse('solid_size', Role.CONSTRAINT, bound=EPSILON, robust=False),
        ProviderResponse('void_size', Role.CONSTRAINT, bound=EPSILON, robust=False),
    )


def test_the_driver_tells_a_continued_provider_each_stage_beta() -> None:
    domain = DesignDomain.grid((6, 4), spacing=1.0, length_unit='mm')
    seen: list[float] = []

    class Provider:
        def __init__(self) -> None:
            self.domain = domain
            self.responses = (
                ProviderResponse('mass', Role.OBJECTIVE),
                ProviderResponse('volume', Role.CONSTRAINT, lower=0.3),
            )

        def at_beta(self, beta: float) -> None:
            seen.append(beta)

        def evaluate(self, physical):
            share = domain.measures / domain.measures.sum()
            return {'mass': (float(physical @ share), share), 'volume': (float(physical @ share), share)}

    topology_optimize(
        Provider(), DensityFilter(domain, 1.5, unit='mm'), continuation=Continuation(betas=(1.0, 4.0), iterations=2)
    )
    assert seen == [1.0, 4.0]


@pytest.mark.parametrize(
    ('kw', 'match'),
    [
        ({'min_solid': None, 'min_void': None}, 'min_solid, min_void or both'),
        ({'epsilon': 0.0}, 'epsilon'),
        ({'from_beta': -1.0}, 'from_beta'),
        ({'min_solid': -1.0}, 'finite positive length'),
    ],
)
def test_named_refusals(kw: dict, match: str) -> None:
    domain = DesignDomain.grid((4, 4), spacing=1.0, length_unit='mm')
    args = {'min_solid': 1.0, 'min_void': None, 'epsilon': EPSILON, 'from_beta': 8.0} | kw
    with pytest.raises(Refusal, match=match):
        FeatureSizeConstraint(DensityFilter(domain, 1.5, unit='mm'), **args)
    constraint = FeatureSizeConstraint(DensityFilter(domain, 1.5, unit='mm'), min_solid=1.0, epsilon=1.0, from_beta=0)
    with pytest.raises(Refusal, match='one density per cell'):
        constraint(np.zeros(3))
