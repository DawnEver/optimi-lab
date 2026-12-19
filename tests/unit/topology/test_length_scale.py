"""A selectable filter maps asymmetric solid/void sizes to radius and robust projections."""

import math

import numpy as np
import pytest

from optimi_lab.core import Refusal
from optimi_lab.topology import (
    ROBUST_ETAS,
    DensityFilter,
    DesignChain,
    DesignDomain,
    HelmholtzFilter,
    built,
    length_scale,
    minimum_size_per_radius,
)


def test_each_filter_has_its_own_closed_form_length_per_radius() -> None:
    # At erosion 0.7, the cone crosses the nominal contour at t/R = 1/sqrt(5).
    # The Helmholtz kernel instead has acosh(5/3) = log(3) and r_h/R = 1/(2*sqrt(3)).
    assert minimum_size_per_radius(0.7, filter_kind='cone') == pytest.approx(2 / math.sqrt(5), rel=1e-12, abs=0.0)
    assert minimum_size_per_radius(0.7, filter_kind='helmholtz') == pytest.approx(
        math.log(3) / math.sqrt(3), rel=1e-12, abs=0.0
    )
    assert minimum_size_per_radius(0.75, filter_kind='cone') == pytest.approx(1.0, rel=1e-12, abs=0.0)
    with pytest.raises(Refusal, match=r'cone.*0.75'):
        minimum_size_per_radius(0.9, filter_kind='cone')
    assert minimum_size_per_radius(0.9, filter_kind='helmholtz') > minimum_size_per_radius(
        0.75, filter_kind='helmholtz'
    )


@pytest.mark.parametrize(
    ('filter_kind', 'radius_mm', 'smaller_eta'),
    [
        ('cone', math.sqrt(5) / 2, 0.628),
        ('helmholtz', math.sqrt(3) / math.log(3), 1 - 0.5 / math.cosh(0.8 * math.log(3))),
    ],
)
def test_asymmetric_sizes_set_the_larger_radius_and_move_only_one_threshold(
    filter_kind: str, radius_mm: float, smaller_eta: float
) -> None:
    for solid, void in ((0.8, 1.0), (1.0, 0.8)):  # mm
        scale = length_scale(min_solid=solid, min_void=void, filter_kind=filter_kind)
        assert scale is not None
        assert scale.radius == pytest.approx(radius_mm, rel=1e-12, abs=0.0)
        expected = (smaller_eta, 0.5, 0.3) if solid < void else (0.7, 0.5, 1 - smaller_eta)
        assert scale.etas == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_no_declaration_leaves_explicit_settings_alone_and_one_size_uses_default_etas() -> None:
    assert length_scale() is None
    scale = length_scale(min_void=1.0)
    assert scale is not None
    assert scale.radius == pytest.approx(math.sqrt(5) / 2, rel=1e-12, abs=0.0)
    assert scale.etas == ROBUST_ETAS


@pytest.mark.parametrize('filter_kind', ['cone', 'helmholtz'])
def test_a_size_ratio_that_collapses_a_robust_realization_is_refused(filter_kind: str) -> None:
    with pytest.raises(Refusal, match=r'min_solid.*threshold.*nominal'):
        length_scale(min_solid=0.1, min_void=1.0, filter_kind=filter_kind)


@pytest.mark.parametrize('size', [0.0, -1.0, math.inf, math.nan])
def test_declared_sizes_must_be_finite_positive_lengths(size: float) -> None:
    with pytest.raises(Refusal, match=r'min_void.*finite positive length'):
        length_scale(min_void=size)


def test_an_undeclared_filter_names_the_supported_options() -> None:
    with pytest.raises(Refusal, match=r'gaussian.*cone.*helmholtz'):
        length_scale(min_solid=1.0, filter_kind='gaussian')


def _smallest_surviving_bar_mm(chain: DesignChain, spacing_mm: float) -> float:
    """Nominal width of the narrowest centered bar the eroded realization still builds."""
    n = chain.domain.n_cells
    for cells in range(1, n // 4):
        bar = np.zeros(n)
        left = (n - cells) // 2
        bar[left : left + cells] = 1
        eroded, nominal, _ = chain.forward(bar)
        if built(eroded).any():
            return float(np.count_nonzero(built(nominal))) * spacing_mm
    pytest.fail('no straight bar survived erosion')


@pytest.mark.parametrize(
    ('filter_kind', 'make', 'length_per_radius'),
    [('cone', DensityFilter, 1.0), ('helmholtz', HelmholtzFilter, 1 / (2 * math.sqrt(3)))],
)
def test_declared_sizes_feed_the_existing_filter_and_projected_realizations(
    filter_kind: str, make: type[DensityFilter | HelmholtzFilter], length_per_radius: float
) -> None:
    solid_mm, void_mm = 0.8, 1.0
    scale = length_scale(min_solid=solid_mm, min_void=void_mm, filter_kind=filter_kind)
    assert scale is not None
    spacing_mm = scale.radius * length_per_radius / 40
    domain = DesignDomain.grid((401,), spacing=spacing_mm, length_unit='mm')
    density_filter = make(domain, scale.radius, unit='mm')
    solid = DesignChain(density_filter, beta=1e4, etas=scale.etas)
    void = DesignChain(density_filter, beta=1e4, etas=tuple(1 - eta for eta in reversed(scale.etas)))
    # The contour and the thinnest surviving bar each round by a cell on this sampled bar.
    assert _smallest_surviving_bar_mm(solid, spacing_mm) == pytest.approx(solid_mm, abs=2 * spacing_mm)
    assert _smallest_surviving_bar_mm(void, spacing_mm) == pytest.approx(void_mm, abs=2 * spacing_mm)
