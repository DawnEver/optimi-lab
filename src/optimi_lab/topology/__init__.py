"""L8 topology: density-based topology optimization over any physics a provider supplies.

The library owns everything that is not physics -- the :class:`DesignDomain`, the design -> physical
density chain (:mod:`~optimi_lab.topology.density`) and the driver; a provider supplies responses and
their sensitivities to the physical density.
"""

from optimi_lab.topology.checkpoint import Iteration
from optimi_lab.topology.connectivity import P_NORM, PENALTY, S_MIN, SelfWeightSupport, VirtualTemperature
from optimi_lab.topology.density import (
    BUILT_READ,
    NOMINAL_ETA,
    ROBUST_ETAS,
    DensityFilter,
    DesignChain,
    HelmholtzFilter,
    LengthScale,
    Threshold,
    built,
    grayness,
    length_scale,
    minimum_size_per_radius,
    project,
)
from optimi_lab.topology.domain import DesignDomain, Neighborhood
from optimi_lab.topology.driver import (
    DEFAULT_CONTINUATION,
    Continuation,
    Optimizer,
    TopologyFailure,
    TopologyResult,
    topology_optimize,
)
from optimi_lab.topology.feature_size import FLATNESS, FeatureSizeConstraint, cell_gradient, core_value
from optimi_lab.topology.interpolation import Interpolation, interpolate, ks, p_norm
from optimi_lab.topology.measures import component_labels, components, feature_sizes, member_widths, volume_fraction
from optimi_lab.topology.provider import (
    Continued,
    PhysicsProvider,
    ProviderResponse,
    Role,
    TopologyPoint,
    TopologyProblem,
)
from optimi_lab.topology.verify import GradientCheck, ResponseCheck, fd_check, verify_gradients

__all__ = [
    'BUILT_READ',
    'DEFAULT_CONTINUATION',
    'FLATNESS',
    'NOMINAL_ETA',
    'PENALTY',
    'P_NORM',
    'ROBUST_ETAS',
    'S_MIN',
    'Continuation',
    'Continued',
    'DensityFilter',
    'DesignChain',
    'DesignDomain',
    'FeatureSizeConstraint',
    'GradientCheck',
    'HelmholtzFilter',
    'Interpolation',
    'Iteration',
    'LengthScale',
    'Neighborhood',
    'Optimizer',
    'PhysicsProvider',
    'ProviderResponse',
    'ResponseCheck',
    'Role',
    'SelfWeightSupport',
    'Threshold',
    'TopologyFailure',
    'TopologyPoint',
    'TopologyProblem',
    'TopologyResult',
    'VirtualTemperature',
    'built',
    'cell_gradient',
    'component_labels',
    'components',
    'core_value',
    'fd_check',
    'feature_sizes',
    'grayness',
    'interpolate',
    'ks',
    'length_scale',
    'member_widths',
    'minimum_size_per_radius',
    'p_norm',
    'project',
    'topology_optimize',
    'verify_gradients',
    'volume_fraction',
]
