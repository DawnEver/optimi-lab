"""L5 operator: the pieces a solver composes.

* population -- variation, discrete moves, repair, selection, reference directions, indicators,
  scalarisation, stratified sampling: each a function of the arrays it acts on and of an explicit
  generator, reading no module state;
* stochastic -- risk measures, estimators with standard errors, MC/QMC robust evaluation,
  reliability (crude MC, importance sampling, subset simulation, FORM/SORM, surrogate), multilevel
  Monte Carlo and OCBA replicate allocation;
* model-based -- acquisitions (log-EI, PI, UCB, KG, constrained EI, exact EHVI, NEHVI, ParEGO's
  scalarisation) over a Gaussian prediction or joint draws;
* gradient -- the generalized Cauchy point, QPs, KKT assembly and merit functions, and the strategies'
  own kernels: the trust-region primitives (:mod:`~optimi_lab.operator.trust_region`) and the dense
  BFGS/SR1 updates (:mod:`~optimi_lab.operator.quasi_newton`), each imported from its module. Every
  linear solve, the backtracking/Armijo and strong Wolfe searches, the secant pair, the L-BFGS memory,
  the basic L-BFGS minimizer and Broyden are numerics-lab's.

Solvers (L7, :mod:`optimi_lab.solver`) bind them.
"""

from optimi_lab.operator.acquisition import (
    expected_hypervolume_improvement,
    expected_improvement,
    hypervolume_improvement,
    knowledge_gradient,
    log_expected_improvement,
    log_h,
    log_probability_of_feasibility,
    log_probability_of_improvement,
    noisy_expected_hypervolume_improvement,
    parego_scores,
    probability_of_improvement,
    upper_confidence_bound,
)
from optimi_lab.operator.allocation import ocba
from optimi_lab.operator.cauchy import cauchy_point
from optimi_lab.operator.discrete import (
    Block,
    Lattice,
    discrete_mutation,
    inversion_mutation,
    lattice,
    order_crossover,
    snap,
    swap_mutation,
)
from optimi_lab.operator.estimators import (
    Estimate,
    joint_probability,
    mean_estimate,
    probability,
    replicated,
    satisfied,
)
from optimi_lab.operator.form import CURVATURE_STEP, STEP, DesignPoint, SecondOrder, form, sorm
from optimi_lab.operator.indicator import hypervolume_select, spea2_fitness, spea2_select
from optimi_lab.operator.kkt import KKTResidual, Linearization, damped_secant, kkt_residual, lagrangian_gradient
from optimi_lab.operator.merit import augmented_lagrangian_merit, l1_merit, l1_penalty, l1_reduction, l1_slope
from optimi_lab.operator.multilevel import Multilevel, mlmc
from optimi_lab.operator.projection import bounded_projection, projection_equalities
from optimi_lab.operator.qp import QPSolution, active_set_qp, bound_qp
from optimi_lab.operator.reference import (
    adapt_directions,
    angle_penalized_select,
    aspiration_directions,
    associate,
    das_dennis,
    niching_tournament,
    normalize,
    reference_select,
)
from optimi_lab.operator.reliability import (
    LimitState,
    crude_monte_carlo,
    importance_sampling,
    in_standard_space,
    subset_simulation,
    surrogate_reliability,
)
from optimi_lab.operator.repair import Repair, bisect_to_admissible, repair, round_to_level
from optimi_lab.operator.risk import Measure, Risk, cvar, expectation, mean_plus_std, value_at_risk, worst_case
from optimi_lab.operator.robust import Response, Rule, draw, robust_mean
from optimi_lab.operator.sampling import stratified
from optimi_lab.operator.scalarisation import (
    SCALARISATIONS,
    Reach,
    Scalarisation,
    asf,
    decomposition_weights,
    epsilon_constraint,
    nbi,
    nearest_neighbors,
    pbi,
    tchebycheff,
    weighted_sum,
)
from optimi_lab.operator.selection import (
    crowding_distance,
    crowding_select,
    fronts_then_fill,
    random_select,
    require_rankable,
    require_selectable,
    tournament_select,
    violation_of,
)
from optimi_lab.operator.variation import (
    DEStrategy,
    binomial_crossover,
    de_rows_needed,
    differential_mutation,
    exponential_crossover,
    polynomial_mutation,
    pso_position,
    pso_velocity,
    simulated_binary_crossover,
)

__all__ = [
    'CURVATURE_STEP',
    'SCALARISATIONS',
    'STEP',
    'Block',
    'DEStrategy',
    'DesignPoint',
    'Estimate',
    'KKTResidual',
    'Lattice',
    'LimitState',
    'Linearization',
    'Measure',
    'Multilevel',
    'QPSolution',
    'Reach',
    'Repair',
    'Response',
    'Risk',
    'Rule',
    'Scalarisation',
    'SecondOrder',
    'active_set_qp',
    'adapt_directions',
    'angle_penalized_select',
    'asf',
    'aspiration_directions',
    'associate',
    'augmented_lagrangian_merit',
    'binomial_crossover',
    'bisect_to_admissible',
    'bound_qp',
    'bounded_projection',
    'cauchy_point',
    'crowding_distance',
    'crowding_select',
    'crude_monte_carlo',
    'cvar',
    'damped_secant',
    'das_dennis',
    'de_rows_needed',
    'decomposition_weights',
    'differential_mutation',
    'discrete_mutation',
    'draw',
    'epsilon_constraint',
    'expectation',
    'expected_hypervolume_improvement',
    'expected_improvement',
    'exponential_crossover',
    'form',
    'fronts_then_fill',
    'hypervolume_improvement',
    'hypervolume_select',
    'importance_sampling',
    'in_standard_space',
    'inversion_mutation',
    'joint_probability',
    'kkt_residual',
    'knowledge_gradient',
    'l1_merit',
    'l1_penalty',
    'l1_reduction',
    'l1_slope',
    'lagrangian_gradient',
    'lattice',
    'log_expected_improvement',
    'log_h',
    'log_probability_of_feasibility',
    'log_probability_of_improvement',
    'mean_estimate',
    'mean_plus_std',
    'mlmc',
    'nbi',
    'nearest_neighbors',
    'niching_tournament',
    'noisy_expected_hypervolume_improvement',
    'normalize',
    'ocba',
    'order_crossover',
    'parego_scores',
    'pbi',
    'polynomial_mutation',
    'probability',
    'probability_of_improvement',
    'projection_equalities',
    'pso_position',
    'pso_velocity',
    'random_select',
    'reference_select',
    'repair',
    'replicated',
    'require_rankable',
    'require_selectable',
    'robust_mean',
    'round_to_level',
    'satisfied',
    'simulated_binary_crossover',
    'snap',
    'sorm',
    'spea2_fitness',
    'spea2_select',
    'stratified',
    'subset_simulation',
    'surrogate_reliability',
    'swap_mutation',
    'tchebycheff',
    'tournament_select',
    'upper_confidence_bound',
    'value_at_risk',
    'violation_of',
    'weighted_sum',
    'worst_case',
]
