"""L8 policy: what a caller decides around a solver -- budgets, variation rates, routing, replay, steering.

* :class:`Batches` -- a generation budget counted in told batches.
* :class:`VariationPolicy` -- SBX/PM rates a :data:`VariationRule` updates per generation;
  :func:`build_steered_solver` drives an NSGA-II/III solver by one.
* :class:`RoutingPolicy` -- a :data:`RouteRule` screens or routes each action of a :class:`ScreeningOracle`.
* :class:`DecisionRouter` / :class:`DecisionVariation` -- a language model (through ai-lab) gates, ranks or picks
  the fidelity of each action, or sets the variation (:mod:`~optimi_lab.policy.decision`).
* :class:`DecidedReplay` -- the run replays decided outcomes only (never SCREENED or retryable ones).
* surrogate steering -- a pool is fitted (:mod:`~optimi_lab.policy.surrogate_fit`), proposes
  (:mod:`~optimi_lab.policy.proposals`) and is gated (:mod:`~optimi_lab.policy.steering`): it chooses
  which points are worth solving, never what they are worth.
"""

from optimi_lab.policy.batches import Batches
from optimi_lab.policy.decision import SKIP, DecisionRouter, Leg, Route
from optimi_lab.policy.decision_variation import KEEP, SETTINGS, DecisionVariation
from optimi_lab.policy.proposals import (
    FALLBACK_PROPOSALS,
    FEASIBLE_PROBABILITY,
    GP_INTERVAL_COVERAGE,
    SURROGATE_STEERING_SEED_OFFSET,
    Selection,
    feasible_front,
    predictive,
    probability_of_feasibility,
    proposal_accuracy,
    surrogate_candidates,
    surrogate_proposals,
    surrogate_selection,
)
from optimi_lab.policy.replay import DecidedReplay
from optimi_lab.policy.routing import RouteChoice, RouteRule, RoutingPolicy, ScreeningOracle, natural
from optimi_lab.policy.screening import FittedScreen, RandomScreen, ScreeningRule, context_features
from optimi_lab.policy.steering import (
    SURROGATE_STEERING_FLOOR_R2,
    Evaluated,
    Steering,
    best_model,
    steer_round,
    steering_refusal,
)
from optimi_lab.policy.surrogate_fit import (
    GP_MAX_ROWS,
    MIN_SURROGATE_POINTS,
    MODEL_SETTINGS,
    STEERING_MODELS,
    SURROGATE_POOL,
    ScoredModel,
    SurrogateFit,
    fit_surrogate,
)
from optimi_lab.policy.variation import VariationPolicy, VariationRule, build_steered_solver

__all__ = [
    'FALLBACK_PROPOSALS',
    'FEASIBLE_PROBABILITY',
    'GP_INTERVAL_COVERAGE',
    'GP_MAX_ROWS',
    'KEEP',
    'MIN_SURROGATE_POINTS',
    'MODEL_SETTINGS',
    'SETTINGS',
    'SKIP',
    'STEERING_MODELS',
    'SURROGATE_POOL',
    'SURROGATE_STEERING_FLOOR_R2',
    'SURROGATE_STEERING_SEED_OFFSET',
    'Batches',
    'DecidedReplay',
    'DecisionRouter',
    'DecisionVariation',
    'Evaluated',
    'FittedScreen',
    'Leg',
    'RandomScreen',
    'Route',
    'RouteChoice',
    'RouteRule',
    'RoutingPolicy',
    'ScoredModel',
    'ScreeningOracle',
    'ScreeningRule',
    'Selection',
    'Steering',
    'SurrogateFit',
    'VariationPolicy',
    'VariationRule',
    'best_model',
    'build_steered_solver',
    'context_features',
    'feasible_front',
    'fit_surrogate',
    'natural',
    'predictive',
    'probability_of_feasibility',
    'proposal_accuracy',
    'steer_round',
    'steering_refusal',
    'surrogate_candidates',
    'surrogate_proposals',
    'surrogate_selection',
]
