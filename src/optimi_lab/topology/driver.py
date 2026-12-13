"""The topology loop: continuation stages of a gradient method over a :class:`~.provider.TopologyProblem`.

Each :class:`Continuation` stage sets the projection sharpness ``beta`` and runs the optimizer from the
previous stage's design; the optimizer restarts with the stage (its asymptotes and multipliers describe
the old projection, not the new one). A stage ends when the design moves less than ``tol`` (max norm),
when its ``iterations`` run out, or when the optimizer converges; ``max_iter`` caps the whole run.

Optimizers (:class:`Optimizer`): MMA and GCMMA are the library's own
(:func:`optimi_lab.solver.moving_asymptotes.mma`, any number of constraints, either sign of sensitivity);
OC is the optimality-criteria fixed point (Bendsoe 1995; "top88"), for ONE constraint whose sensitivity
is positive and an objective that only falls as density rises, as in compliance minimization.

Every evaluation is an :class:`Iteration` of the run's history: stage, ``beta``, objective (raw, the KS
aggregate when robust), the normalized constraints (``<= 0`` is feasible), the max-norm design change and
the nominal realization's grayness. GCMMA's rejected inner candidates are evaluations too, and are recorded.

A NUMERICAL failure inside the loop (a singular or non-finite linear solve, a floating-point error) is a
:class:`TopologyFailure` naming WHERE it arose -- the provider evaluation (physics, filter, projection) or the
optimizer step between evaluations (MMA's subproblem) -- with the evaluation, stage and ``beta``; the original
exception is its ``__cause__``. A bare ``Singular matrix`` after two hours names nothing (HPC 7967593).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from numbers import Integral
from typing import Any

import numpy as np
from numerics_lab.linear import LinearSolveError

from optimi_lab.core.errors import coerce_enum, refuse
from optimi_lab.solver.moving_asymptotes import MMAState, mma
from optimi_lab.topology.checkpoint import CheckpointContext, ContinuationState, Iteration, stage_converged
from optimi_lab.topology.density import ROBUST_ETAS, DensityFilter, DesignChain, HelmholtzFilter
from optimi_lab.topology.provider import Continued, PhysicsProvider, TopologyPoint, TopologyProblem, constraint_rows

__all__ = [
    'DEFAULT_CONTINUATION',
    'Continuation',
    'Optimizer',
    'TopologyFailure',
    'TopologyResult',
    'topology_optimize',
]

_OC_DAMPING = 0.5


class Optimizer(StrEnum):
    """The update rules :func:`topology_optimize` accepts."""

    MMA = 'mma'
    GCMMA = 'gcmma'
    OC = 'oc'


@dataclass(frozen=True, slots=True)
class Continuation:
    """Projection sharpness per stage (non-decreasing), the evaluation budget per stage, the settle tolerance."""

    betas: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
    iterations: int = 40
    tol: float = 1e-3

    def __post_init__(self) -> None:
        if not self.betas or any(b < 0.0 for b in self.betas) or list(self.betas) != sorted(self.betas):
            refuse(f'continuation betas must be a non-empty, non-decreasing run of non-negatives, got {self.betas}')
        if self.iterations < 1 or not self.tol > 0.0:
            refuse(f'a stage needs iterations >= 1 and tol > 0, got {self.iterations} and {self.tol}')


#: Five doublings of beta from 1, 40 evaluations each.
DEFAULT_CONTINUATION = Continuation()


@dataclass(frozen=True, slots=True, eq=False)
class TopologyResult:
    """The final design variables, its physical realizations, and the run's history."""

    design: np.ndarray
    physical: tuple[np.ndarray, ...]
    history: tuple[Iteration, ...]

    @property
    def nominal(self) -> np.ndarray:
        """The nominal realization (the middle threshold's physical density)."""
        return self.physical[len(self.physical) // 2]


#: The numerical failures a :class:`TopologyFailure` names; a refusal (a declaration) passes through untouched.
NUMERICAL_FAILURES = (np.linalg.LinAlgError, ArithmeticError, LinearSolveError)


class TopologyFailure(RuntimeError):
    """A numerical failure of the topology loop: *where*, at which *evaluation* (1-based), *stage* and *beta*."""

    def __init__(self, where: str, *, evaluation: int, stage: int, beta: float, cause: BaseException) -> None:
        self.where, self.evaluation, self.stage, self.beta = where, evaluation, stage, float(beta)
        super().__init__(
            f'{where} failed at evaluation {evaluation} (stage {stage}, beta = {self.beta:g}): '
            f'{type(cause).__name__}: {cause}'
        )


class _Settled(Exception):
    def __init__(self, design: np.ndarray, *, finished: bool) -> None:
        super().__init__('settled')
        self.design, self.finished = design, finished


def _oc_step(evaluation: TopologyPoint, move: float) -> np.ndarray:
    """The optimality-criteria update, bisecting the multiplier on the linearized constraint."""
    point = evaluation.linearization
    if point.c.size != 1:
        refuse(f'OC takes exactly one constraint, this problem has {point.c.size} -- use mma')
    z, df, dc = point.x, np.minimum(point.df[0], 0.0), point.dc[0]
    if np.any(dc <= 0.0):
        refuse('OC needs a constraint whose sensitivity is positive everywhere -- use mma')
    low, high = 0.0, 1e9
    candidate = z
    while (high - low) > 1e-9 * (low + high):
        lam = 0.5 * (low + high)
        candidate = np.clip(z * (-df / (lam * dc)) ** _OC_DAMPING, np.maximum(0.0, z - move), np.minimum(1.0, z + move))
        if point.c[0] + dc @ (candidate - z) > 0.0:
            low = lam
        else:
            high = lam
    return candidate


def topology_optimize(
    provider: PhysicsProvider,
    density_filter: DensityFilter | HelmholtzFilter,
    *,
    optimizer: Optimizer | str = Optimizer.MMA,
    continuation: Continuation = DEFAULT_CONTINUATION,
    robust: bool = False,
    etas: tuple[float, ...] = ROBUST_ETAS,
    x0: np.ndarray | None = None,
    max_iter: int | None = None,
    ks_rho: float = 40.0,
    move: float = 0.2,
    case_identity: str | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume: Mapping[str, Any] | None = None,
) -> TopologyResult:
    """Minimize *provider*'s objective under its constraints over density, through *density_filter*.

    *robust* projects at every threshold of *etas* (else at the middle one only); *x0* defaults to the
    uniform design at 0.5; *move* caps each step's change of a design variable. *max_iter*, when given, is
    a positive integer cap on optimizer evaluations, not on individual physical realizations.

    *checkpoint* receives plain data after accepted points and at continuation boundaries for the caller
    to persist. *resume* takes that data back without repeating an accepted evaluation; it and a warm-start
    *x0* are mutually exclusive. Both require the caller's *case_identity*, identifying the unchanged physics
    and its inputs. The driver checks all settings, ordered cells and the filter before evaluating.
    """
    optimizer = coerce_enum(Optimizer, optimizer, 'the topology optimizer')
    if resume is not None and x0 is not None:
        refuse('use a topology checkpoint or an x0 warm start, not both')
    if max_iter is not None and (isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1):
        refuse(f'topology max_iter must be a positive integer evaluation budget, got {max_iter!r}')
    chain = DesignChain(density_filter, etas=etas if robust else (etas[len(etas) // 2],))
    n = provider.domain.n_design
    budget = int(max_iter) if max_iter is not None else len(continuation.betas) * continuation.iterations
    context = None
    restored = None
    if checkpoint is not None or resume is not None:
        context = CheckpointContext.of(
            case_identity,
            density_filter,
            {
                'optimizer': optimizer.value,
                'betas': [float(beta) for beta in continuation.betas],
                'iterations': continuation.iterations,
                'tol': float(continuation.tol),
                'budget': budget,
                'robust': robust,
                'etas': [float(eta) for eta in etas],
                'ks_rho': float(ks_rho),
                'move': float(move),
                'responses': [asdict(response) for response in provider.responses],
            },
        )
        if resume is not None:
            row_count = sum(1 for _ in constraint_rows(provider.responses, chain))
            restored = context.restore(resume, constraint_count=row_count)
    initial = np.full(n, 0.5) if x0 is None else np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
    first = 0 if restored is None else restored.stage
    design = initial if restored is None else restored.design
    accepted = design if restored is None else restored.accepted
    history = [] if restored is None else list(restored.history)
    problem = TopologyProblem(
        provider, chain, ks_rho=ks_rho, objective_scale=None if restored is None else restored.scale
    )
    stages = len(continuation.betas)
    if history:
        chain.beta = history[-1].beta

    def publish(stage: int, upcoming: np.ndarray, last: np.ndarray, state: MMAState | None = None) -> None:
        if checkpoint is not None and context is not None:
            scale = problem.objective_scale
            if scale is None:
                refuse(
                    'a topology checkpoint is published only after the first evaluation fixed the objective scale -- evaluate a point before publishing'
                )
            checkpoint(context.record(ContinuationState(stage, upcoming, last, scale, tuple(history), state)))

    for stage in range(first, stages):
        beta = continuation.betas[stage]
        chain.beta = float(beta)
        if isinstance(provider, Continued):
            provider.at_beta(chain.beta)
        already_evaluated = sum(it.stage == stage for it in history)
        previous = [accepted if already_evaluated else design]
        last: list[TopologyPoint] = []

        def evaluate(z: np.ndarray, stage=stage, beta=beta, previous=previous, last=last):
            try:
                evaluation = problem.evaluate(z)
            except NUMERICAL_FAILURES as exc:
                where = 'the provider evaluation'
                raise TopologyFailure(where, evaluation=len(history) + 1, stage=stage, beta=beta, cause=exc) from exc
            change = float(np.max(np.abs(z - previous[0])))
            history.append(
                Iteration(stage, beta, evaluation.objective, evaluation.constraints, change, evaluation.grayness)
            )
            previous[0] = z.copy()
            last[:] = [evaluation]
            in_stage = sum(it.stage == stage for it in history)
            if len(history) >= budget or stage_converged(in_stage, change, continuation.tol):
                raise _Settled(z.copy(), finished=len(history) >= budget)
            return evaluation.linearization

        def accepted_mma(state: MMAState, stage: int = stage) -> None:
            publish(stage, state.point.x, state.point.x, state)

        finished = False
        try:
            if optimizer is Optimizer.OC:
                z = design
                for iteration in range(already_evaluated, continuation.iterations):
                    evaluate(z)
                    at_limit = iteration + 1 == continuation.iterations
                    if at_limit and stage + 1 == stages:
                        break  # no next evaluation: the published design must be the one just measured
                    z = _oc_step(last[0], move)
                    if not at_limit:
                        publish(stage, z, previous[0])
                design = z
            else:
                solution = mma(
                    evaluate,
                    design,
                    np.zeros(n),
                    np.ones(n),
                    conservative=optimizer is Optimizer.GCMMA,
                    max_iterations=continuation.iterations,
                    move=move,
                    resume=restored.mma if restored is not None and stage == first else None,
                    checkpoint=accepted_mma if checkpoint is not None else None,
                )
                design = solution.x
        except _Settled as settled:
            design = settled.design
            finished = settled.finished
        except NUMERICAL_FAILURES as exc:  # not inside an evaluation: the optimizer's own step after the last one
            where = f'the {optimizer.value} optimizer step'
            raise TopologyFailure(where, evaluation=len(history), stage=stage, beta=beta, cause=exc) from exc
        accepted = previous[0]
        publish(stages if finished else stage + 1, design, accepted)
        if finished:
            break
    return TopologyResult(design, chain.forward(design), tuple(history))
