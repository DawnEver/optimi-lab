"""Compositions of solvers: a chain, scalarisation scans, multistart, restarts (IPOP), and warm starts.

Every composition here is a :class:`Chain` -- solvers run one after another, the next built (lazily)
when the current one concludes -- so a scan, a multistart and a restart schedule differ only in how
their solvers are made:

* :func:`scalarisation_scan` -- one single-score solver per weight vector, each minimizing a
  scalarisation of the objectives (B0-02: the scalarisation's declared reach is what the scan can
  reach, so a weighted-sum scan of a concave front returns its ends only);
* :func:`multistart` -- one local solver per start point of a scrambled Sobol set;
* :func:`restarts` -- ``count`` solvers from one factory taking the restart index; IPOP-CMA-ES is
  restarts whose population doubles (:func:`ipop_cmaes`);
* :func:`memetic` -- a global solver for a fixed number of evaluations, then a local (gradient) solver
  from each of its ``polish`` best complete designs: the hybrid population -> gradient refinement.

:func:`warm_start` turns an archive's complete results into the unit-cube rows a population solver
takes as ``initial=``: its constrained Pareto ranking, crowding broken, best first. In a run over the
same record a re-asked design is answered from that record rather than evaluated again.
"""

import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
from lab_commons.outcomes import Status

from optimi_lab.archive import Archive
from optimi_lab.core import SampleKind, SampleSpec, refuse, sample
from optimi_lab.operator import Scalarisation, crowding_select, tchebycheff
from optimi_lab.oracle import Action, Capability, Result
from optimi_lab.problem import Embedding, Problem
from optimi_lab.solver.cmaes import cmaes
from optimi_lab.solver.protocol import Solver
from optimi_lab.solver.scoring import score_rows

__all__ = ['Capped', 'Chain', 'ipop_cmaes', 'memetic', 'multistart', 'restarts', 'scalarisation_scan', 'warm_start']


class Chain:
    """Run *solvers* one after another; done when the last has concluded."""

    def __init__(self, solvers: Iterable[Solver]) -> None:
        self._pending: Iterator[Solver] = iter(solvers)
        self._current: Solver | None = next(self._pending, None)
        self.finished: list[Solver] = []

    def _advance(self) -> None:
        while self._current is not None and self._current.done:
            self.finished.append(self._current)
            self._current = next(self._pending, None)

    def ask(self, capacity: int) -> Sequence[Action]:
        self._advance()
        return [] if self._current is None else self._current.ask(capacity)

    def tell(self, results: Sequence[Result]) -> None:
        if self._current is None:
            refuse('the chain has concluded; nothing it asked is outstanding')
        self._current.tell(results)

    @property
    def done(self) -> bool:
        self._advance()
        return self._current is None


def scalarisation_scan(
    problem: Problem,
    capability: Capability,
    *,
    local: Callable[..., Solver],
    weights: np.ndarray,
    scalarisation: Scalarisation = tchebycheff,
    reference: np.ndarray | None = None,
    **settings: object,
) -> Chain:
    """One ``local(problem, capability, scalarise=..., **settings)`` per weight row, chained.

    ``reference`` is the scalarisation's reference point in the minimized normalized frame (None:
    the origin, the ideal of a frame normalized onto ``[0, 1]``).
    """
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    if weights.shape[1] != len(problem.objectives):
        refuse(f'one weight per objective: weights {weights.shape} for {len(problem.objectives)} objectives')
    point = np.zeros(weights.shape[1]) if reference is None else np.asarray(reference, dtype=float)

    def bound(row: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        return lambda values: scalarisation(values, row, point)

    return Chain(local(problem, capability, scalarise=bound(row), **settings) for row in weights)


def multistart(
    problem: Problem,
    capability: Capability,
    *,
    local: Callable[..., Solver],
    starts: int,
    seed: int = 0,
    **settings: object,
) -> Chain:
    """``local`` from each of *starts* scrambled-Sobol points of the unit cube, chained."""
    points = sample(problem.space.width, SampleSpec(kind=SampleKind.SOBOL, n_samples=starts, seed=seed))
    return Chain(
        local(problem, capability, start=point, seed=seed + index, **settings) for index, point in enumerate(points)
    )


def restarts(factory: Callable[[int], Solver], count: int) -> Chain:
    """``factory(0)``, then ``factory(1)`` once it concludes, ... ``count`` solvers in all."""
    if count < 1:
        refuse(f'restarts needs count >= 1, got {count!r}')
    return Chain(factory(index) for index in range(count))


def ipop_cmaes(
    problem: Problem,
    capability: Capability,
    *,
    count: int = 9,
    population: int | None = None,
    factor: int = 2,
    seed: int = 0,
    **settings: object,
) -> Chain:
    """IPOP-CMA-ES (Auger and Hansen, 2005): each restart multiplies the population by *factor*."""
    width = Embedding.declared(problem.space, settings.get('embedding')).width  # type: ignore[arg-type]
    base = population if population is not None else 4 + int(3 * np.log(width))
    return restarts(lambda k: cmaes(problem, capability, population=base * factor**k, seed=seed + k, **settings), count)


class Capped:
    """Cap a stage's asks and keep what was told, without taking over the run's identity cache.

    Every other attribute (``best``, ``design()``, ...) is the capped solver's own.
    """

    def __init__(self, solver: Solver, evaluations: int, *, distinct: bool, repeat_limit: int | None) -> None:
        if evaluations < 1:
            refuse(f'evaluations must be at least 1, got {evaluations!r}')
        self._solver, self._cap = solver, evaluations
        self._distinct = distinct
        self._repeat_limit = repeat_limit
        self._asked = 0
        self._pending = 0
        self._seen: set[str] = set()
        self._decided: set[str] = set()
        self._repeats = 0
        self.results: list[Result] = []

    def __getattr__(self, name: str) -> object:
        return getattr(self._solver, name)

    def ask(self, capacity: int) -> Sequence[Action]:
        actions = self._solver.ask(min(capacity, self._cap - self._asked)) if self._asked < self._cap else []
        if self._distinct:
            keys = {action.identity.key for action in actions}
            self._repeats = self._repeats + len(actions) if keys and keys <= self._decided else 0
            self._seen.update(keys)
            self._asked = len(self._seen)
            self._pending += len(actions)
        else:
            self._asked += len(actions)
        return actions

    def tell(self, results: Sequence[Result]) -> None:
        self.results.extend(results)
        if self._distinct:
            self._pending -= len(results)
            self._decided.update(r.action.identity.key for r in results if r.cell.status.decided)
        self._solver.tell(results)

    @property
    def done(self) -> bool:
        if self._distinct:
            stalled = self._repeat_limit is not None and self._repeats >= self._repeat_limit
            return self._pending == 0 and (self._asked >= self._cap or stalled or self._solver.done)
        return len(self.results) >= self._cap or self._solver.done


def memetic(
    problem: Problem,
    capability: Capability,
    *,
    explore: Solver,
    evaluations: int,
    refine: Callable[[Problem, Capability, Mapping[str, object]], Solver],
    polish: int = 1,
    distinct_exploration: bool = False,
    repeat_limit: int | None = None,
) -> Chain:
    """*explore* for *evaluations* actions, then ``refine(problem, capability, start)`` from its *polish* best designs.

    "Best" is the constrained Pareto ranking with crowding broken (as :func:`warm_start`), over the complete
    results the exploration was told; the refinements run one after another, the best design's first.

    With *distinct_exploration*, count action identities rather than asks and keep the last complete
    observation of each action. Then rank those observations by constrained front and crowding before
    taking the first ranked observation per canonical design. Replicates count as distinct evaluations
    but not distinct starts. The run's existing cache still tells repeated results in place.
    *repeat_limit* optionally ends distinct exploration after that many asks across consecutive
    batches containing only already-decided actions, even before spending its cap. By default
    (``None``) no such cutoff is applied.

    Raises:
        Refusal: the exploration told no complete result -- there is no design to refine from.

    """
    if polish < 1:
        refuse(f'polish must be at least 1, got {polish!r}')
    if repeat_limit is not None:
        if isinstance(repeat_limit, (bool, np.bool_)):
            refuse('repeat_limit must be a positive integer')
        try:
            repeat_limit = operator.index(repeat_limit)
        except TypeError:
            refuse('repeat_limit must be a positive integer')
        if repeat_limit < 1:
            refuse('repeat_limit must be a positive integer')
        if not distinct_exploration:
            refuse('repeat_limit requires distinct_exploration')
    head = Capped(explore, evaluations, distinct=distinct_exploration, repeat_limit=repeat_limit)

    def stages() -> Iterator[Solver]:
        yield head
        complete = [r for r in head.results if r.cell.status is Status.OK]
        if distinct_exploration:
            complete = list({r.action.identity.key: r for r in complete}.values())
        if not complete:
            refuse(
                f'the exploration told no complete design in its {len(head.results)} evaluation(s); nothing to refine'
            )
        values, violation = score_rows(problem, None, complete)
        selected = (
            _distinct_start_rows(problem, complete, values, violation, polish)
            if distinct_exploration
            else crowding_select(values, min(polish, len(complete)), violation=violation)
        )
        for index in selected:
            yield refine(problem, capability, complete[index].action.design)

    return Chain(stages())


def _distinct_start_rows(
    problem: Problem, complete: Sequence[Result], values: np.ndarray, violation: np.ndarray, count: int
) -> np.ndarray:
    """Filter the global ranking without re-ranking the surviving representatives."""
    designs = [problem.identify(result.action.design).key for result in complete]
    chosen: dict[str, int] = {}
    for index in crowding_select(values, len(complete), violation=violation, order_full_fronts=True):
        chosen.setdefault(designs[index], int(index))
        if len(chosen) == count:
            break
    return np.array(list(chosen.values()), dtype=np.intp)


def warm_start(archive: Archive, n: int, embedding: Embedding | None = None) -> np.ndarray:
    """The rows of the archive's *n* best complete designs (constrained front, then crowding), embedded
    by *embedding* -- the one the warm-started solver is given (none: the space's own unit cube).
    """
    problem = archive.problem
    embedding = Embedding.declared(problem.space, embedding)
    results = archive.complete()
    if not results:
        refuse('the archive holds no complete result to warm-start from')
    values, violation = score_rows(problem, None, results)
    keep = crowding_select(values, min(n, len(results)), violation=violation)
    return np.array([embedding.encode(results[i].action.design) for i in keep])
