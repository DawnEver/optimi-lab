"""Optional terminal probes of nearby declared design bounds in normalized coordinates."""

from collections.abc import Callable, Iterator

import numpy as np

from optimi_lab.problem import Explicit, Linear, Problem, Relation

__all__ = ['refine']

type Point = np.ndarray
type Projection = Callable[[Point], Point | None]


def _level(value: Callable[[Point], float], bound: float, inward: int) -> Projection:
    """Iterate toward a level along the normalized gradient, probing only the closed form."""

    def project(start: Point) -> Point | None:
        point = start.copy()
        tol = 32 * np.finfo(float).eps * max(1.0, abs(bound))
        for _ in range(32):
            gap = value(point) - bound
            if np.isfinite(gap) and abs(gap) <= tol and gap * inward >= 0:
                return point
            step = np.cbrt(np.finfo(float).eps)
            slope = np.empty_like(point)
            probe = point.copy()
            for axis, coordinate in enumerate(point):
                lo, hi = max(0.0, coordinate - step), min(1.0, coordinate + step)
                probe[axis] = hi
                above = value(probe)
                probe[axis] = lo
                slope[axis] = (above - value(probe)) / (hi - lo)
                probe[axis] = coordinate
            norm = slope @ slope
            if not np.isfinite(norm) or norm == 0 or not np.isfinite(gap):
                return None
            trial = np.clip(point - (gap - inward * tol / 2) * slope / norm, 0.0, 1.0)
            if np.array_equal(trial, point):
                return None
            point = trial
        return None

    return project


def _face(axis: int, value: float) -> Projection:
    def project(point: Point) -> Point:
        result = point.copy()
        result[axis] = value
        return result

    return project


def _surfaces(problem: Problem) -> Iterator[Projection]:
    decode = problem.space.decode
    for c in problem.constraints:
        if isinstance(c, Explicit):
            yield _level(lambda x, f=c.function: f(decode(x)), c.bound, 1 if c.relation is Relation.AT_LEAST else -1)
        elif isinstance(c, Linear):

            def linear(x, coefficients=c.coefficients):
                design = decode(x)
                return sum(weight * float(design[name]) for name, weight in coefficients)

            if c.lo is not None:
                yield _level(linear, c.lo, 1)
            if c.hi is not None:
                yield _level(linear, c.hi, -1)
    for axis in range(problem.space.width):
        for face in (0.0, 1.0):
            yield _face(axis, face)


def refine(walk, problem: Problem, budget: int | None, best, retain):
    """Wrap a search generator; its ordinary scoring and evaluation counter stay authoritative."""
    surfaces = tuple(_surfaces(problem))
    reserve = max(1, len(surfaces) - 2 * problem.space.width)
    limit = None if budget is None else max(1, budget - reserve)
    seen = set()
    spent = 0
    batch = next(walk)
    while limit is None or spent < limit:
        asked = batch if limit is None else batch[: limit - spent]
        answer = yield asked
        spent += len(asked)
        seen.update(map(tuple, asked))
        if len(asked) < len(batch) or spent == limit:
            break
        try:
            batch = walk.send(answer)
        except StopIteration:
            break
    if best() is None:
        return
    center = best()[0]
    reach = min((np.max(np.abs(center - p)) for p in seen if not np.array_equal(center, p)), default=0.0)
    nearby = []
    for surface in surfaces:
        point = surface(center)
        if point is not None and 0 < (distance := np.max(np.abs(point - center))) <= reach:
            nearby.append((distance, surface))
    for _, surface in sorted(nearby, key=lambda row: row[0]):
        if budget is not None and spent >= budget:
            break
        point = surface(best()[0])
        if point is None or tuple(point) in seen:
            continue
        design = problem.space.decode(point)
        if any(c.violation(design) != 0 for c in problem.constraints if isinstance(c, (Explicit, Linear))):
            continue
        seen.add(tuple(point))
        score, violation = yield point[None]
        if violation[0] == 0 and score[0] <= best()[1]:
            retain(point, float(score[0]))
        spent += 1
