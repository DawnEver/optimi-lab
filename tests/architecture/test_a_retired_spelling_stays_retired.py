"""What has been RETIRED from `optimi_lab`, and the scan that makes a resurrection impossible.

THIS REGISTRY HAS A SUBJECT, which is the only reason it exists. Two breaking refactors in
September 2026 deleted public names outright -- deliberately, with no compat shim and no
deprecation alias -- and recorded which ones only in their commit messages. A commit message is
read once. A deletion is an event; a retirement is a standing property, and the spelling comes
back through a copied example, a stale branch, a resurrected doc or an agent working from an old
snippet. An EMPTY registry would be the vacuous green this family refuses; this one is populated
from names that were actually removed, and the scan below is what is responsible for keeping them
gone rather than anyone's memory of having deleted them.

WHAT BELONGS HERE: a symbol or module basename that must no longer appear anywhere in `src/`,
`tests/`, `scripts/` or `.claude/`. Every entry names its REPLACEMENT, so the failure message
tells a reader what to write instead rather than only what not to. An entry is a hard NO; if it
needs an exception it is not retired yet.

THE COST OF REGISTERING, discovered here exactly as it was discovered upstream: **a hard NO
applies to the EXPLANATION as much as to a caller.** Registering these names reddened three
docstrings that were describing their own removal, because the scan does not know prose from code
and is right not to -- a copied example is precisely how a dead spelling comes back. So those
docstrings now name the SHAPE of what went and point here, which is why they read the way they do.
This module is the one place a retired spelling may be written, and it excludes itself by path.

THE MATCH IS ON IDENTIFIER BOUNDARIES, not substrings. Plain substring matching cannot hold any
prefix-or-suffix rename -- registering `foo` when the replacement is `all_foo` flags every use of
the replacement, so the entry could never be green and would simply never be written, leaving the
guarantee quietly absent rather than loudly broken.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from dev_lab.dev import floors
from dev_lab.dev.retired import FAMILY, Row, row_defects

#: The class rules of dev_lab.dev.retired (D625) judged over ``(replacement, decision, class)`` rows; the rows
#: carry no date, so a fixed one stands in and only the class rules (and a missing class) can fail.
_SINCE = '2026-12-10'


def refusals(rows: Mapping[str, tuple[str, ...]]) -> list[str]:
    found: list[str] = []
    for spelling, entry in rows.items():
        if len(entry) != 3:
            found.append(f'{spelling!r}: unclassified -- a row is (replacement, decision, class)')
            continue
        new, why, cls = entry
        row = Row(
            'public-name', spelling, cls, _SINCE, FAMILY, door=new, new=new if cls == 'renamed' else '', ruling=why
        )
        found += [f'{spelling!r}: {defect}' for defect in row_defects(row)]
    return found


_ROOT: Final = Path(__file__).resolve().parents[2]

#: A retired spelling to (its REPLACEMENT -- what a reader who reaches for the old name writes now --, the
#: decision that retired it, its class -- `dev_lab.dev.retired`, keep-valuable-options).
#: Taken from the two breaking commits that removed them, `refactor(core)!` and
#: `refactor(algorithms,surrogates)!`.
_SEP = '2026-09, refactor(core)! and refactor(algorithms,surrogates)!: the 0.3 surface removed with no shim'
_P8 = 'P8 (D30): the 0.3 evaluation/record/driver surface replaced by the II.7 layers over lab_commons.outcomes'
_P12 = 'P12 (D69-D115): the 0.3 algorithm package split by layer, operators (L5) and solvers (L7)'
_P10 = 'P10 (D42-D58): the scikit-learn-backed surrogates replaced by the self-implemented L6 package'
_A1 = 'A1 (learn-lab plan, 2026-11-07): the L6 model package moved whole to learn-lab'
_PL = '2026-11-17: one power law in the family, learn-lab PowerLaw'
RETIRED: Final[dict[str, tuple[str, str, str]]] = {
    # The single `inf` sentinel folded into the output matrix, defined byte-identically in two
    # modules. A non-OK cell now holds NaN and cannot be read as "very bad".
    'PENALTY_VALUE': ('optimi_lab.core.outcomes.Outcome, one per cell', _SEP, 'baggage'),
    # The flag that let predicted values be scored as if measured.
    'use_surrogate_model': ('learn_lab.protocol.Prediction, filed (if at all) as Evidence.PREDICTED', _SEP, 'renamed'),
    # A list-valued parameter defaulting to `[]`, read at `[0]`, repaired by aliasing one dict.
    'base_params_dict_list': ('optimi_lab.core.space.Variable', _SEP, 'renamed'),
    # The post-training validity flag, consulted by nothing.
    'check_valid': ('a fitted model is the value fit returns; there is no unfitted state to check', _SEP, 'baggage'),
    # The eleven one-regressor modules and the two base modules they shared.
    'surrogate_model_base': ('learn_lab.models.response (one module per model family)', _SEP, 'renamed'),
    'mixture_surrogate_model': ('learn_lab.models.response.Ensemble', _SEP, 'renamed'),
    'pso_operators': ('optimi_lab.operator (pso_velocity, pso_position)', _SEP, 'renamed'),
    # The `key@oc<N>@max|min` grammar and the package that parsed it.
    'object_function': ('optimi_lab.problem.Objective, whose fields are not a parse', _SEP, 'renamed'),
    # P8 (plan PLAN-engines-and-one-outcome-vocabulary, D30): the 0.3 evaluation/record/driver
    # surface, replaced by the II.7 layers over lab_commons.outcomes. Dotted spellings where the bare
    # name now means something else (`Record` is outcomes.Record, `SCREENED` an outcomes.Status).
    'Evaluation': ('optimi_lab.oracle.Result -- an outcomes.Cell per action', _P8, 'renamed'),
    'Outcome': ('lab_commons.outcomes.Status, which knows its DECIDED/RETRYABLE family', _P8, 'renamed'),
    'core.outcomes': ('lab_commons.outcomes', _P8, 'renamed'),
    'core.optimize': ('optimi_lab.run.run, filing into an outcomes.Record', _P8, 'renamed'),
    'core.routing': ('a policy-layer screen (L8, D143) emitting Status.SCREENED cells', _P8, 'renamed'),
    'Router': ('a policy-layer screen (L8, D143)', _P8, 'renamed'),
    'core.protocols': ('optimi_lab.solver.Solver and optimi_lab.oracle.Oracle', _P8, 'renamed'),
    'Proposer': ('optimi_lab.solver.Solver', _P8, 'renamed'),
    'Evaluator': ('optimi_lab.oracle.Oracle', _P8, 'renamed'),
    'Tunable': ('settings fixed at construction; adaptation is the policy layer (L8)', _P8, 'renamed'),
    'retune': ('settings fixed at construction; adaptation is the policy layer (L8)', _P8, 'renamed'),
    'steer': ('the policy layer (L8)', _P8, 'renamed'),
    'build_proposer': ('a factory returning a Solver: nsga2(problem, capability, spec=...)', _P8, 'renamed'),
    'PopulationProposer': ('optimi_lab.solver.PopulationSolver', _P8, 'renamed'),
    'EvolutionaryProposer': ('optimi_lab.solver.EvolutionarySolver', _P8, 'renamed'),
    'SwarmProposer': ('optimi_lab.solver.SwarmSolver', _P8, 'renamed'),
    'DecompositionProposer': ('optimi_lab.solver.DecompositionSolver', _P8, 'renamed'),
    'intelligent_algorithm.proposers': ('optimi_lab.solver.population', _P8, 'renamed'),
    'SampleKind.IMPORT': ('evaluate the points you already have; a matrix handed in is not a sample', _P8, 'baggage'),
    'optimi_lab.benchmarks': (
        'optimi_lab.metric (indicators); problems with known fronts live in tests/benchmarks',
        _P8,
        'renamed',
    ),
    'core.space': ('optimi_lab.problem.Space and optimi_lab.problem.Objective', _P8, 'renamed'),
    'core.constraints': (
        'optimi_lab.problem constraint kinds (Linear, Explicit, BlackBox, Chance, Path)',
        _P8,
        'renamed',
    ),
    'VariableSet': ('optimi_lab.problem.Space', _P8, 'renamed'),
    'ObjectiveSet': ('Problem.objectives, a tuple of optimi_lab.problem.Objective', _P8, 'renamed'),
    'ConstraintSet': ('Problem.constraints, a tuple of constraint kinds', _P8, 'renamed'),
    'Direction': ('optimi_lab.problem.Sense', _P8, 'renamed'),
    'to_minimization': ('optimi_lab.problem.Objective.minimized (fixed normalization, signed)', _P8, 'renamed'),
    # P12 (plan D69-D115): the 0.3 algorithm package split by layer -- operators (L5) and solvers (L7).
    'intelligent_algorithm': (
        'optimi_lab.operator (operators) and optimi_lab.solver (solvers and factories)',
        _P12,
        'renamed',
    ),
    'intelligent_algorithm.algorithms': ('optimi_lab.solver.evolutionary', _P12, 'renamed'),
    '_reference_directions': ('optimi_lab.operator.das_dennis', _P12, 'renamed'),
    # P10 (plan D42-D58): the scikit-learn-backed surrogate package, replaced by the self-implemented
    # L6 package. Each model is a frozen declaration whose fit returns its fitted model.
    'surrogate_model': ('learn_lab.models.response', _P10, 'renamed'),
    'SurrogateModel': (
        'a model declaration from learn_lab.models.response (e.g. GaussianProcess, Forest)',
        _P10,
        'renamed',
    ),
    'MixtureSurrogate': ('learn_lab.models.response.Ensemble', _P10, 'renamed'),
    'SURROGATE_KEYS': ('learn_lab.registry.SURROGATES', _P10, 'renamed'),
    'score_regression': ('learn_lab.validation.score', _P10, 'renamed'),
    'SCORE_METHODS': ('learn_lab.validation.SCORES', _P10, 'renamed'),
    'WEIGHT_METHODS': ('learn_lab.models.response.WEIGHTINGS', _P10, 'renamed'),
    'WeightMethod': ('learn_lab.models.response.WEIGHTINGS', _P10, 'renamed'),
    'fraction_or_count': ('Forest(max_features=<fraction in (0, 1]>), one reading', _P10, 'renamed'),
    # A1 (learn-lab plan, 2026-11-07): the L6 model package moved whole to the sibling library learn-lab; its
    # bench, which scores by Pareto front and feasibility (search domain), stayed as optimi_lab.surrogate.bench.
    # The import is what is retired; dated memory that names the old package is immutable history, so the
    # spelling registered is the import statement, which catches every module and submodule import.
    'from optimi_lab.model': (
        'from learn_lab.models.response | learn_lab.protocol | learn_lab.registry | learn_lab.validation import ... (the run generations: optimi_lab.analysis.generations); the bench is optimi_lab.surrogate.bench',
        _A1,
        'renamed',
    ),
    'import optimi_lab.model': ('import learn_lab (see the row above)', _A1, 'renamed'),
    # 2026-11-17: one power law in the family -- learn-lab's PowerLaw (fixed exponents, exact gradient).
    'power_law_fit': ('learn_lab.models.response.PowerLaw().fit(x, y)', _PL, 'renamed'),
}

#: The trees a retired spelling may not appear in. `archived/` and `examples/` are deliberately
#: outside it: the first is a record of what the package WAS, and a record that is rewritten when a
#: name is retired is no longer a record.
SCANNED: Final = ('src', 'tests', 'scripts', '.claude')

#: Directory NAMES inside those trees that a SECOND CHECKOUT owns. `.claude/worktrees/` holds one
#: full checkout per open lane, each with its own `src/`, `tests/` and `scripts/`, so this scan read
#: 3926 files against a floor of 50 with a headroom of 25 -- and `SlackFloor` is what said so, which
#: is the arm working: a floor that far behind its population refuses only a total collapse.
#:
#: A worktree is judged by the run that happens inside it, which is the kit's own words about the
#: code walk. Added 2026-10-03, for the same reason as the identical line in the kit's and the sibling lab's
#: copies of this guard -- and this is the third guard in THIS repo to need it.
SECOND_CHECKOUTS: Final = frozenset({'worktrees'})

#: Floors. Both directions matter: a registry with nothing in it proves nothing, and a scan that
#: reached three files reports exactly what a clean tree reports. Measured 2026-09-15.
#: RE-MEASURED 2026-09-18: 7 spellings registered.
#: RE-TAKEN 2026-10-18 by P12 (population methods): 37 spellings registered.
#: RE-TAKEN 2026-10-18 AT 44: P10 (surrogates, the L6 model package) read 47 spellings.
REGISTRY_FLOOR: Final = 44

#: THE OTHER SIDE OF ``REGISTRY_FLOOR``. Today's reading is 7 - 6 = 1.
REGISTRY_HEADROOM: Final = 5

#: RE-MEASURED 2026-09-18: the scan reaches 63 files. THE OLD NUMBER WAS 25, a slack of 38 that
#: would have passed a walk reaching two fifths of the tree; re-measured rather than absorbed by a
#: wider headroom.
#: RE-TAKEN 2026-10-04 AT 70, from 50: lab-commons ec5e8c5 and the consumer-facts merge read 77.
#: RE-TAKEN 2026-10-18 by P12 (population methods): the scan reached 145 files.
#: RE-TAKEN 2026-10-18 AT 150: the P9 + P12 merge read 164.
#: RE-TAKEN 2026-10-18 AT 172: P10 (surrogates, the L6 model package) read 184.
#: RE-TAKEN 2026-10-18 AT 150: P9 merged onto P12 (operator, gradient solvers, ruling tests) read 168.
#: RE-TAKEN 2026-10-18 AT 208: P11 (model-based solvers, D59-D68) read 221; already red at c028663, which read 206.
#: RE-TAKEN 2026-10-18 AT 225: P14 (structured solvers, D126-D132) read 237; 329e959 (P11) read 221.
SCANNED_FILE_FLOOR: Final = 225

#: THE OTHER SIDE OF ``SCANNED_FILE_FLOOR``. Today's reading is 63 - 50 = 13.
SCANNED_FILE_HEADROOM: Final = 25

#: The one file allowed to write these spellings: this one. Every other mention is a resurrection,
#: including a comment explaining the retirement.
_SELF: Final = Path(__file__).resolve()

_SUFFIXES: Final = ('.py', '.md', '.toml', '.cfg', '.yaml', '.yml')


def matcher(spelling: str) -> re.Pattern[str]:
    """*spelling* as a whole identifier -- never as a substring of a longer one.

    This is what lets the registry hold a rename whose replacement CONTAINS the retired name.
    """
    return re.compile(rf'(?<![A-Za-z0-9_]){re.escape(spelling)}(?![A-Za-z0-9_])')


def scanned_files(root: Path) -> list[Path]:
    """Every text file under the scanned trees of *root*, this registry excluded."""
    return sorted(
        path
        for tree in SCANNED
        for path in (root / tree).rglob('*')
        if path.is_file()
        and path.suffix in _SUFFIXES
        and '__pycache__' not in path.parts
        and not SECOND_CHECKOUTS.intersection(path.relative_to(root).parts)
        and path.resolve() != _SELF
    )


def resurrections(files: list[Path], retired: Mapping[str, object]) -> dict[str, list[str]]:
    """THE GUARD. Each retired spelling to the files that still write it."""
    found: dict[str, list[str]] = {}
    for path in files:
        text = path.read_text(encoding='utf-8', errors='ignore')
        for spelling in retired:
            if matcher(spelling).search(text):
                found.setdefault(spelling, []).append(
                    path.relative_to(_ROOT).as_posix() if path.is_relative_to(_ROOT) else path.as_posix()
                )
    return found


def test_the_registry_has_a_subject() -> None:
    """A registry with nothing in it is not an enforcement, it is a file shaped like one."""
    floors.assert_floor(len(RETIRED), floor=REGISTRY_FLOOR, what='RETIRED-SPELLING registry')
    floors.assert_floor_still_binds(
        len(RETIRED), floor=REGISTRY_FLOOR, headroom=REGISTRY_HEADROOM, what='RETIRED-SPELLING registry'
    )
    unexplained = sorted(name for name, (replacement, _, _) in RETIRED.items() if not replacement.strip())
    assert not unexplained, (
        f'{unexplained} are registered with no replacement. A refusal that says only what not to write '
        f'sends the reader to the source for the answer it was supposed to hand them.'
    )


def test_no_retired_spelling_is_written_anywhere() -> None:
    """THE CHECK, over every scanned tree, with the size of the scan asserted before its verdict."""
    files = scanned_files(_ROOT)
    floors.assert_floor(len(files), floor=SCANNED_FILE_FLOOR, what='RETIRED-SPELLING (scanned trees)')
    floors.assert_floor_still_binds(
        len(files), floor=SCANNED_FILE_FLOOR, headroom=SCANNED_FILE_HEADROOM, what='RETIRED-SPELLING (scanned trees)'
    )
    found = resurrections(files, RETIRED)
    assert not found, '\n'.join(
        f'{spelling!r} is retired and still written in {where} -- write {RETIRED[spelling][0]} instead.'
        for spelling, where in sorted(found.items())
    )


def test_the_guard_names_a_planted_resurrection(tmp_path: Path) -> None:
    """THE CONTROL. Plant each retired spelling in a file and call the REAL guard on it."""
    planted = tmp_path / 'caller.py'
    planted.write_text('\n'.join(f'x = {name}' for name in RETIRED) + '\n', encoding='utf-8')
    found = resurrections([planted], RETIRED)
    assert set(found) == set(RETIRED), (
        f'the guard missed {sorted(set(RETIRED) - set(found))} when every one of them was planted in a '
        f'single file. A scan that cannot fail on a planted violation is not evidence about the tree.'
    )


def test_the_match_is_on_identifier_boundaries() -> None:
    """The limit that would otherwise make a prefix-or-suffix rename impossible to register."""
    pattern = matcher('object_function')
    assert pattern.search('from optimi_lab import object_function')
    assert pattern.search('module.object_function')
    assert not pattern.search('an_object_function()'), 'a longer identifier ending in the name is not it.'
    assert not pattern.search('object_functional'), 'a longer identifier starting with the name is not it.'


def test_the_scan_excludes_only_this_registry() -> None:
    """Only this registry may write the spellings -- not even a doc that explains them.

    Takes no `tmp_path`: it asks the REAL corpus which files are scanned, and a temporary tree
    would answer a question nobody asked.
    """
    files = scanned_files(_ROOT)
    assert _SELF not in {path.resolve() for path in files}, 'the registry must exclude itself.'
    assert any(path.suffix == '.md' for path in files), (
        'the scan reaches no markdown, so prose -- where a retired spelling survives longest -- is '
        'outside it, and the guarantee is narrower than it reads.'
    )


def test_every_retirement_is_classified() -> None:
    """keep-valuable-options: each row says what was lost; only a user ruling drops a capability."""
    assert refusals(RETIRED) == []


def test_an_unclassified_retirement_is_refused() -> None:
    """THE CONTROL: an unclassified row, and a dropped capability with no ruling, are both refused."""
    assert refusals({'old': ('new', 'why')}) != []
    assert refusals({'old': ('new', 'an agent refactor', 'capability-dropped')}) != []
