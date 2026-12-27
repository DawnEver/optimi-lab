"""WHERE EVERY DEV FILE'S MECHANISM LIVES -- this repo's half of the family migration, as data.

WHY THIS FILE EXISTS, AND THE MEASUREMENT THAT FORCED IT. `dev_lab.dev` publishes 49 top-level
modules plus 18 under `famtests` (re-counted 2026-09-19 from the installed kit, against 30 when this
paragraph was written), and this repo imports 21 of them. The migration that produced those imports
was never written down anywhere in this tree, so the remaining files under `scripts/` and
`tests/architecture/` were UNMEASURED -- and an unmeasured migration reads exactly like a finished
one. A downstream repo has had the answering shape since 2026-08-11
(`tests/architecture/layering/_placement_*.py`, composed into `PLACEMENT`: measured 2026-09-17 at 71
rows, 44 STAYS, 13 MOVES, 14 SPLITS). This is the same declaration for this repo, and it is a
DECLARATION ONLY: not one file is moved by the commit that lands it.

THE TEST THAT DECIDES A ROW, taken from the family's and re-stated in this repo's nouns: **does this
code name `optimi_lab` or an optimization concept?** If it does, it is this repo's and it STAYS. If
it does not, it is a mechanism and it MOVES. The third answer is the interesting one: a file that
does both must SPLIT, and naming the SEAM -- which half is family, which is local -- is more useful
than forcing it into a box it does not fit.

FOUR PROPERTIES ARE ENFORCED by `test_the_migration_boundary_is_declared.py`, and only the last
three are more than bookkeeping:

1. COMPLETENESS, WITH A FLOOR. Every runnable file under `scripts/` and every module under
   `tests/architecture/` must carry a row, and the scan that collects them must read at least
   `PLACEMENT_FLOOR` files. Without the first a new file is silently unplaced; without the second a
   walk that reached nothing reports what a fully classified tree reports.
2. A `STAYS` CLAIM MUST HAVE EVIDENCE -- the file names something this repo owns.
3. A `MOVES` CLAIM MUST SURVIVE THE CONVERSE -- its CODE names nothing this repo owns, because
   moving a file that does would carry an optimization fact into a vendor-neutral package.
4. A `STAYS` OR `SPLITS` FILE MUST BE MOSTLY THIS REPO'S, BY DENSITY. Property 2 is a HIT test and a
   hit is one line; property 4 asks how much NON-repo code surrounds it. A label the author picks is
   not a measurement, so `SPLITS` answers to the SAME bar as `STAYS` -- an unfinished split is a
   `BELOW_THE_BAR` row carrying its numbers, never a gentler standard.

WHAT THE MEASUREMENT CANNOT SEE, stated so a reader does not supply "everything":

* IT COUNTS LINES, NOT MEANING, and property 4 reads CODE rather than prose: a docstring naming
  optimization forty times counts zero.
* THE IDENTIFIER BOUNDARY CUTS BOTH WAYS. A repo fact written as a PATH, a NUMBER or a STRING
  LITERAL is invisible here. Several rows below are honest `BELOW_THE_BAR` entries for exactly that
  reason and say so.
* IT IS PYTHON-ONLY, which costs nothing here: measured 2026-09-17, `scripts/` holds three `.py`
  files and one `README.md`, and there is no shell script in either scanned tree. The sibling lab's twin
  of this table needs a named shell exemption; this one does not, and
  `test_the_shell_rows_are_exactly_the_named_set` -- which compares the scanned trees' shell files
  against an EMPTY `SHELL_ROWS` -- is what keeps that true rather than assumed.

THE `dev_lab.dev` MODULES THIS REPO DOES NOT IMPORT, and the ones whose absence is a FACT rather
than a gap (RE-MEASURED 2026-09-19, when this tree also imported the box lock and wait modules
retired upstream on 2026-10-13 -- this tree imports `agent_guard`, `agenthooks`, `bounded`,
`checkout`, `cjk`, `dep`, `docsite`, `docwidth`, `famconfig`, `famtests`,
`floors`, `hook_adoption`, `hook_install`, `hooks`, `installdoor`, `profile`, `rules`, `supersede`,
`verify`; the five arrivals since 2026-09-17 are `famconfig`, `famtests`, `floors`, `installdoor` and
`supersede`, and `netverb` appears in this tree only in the paragraph below that declares it absent):

* `selfbuild` and `shadow_build` -- NO SUBJECT, and the absence is correct rather than owed. Both
  are about a native extension rebuilt from the checkout you are standing in; measured 2026-09-17,
  this repo has no `rust/` tree, no `Cargo.toml`, no maturin and no compiled extension anywhere.
  There is nothing here to build a wheel from, so importing either would be a capability with no
  question to answer. The sibling lab has the subject and hand-rolled it.
* `netverb` -- NO SUBJECT IN THE SCANNED TREES. Measured 2026-09-17, no file under `scripts/` or
  `tests/architecture/` issues a network verb; the only git this tree runs is `git ls-files` and
  `git cherry`, which are local and reach no forge. `NETWORK-VERB` is declared absent in
  `scripts/deny_rules.py` for a DIFFERENT reason (no retry wrapper to name as a remedy), and the two
  readings agree.
* `ab_bench` -- SUBJECT PRESENT IN THE PACKAGE, ABSENT FROM THIS TABLE'S TREES. A library of
  interchangeable regressors and samplers is exactly the in-process seam `ab_bench` times, and one
  of its properties (a candidate that legitimately REFUSES an input another accepts) describes this
  package's registries. But measured 2026-09-17, nothing under `scripts/` or `tests/architecture/`
  times anything, interleaves anything or reports a median -- so there is no file to place, and
  saying where the subject actually lives is the row.
* `testfacts` -- NO HAND-ROLLED COPY HERE, AND NONE IS OWED, which is the difference from the
  sibling: that repo has a guard asking which modules SKIP and how many times, which is exactly the
  question `testfacts` answers, and it now delegates the whole reading. This tree reads its own test
  files with `ast` in `test_a_relative_tolerance_carries_its_floor.py` and
  `test_the_public_surface_is_declared.py` for a DIFFERENT question (an `approx` ratio with no floor
  under it, an `__all__` that resolves), neither of which `testfacts` answers. Correctly absent --
  the reason is the QUESTION being different, not the reading technique being different.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.famtests import density, placement
from dev_lab.dev.famtests.placement import SPLITS, STAYS, Placement

__all__ = [
    'BELOW_THE_BAR',
    'CEILING_ADMITS',
    'CEILING_REFUSES',
    'DELEGATION_HOMES',
    'MINIMUM_ADMITS',
    'MINIMUM_REFUSES',
    'MIN_REPO_DENSITY_PCT',
    'NOT_PLACED',
    'NOUN',
    'OWN_MECHANISM_CEILING',
    'PLACEMENT',
    'PLACEMENT_FLOOR',
    'PLACEMENT_HEADROOM',
    'REPO_NOUNS',
    'RUNNABLE_SUFFIXES',
    'SCANNED',
    'SHELL_ROWS',
    'is_justified',
    'measure',
    'nouns_in_code',
    'nouns_in_prose',
    'placed_files',
    'repo_root',
    'stays_rows',
]


def repo_root() -> Path:
    """Resolve this checkout: `tests/architecture/_placement.py` sits two directories below it."""
    return Path(__file__).resolve().parents[2]


#: The two trees this roster answers for. `src/` is the shipped library and has its own guards;
#: this table is about DEV files, which is where the family migration happens.
SCANNED: Final = ('scripts', 'tests/architecture')

#: A runnable file is a Python module or a shell script. The `.sh` half is here because the SCAN
#: must be able to see one: this tree holds none today, and a suffix set that could not match a
#: shell script would report that fact whether or not it stayed true.
RUNNABLE_SUFFIXES: Final = ('.py', '.sh')

#: Never authored, or carrying no knowledge to place: build output and agent memory. `__init__.py`
#: is NOT here: the kit's walk always omits it, because it carries no knowledge and so follows
#: whatever its directory does.
NOT_PLACED: Final = ('__pycache__', '.claude')

#: Words that make a file THIS repo's rather than any repo's. A HIT IS EVIDENCE, NOT A VERDICT:
#: nothing here classifies anything, and every row below was written by a human who read the file.
#: Matched with identifier boundaries, so `sampler` does not fire on `resampler`.
REPO_NOUNS: Final = (
    'optimi_lab',
    'optimi',
    'optimization',
    'optimization',
    'optimizer',
    'optimizers',
    'objective',
    'objectives',
    'pareto',
    'sampler',
    'samplers',
    'regressor',
    'regressors',
    'surrogate',
    'surrogates',
    'nsga',
    'moea',
)

#: THE ALTERNATION, built by `density.noun_pattern` with this repo's BOUNDARY POLICY stated rather
#: than baked into a regex nobody re-reads. `match_identifier_parts=False` is optimi-lab's answer and
#: the family does not agree on it: both labs and one downstream roster match WHOLE identifiers, so
#: `sampler` does not fire inside `resampler`, while a downstream repo's scripts roster widened to identifier
#: PARTS after measuring a file at 0.00% with its noun sitting inside a longer name. The kit refuses
#: the empty vocabulary outright, which a hand-built alternation could not.
NOUN: Final = density.noun_pattern(REPO_NOUNS, match_identifier_parts=False)

#: WHAT COUNTS AS DELEGATION rather than this file's own mechanism. A line merely CALLING something
#: imported from here is wiring, and counting it scores a COMPLETED migration as new local code --
#: measured upstream on a real re-point as own 39 -> 40 where the honest reading is 39 -> 31.
#: Both homes are real shared owners after the development kit split out of lab-commons.
DELEGATION_HOMES: Final = ('lab_commons', 'dev_lab')

#: MEASURED 2026-09-17: `scripts/` holds 3 runnable files and `tests/architecture/` holds 20 modules
#: once this roster's own two files are counted, for 23 rows. RE-MEASURED 2026-09-18 at 27 rows,
#: the arrival being `test_the_roster_is_re_read_against_the_kit.py`; the floor does not move
#: with an arrival, because a floor with no room below it is a second pin on the population
#: rather than a refusal of an unread walk. The floor sits below that with room
#: for ordinary deletion and far above the zero a broken walk returns. Finding NOTHING is vacuous
#: rather than green.
#: RE-TAKEN 2026-10-04 AT 35, from 20: the consumer-facts merge and the admission famtest read 39.
PLACEMENT_FLOOR: Final = 35

#: THE OTHER SIDE OF ``PLACEMENT_FLOOR``, which no roster in this family ever wrote: how far past its
#: floor the population may grow before the number stops separating a classified tree from an unread
#: walk and must be RE-MEASURED. Today's reading is 27 - 18 = 9.
PLACEMENT_HEADROOM: Final = 15

#: THE SHELL ROWS, NAMED, AND EMPTY. `measure` parses Python, so a `.sh` file in a scanned tree
#: cannot be measured by section 4 at all -- and this tree declares `.sh` RUNNABLE while holding
#: NONE of them. Before this set existed, the day one arrived `stays_rows` would have handed it to
#: `ast.parse` and section 4 would have ERRORED rather than failed: the worst of the three outcomes,
#: because it names no file and reads as a broken test rather than as an unmeasured row. the sibling lab's
#: roster has the answering shape and this is it. EMPTY is legal and is the state to be in; what it
#: buys is that a `.sh` row leaves section 4 by NAME rather than by crashing it.
SHELL_ROWS: Final[frozenset[str]] = frozenset()


# --------------------------------------------------------------------------- THE MANIFEST

#: Keys are repo-relative POSIX paths -- DATA, so a row written on Windows matches on Linux.
PLACEMENT: Final[dict[str, Placement]] = {
    'tests/architecture/test_the_layout_is_declared.py': Placement(
        STAYS,
        'Thin binder: the layout floor of this checkout; the walk and refusal are famtests.layout. '
        'MEASURED 2026-11-26: own=7 hits=0.',
    ),
    'tests/architecture/test_the_review_command_is_the_family_default.py': Placement(
        STAYS, 'Thin binder: the review table of this checkout; the refusal is famtests.reviewcommand.'
    ),
    'tests/architecture/test_modules_are_split_by_concept.py': Placement(
        STAYS, 'Thin binder: the tracked module population and empty size-split debt belong to this checkout.'
    ),
    'tests/architecture/test_tracked_files_do_not_cite_ephemeral_paths.py': Placement(
        STAYS, 'Thin binder: this checkout and its measured text-file floor; the scanner and control are shared.'
    ),
    'tests/architecture/test_config_keys_carry_no_unit.py': Placement(
        STAYS, 'This checkout owns its tracked TOML, Markdown and Python scan floors; the unit-key scanner is shared.'
    ),
    # ------------------------------------------------------------------ scripts/
    'scripts/deny_rules.py': Placement(
        STAYS,
        'A BINDER, and the file says so itself: the STATEMENT of every denied shape already moved to '
        '`dev_lab.dev.hooks`, and what is left is the REMEDY half, which is a fact about one '
        "tree -- `app_name='optimi_lab'`, the two rules this repo can offer an exit for, and the two "
        'it declares ABSENT (NETWORK-VERB, RAW-PROCESS-KILL). RE-MEASURED 2026-12-27 after the agent settings file kept one renderer, dev-lab`s: own=18 lines, down from own=24 on 2026-10-05 after AUTO-MODE-RUNS-THE-DOORS, up from own=17 on 2026-09-17, '
        'well under the 50-line binder ceiling. ITS SIBLING-LAB TWIN IS NEAR-IDENTICAL and that is not '
        'move evidence but the opposite: the differences are exactly the three things that ought to '
        'differ -- the app name, the prose, and one call -- so both files are already the thin local '
        'half a finished migration leaves behind.',
    ),
    'scripts/dep.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.dep`: the env_key, the refusal while a verdict holds this '
        "environment's seat and the anchor retirement are all upstream, and since lab-commons 96a90c8 who may "
        "block a change is the kit's own answer too, so this file supplies the ONE answer that is not -- that "
        "this tree's verdict records are the dated `verify/verify-*.log`. RE-MEASURED 2026-11-07: own=21 hits=0 after "
        'the anchors moved to the output tree, up from own=19 on 2026-10-18, itself down '
        "from own=22 on 2026-09-17 when it also named the box seat's holders. The seam is ALREADY CUT here, "
        'which is why this is a `STAYS` and not a `SPLITS`: `Port` is the shape upstream defined for exactly '
        'this residue, and this file is the residue.',
    ),
    'tests/architecture/test_the_install_doors_deliver_the_declared_kit.py': Placement(
        STAYS,
        'THE DECIDING FACT IS THE DOOR SET, WHICH IS FOUR PATHS IN THIS CHECKOUT AND NOTHING ELSE: '
        '`Makefile`, `README.md`, `.github/workflows/ci.yml` and `scripts/dep.py`. Which files in a tree can '
        'move an environment is not portable -- the sibling lab has a git hook and an update script where '
        'this one has a CI workflow -- so the named set IS the deliverable. Everything around it is the '
        "family's: `scan_doors`, `floating_requirements`, `unlocked` and `assert_doors_deliver` are all "
        '`dev_lab.dev.installdoor`, which is why this is a BINDER and a `STAYS` rather than a `SPLITS`. '
        'THE SIDE WAS MEASURED, NOT PICKED. RE-MEASURED 2026-12-05 after ai-lab joined the floating kit (D50): '
        'own=75 hits=1 -> 1.33%, up from own=69 hits=1 -> 1.45% on 2026-10-23 after group and frozen-lock adoption, down from own=75 hits=1 -> 1.33% on 2026-10-04, so it is still over '
        'the binder ceiling and under the bar, recorded in BELOW_THE_BAR.',
    ),
    'scripts/pdoc.py': Placement(
        STAYS,
        'THE DRIVER ALREADY MOVED and this file is the record of it: the pdoc invocation, the image '
        'walk and the `check=False` that made an errored build indistinguishable from a real one are '
        'now `dev_lab.dev.docsite`. What is left is DATA -- the `optimi_lab` package, the edit '
        'URL, the version footer -- plus the browser branch that stays local so this '
        "repo's own test can patch the name in this repo's own namespace. Measured 2026-09-17: "
        'RE-MEASURED 2026-10-29 (a deps-only env reads NOT_INSTALLED): own=27 project=4 -> 14.81%, up from own=23 project=4 -> 17.39% on 2026-10-24, from own=22 '
        'project=4 -> 18.18% on 2026-10-04, from own=25 project=3 -> 12.00% on 2026-09-17; densest under `scripts/`.',
    ),
    # ------------------------------------------------------------ tests/architecture/
    'tests/architecture/_placement.py': Placement(
        STAYS,
        'THIS TABLE ANSWERS FOR ITSELF, which is not decoration: a roster exempt from its own completeness '
        'check is the declaration-that-lies shape one level up. It is 23 rows of optimi-lab facts -- which '
        'registries, which retired spellings, which runtime, which rules pages -- and the noun density comes '
        'from the row KEYS and reasons, which are code here rather than prose. The measurement machinery '
        'beside them is the family shape and the module docstring says so. THE PREDICTION THIS ROW CARRIED IS '
        'WHAT HAPPENED: it said that if `dev_lab.dev` grew a `placement` module the machinery would go '
        'and the rows would stay. `famtests.placement` and `famtests.density` shipped on 2026-09-18 and the '
        'walk, the docstring blanker, the delegation reader, the `Density` class and `measure_density` are '
        'DELETED from here -- what is left of the machinery is five BINDERS supplying the arguments the kit '
        'refuses to default. The row stays STAYS rather than becoming a SPLITS because there is no longer a '
        'family half in it to split off. RE-MEASURED 2026-12-07 after the D158 walls rows, RE-MEASURED 2026-12-19 after the e3ff99b0 relock edits: own=546 hits=52 -> 9.52%, down from own=547 hits=52 -> 9.51% on 2026-12-07, up from own=538 hits=51 -> 9.48% the same day after the dev-lab 7720c7d2 relock rows, up from own=537 hits=51 -> 9.50% on 2026-12-02 after the config-key binder, up from own=535 hits=51 -> 9.53%, from the 2026-11-26 layout-binder reading of own=534 hits=51 -> 9.55%, up from own=532 hits=51 -> 9.59% after integrate/main 5fe9ab7, down from own=536 hits=49 -> 9.14% after the private-box binder and BELOW_THE_BAR rows (optimi-lab #221) once the retired month-summary row left, down from own=538 hits=48 -> 8.92% earlier that day, up from own=526 hits=45 -> 8.56% on 2026-11-13 after the temp-prefix binder row, up from own=523 hits=45 -> 8.60% on 2026-11-11 after the CI-workflow row named its workflow set, up from own=521 hits=45 -> 8.64% on 2026-11-07 after the no-CJK binder left for the always-on family test, down from own=527 hits=46 -> 8.73% the same day after the dated-anchor rows, up from own=525 hits=46 -> 8.76% on 2026-10-29 after the CI-workflow row, up from own=522 hits=46 -> 8.81% on 2026-10-27 after the A3 [tool.dev_lab] rename, down from own=524 hits=47 -> 8.97% on 2026-10-26 after the review-command binder row, up from own=523 hits=47 -> 8.99% on 2026-10-24 after the dev-lab 997e21a rows, up from '
        'own=519 hits=47 -> 9.06% after dev-lab delegation and new binders on 2026-10-23, up from '
        'own=506 hits=45 -> 8.89% after the box-marker rows, up from own=505 hits=45 -> 8.91% after the architecture-reds re-reading, down from own=557 project=48 -> 8.62% after the P9 rows on P12 the same '
        'day, up from own=553 project=48 -> 8.68% earlier the same day, up from own=548 project=44 -> 8.58% '
        'on 2026-10-17 (P8), up from own=539 project=44 -> 8.16% on 2026-10-07 after updating the two stale '
        'rows, up from own=537 project=44 -> 8.19% on 2026-10-05, up from own=535 project=44 -> 8.22% on '
        '2026-10-04, itself up from own=517 project=44 -> 8.51% after a2f50b9, itself down from own=518 '
        'project=44 -> 8.49% after 9ce57c3 the day before, up from own=505 project=44 -> 8.71% earlier that '
        'day, up from own=502 project=44 -> 8.76% on 2026-10-01, itself up from own=499 project=44 -> 8.82% '
        'earlier that day, up from own=480 project=42 -> 8.75% on 2026-09-21, up from own=477 project=42 -> '
        '8.81% at the 2026-09-19 re-take, itself up from own=402 project=30 -> 7.46% at the 2026-09-18 '
        'adoption. THIS RE-TAKE IS THE TABLE MEASURING ITSELF, which is why it is worth the sentence: the '
        'three lines are the re-measurement of `test_a_retired_spelling_stays_retired.py` one entry above, '
        'and the previous pattern held -- annotation arrives, the shortfall departs.',
    ),
    'tests/architecture/_famconfig.py': Placement(
        STAYS,
        'PURE DECLARATION, AND IT IS ENTIRELY THIS REPO. The mechanism -- base, renderer, delta, ceiling, '
        'drop-with-a-reason -- already lives once in `dev_lab.dev.famconfig`, so what is left here is the '
        'lines that are facts about optimi-lab: the `usr/local/` tree, the viztracer `result.json`, the '
        "coredumpy `dumps/`, and this tree's section deltas. There is no family half left to cut. RE-MEASURED "
        '2026-11-26 after the Makefile and rgignore bases left the family: own=30 hits=1 -> 3.33%, down from '
        'own=34 hits=1 -> 2.94% on 2026-10-18 after the pre-commit artifact left the family, down from own=69 '
        'repo=1 -> 1.45% on 2026-10-05 -- the extra hook ids and the stage-narrowing pin went with the YAML '
        '-- so it is under the binder ceiling and owes no `BELOW_THE_BAR` row.',
    ),
    'tests/architecture/test_a_bounded_wait_names_its_remedy.py': Placement(
        STAYS,
        'RE-READ 2026-09-19 AGAINST THE PUBLISHED KIT: `dev_lab.dev.famtests.boundedremedy` publishes the '
        'whole seam this row described -- the wall, the remedy per state and the three reaper arms -- and '
        'this file imports them. What is left is the LOCAL half: that the waits in THIS tree are '
        "`scripts/pdoc.py` driving a documentation build and optimi-lab's verify entry point driving ruff and "
        'pytest, plus the thread split on a real box (the worker-width helper it also read was retired '
        'upstream for the box ledger). RE-MEASURED 2026-10-18: own=24 hits=0, down from own=25 on 2026-09-19, '
        'twenty-six lines under the 50-line binder ceiling, so it is admitted by the BINDER arm alone.',
    ),
    'tests/architecture/test_a_declared_set_refuses_a_stranger.py': Placement(
        STAYS,
        'THE DOMAIN FACT IS THE SUBJECT: a library of interchangeable parts IS a set of registries -- which '
        'regressor, which sampler, which direction -- and the failure it refuses is the silent one where an '
        'unrecognized key falls back to a default and the caller gets a run it never asked for. That sentence '
        'is false of every repo that is not an optimizer. RE-MEASURED 2026-11-08: own=38 hits=4 -> 10.53% (A1: the three model sets left with the models for learn-lab), down from own=42 hits=6 -> 14.29% on 2026-11-01 (the study algorithms and steering models joined the sets), up from own=38 hits=4 on 2026-10-18 and '
        'own=36 repo=4 on 2026-09-17, and under the ceiling as well.',
    ),
    'tests/architecture/test_a_pin_is_a_named_set.py': Placement(
        STAYS,
        'PAID 2026-09-19, AND THE SIDE FLIPS BECAUSE OF WHAT IS LEFT rather than because the kit half now exists. '
        'The family half shipped as `dev_lab.dev.famtests.countpins`, carved from this very file -- the walk, the '
        'grader, the floors-first order, the unused-exemption arm and the planted control -- and this file calls '
        '`take_scan`, `assert_no_constant_is_a_count_pin` and `assert_the_grader_still_convicts`. `NAMED-SETS-NOT-COUNTS` '
        'is a family rule stated in downstream integration rules -- a count pin is blind to a '
        'swap, and invites being lowered -- and the second consumer was already making the claim without the mechanism: '
        'the sibling lab cites it at six modules that merely USE named sets and held no count-pin guard at all. '
        'WHAT REMAINS IS THE PROJECT FACT ALONE, WHICH IS WHY THIS IS NOT A STANDING SPLITS: the VOCABULARY -- eight '
        'threshold suffixes, the standalone spellings derived from them, the scanned root, an EMPTY exempt set and the '
        'two floor numbers. None of it is a library decision. `threshold_suffixes` in particular is the EXEMPTION '
        'MECHANISM, so the kit takes it with NO DEFAULT: a default suffix set would be a waiver this repo never wrote, '
        'shipped in by a package imported for something else. The temptation is measured -- driven over lab-commons own '
        'tests the same grader named 21 constants in 14 files, all genuine magnitudes spelled outside THIS vocabulary, '
        'and that repo took the walk and declined the conviction rather than author a vocabulary to fit its answer. '
        'RE-MEASURED 2026-09-19 AFTER THE ADOPTION: own=20 hits=0 -> 0.00%, down from own=68, and admitted by the '
        '50-line BINDER ceiling; its `BELOW_THE_BAR` entry went with the adoption, and the table now holds no SPLITS at '
        'all. The zero is honest rather than a misclassification, for the reason the old entry gave: what this file '
        'pins are suffix STRINGS and two integers, and property 4 reads identifiers.',
    ),
    'tests/architecture/test_a_relative_tolerance_carries_its_floor.py': Placement(
        STAYS,
        'THE SPLIT THIS ROW OWED HAPPENED ON 2026-09-18 AND THE SIDE IS CORRECTED 2026-09-19. FAMILY, PUBLISHED AND '
        'IMPORTED: walking tracked `.py` files for an `approx` call giving a RATIO with no floor under it is a pytest '
        'fact true in every repo of the family, and it is `dev_lab.dev.famtests.approxfloors` -- `take_scan`, '
        '`approx_calls`, `unfloored`, `assert_every_tolerance_states_its_floor`, `assert_the_scanner_still_convicts` '
        'and the two `BARS`. The kit reads a POSITIONAL tolerance this file never did, so the adoption was a '
        'STRICTENING rather than a move, and no call site depended on the weaker reading: both live sites are '
        '`pytest.approx(x)` with neither keyword. LOCAL: the BAR optimi-lab is judged under (`ratio`, which the kit '
        'refuses to default), the two MEASURED floors with their headrooms, and the SCOPE this file is careful to bound '
        '-- `Variable.unit` is a free-text label this package never computes with, pint is not a dependency it may '
        'take, and `UNITS-GO-THROUGH-PINT` stays declared absent rather than being answered by narrowing this scan. '
        'MEASURED 2026-09-19: own=27 hits=0, down from own=71, admitted by the 50-line binder ceiling alone. Its '
        '`BELOW_THE_BAR` entry was deleted with the adoption: the shortfall it recorded was the missing upstream half. '
        'THE RELABEL COST THIS FILE ONE WORD AND THE WORD IS THE POINT. Property 2 refuses a STAYS with no repo noun '
        'anywhere in it, and this file had none -- it said "this repo" throughout and never said WHICH. That is the '
        'evidence the label is paid for, so the pronoun is now the name; no sentence was added to make a scan fire.',
    ),
    'tests/architecture/test_a_retired_spelling_stays_retired.py': Placement(
        STAYS,
        'THE REGISTRY HAS A SUBJECT AND THE SUBJECT IS THIS PACKAGE: two breaking refactors in September 2026 '
        'deleted public `optimi_lab` names outright, with no compat shim and no deprecation alias, and '
        'recorded which ones only in their commit messages. The scan that refuses a resurrection is small; '
        'the LIST of what was retired is the file, and it means nothing anywhere else. RE-MEASURED 2026-10-23 '
        'after the development-kit migration, RE-MEASURED 2026-12-19 with the dev-lab e3ff99b0 relock: own=168 hits=32 -> 19.05%, down from own=155 hits=32 -> 20.65% on 2026-12-02 with the 3.14 lock, from the 2026-11-22 reading after 1b78ac0 (the power-law fit spelling registered as retired): own=126 hits=28 -> 22.22%, down from own=125 hits=28 -> 22.40% on 2026-11-08 after A1 (the model package retired), down from own=123 hits=36 -> 29.27%, itself up from own=111 repo=28 -> 25.23% after the '
        'P12 retirements the same day, up from own=108 repo=25 -> 23.15% after the P8 retirements on '
        '2026-10-17, up from own=83 repo=8 -> 9.64% on 2026-10-03, up from own=78 repo=8 -> 10.26% on '
        '2026-09-19, itself down from own=80 repo=8 -> 10.00% on 2026-09-17. THE FIVE LINES ARE THE '
        '`SECOND_CHECKOUTS` EXCLUSION and the paragraph giving its reason: the scan read 3926 files against a '
        'floor of 50 because `.claude/worktrees/` holds one full checkout per open lane, and a worktree is '
        'judged by the run that happens inside it.',
    ),
    'tests/architecture/test_a_stored_reading_is_derived.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.famtests.storedreadings`, LANDED 2026-09-19 THE DAY THE '
        'MODULE BECAME INSTALLABLE -- a binder cannot be committed against a body that is not on the '
        'wheel, which is why the guard post-dates the defect it answers by a day. The reader, the '
        'live-versus-historical separation, the claim grades, both assertions and the planted control '
        'are all upstream. LOCAL, AND IT IS THE HALF THE KIT REFUSES TO GUESS: which SPELLINGS this '
        'roster quotes a reading in -- and `project=` is deliberately EXCLUDED, since it is this '
        'table counting PROJECT FILES rather than anything derivable from the file a row names -- how '
        "a reading is DERIVED in this checkout, which is `measure` with optimi-lab's noun signal and "
        'delegation home and the percentage rounded exactly as the prose rounds it, and the three '
        'floors. WHAT EARNED IT, FROM THIS TREE: fourteen stale readings were re-derived by hand on '
        '2026-09-19 and three MORE went stale the same afternoon when the `countpins` adoption shrank '
        'the files three rows describe. Three in one afternoon is the argument for a guard rather '
        'than another sweep. MEASURED 2026-09-19: own=47 hits=2 -> 4.26%, which clears BOTH bars -- '
        'under the 50-line binder ceiling and over the 3.0% density bar -- so its side does not rest '
        'on the binder exemption most rows in this table lean on.',
    ),
    'tests/architecture/test_box_bodies_are_marked.py': Placement(
        STAYS,
        'ADOPTED 2026-10-19 AS A BINDER. The body is `dev_lab.dev.famtests.boxneeds` -- the NEEDS table and '
        "`assert_box_bodies_are_marked` -- and the need of each body is the kit's fact, declared there once. "
        "LOCAL: that optimi-lab's test tree is the one scanned, its `pyproject.toml` the resource vocabulary, "
        'and the floor of box-body calls its scan must see. MEASURED 2026-10-19: own=7 hits=0, forty-three lines '
        'under the 50-line binder ceiling, so it is admitted by the BINDER arm alone.',
    ),
    'tests/architecture/test_cited_tests_resolve.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.famtests.citedtests`: the walk, the prose reader, the two '
        'citation patterns, the resolution rule, the three arms, the exemption arm and the planted '
        'control are all upstream, and this file supplies only the eight answers the kit refuses to '
        'guess -- the pointer trees, the root configs, the waiver header and its trees, the test '
        'directory, the history keepers and markers, the vocabulary set, and three floors over '
        'three different populations. MEASURED 2026-09-18: own=35 repo=0 -> 0.00%, fifteen lines '
        'under the 50-line binder ceiling, so it is admitted by the BINDER arm alone and owes no '
        '`BELOW_THE_BAR` row. THE ZERO IS HONEST RATHER THAN A MISCLASSIFICATION: every repo fact '
        'here is a PATH STRING or a NUMBER, and an identifier scan can see neither. MOVES was '
        'refused by the eight answers themselves -- the sibling lab walks a fourth pointer tree, '
        'has four root configs to this one three, and its three floors are an order of magnitude '
        'larger.',
    ),
    'tests/architecture/test_every_blocking_wait_declares_a_ceiling.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.famtests.untimedwaits`: the walk, the AST reader, the two '
        'named call sets, the arm and the planted control are all upstream, and this file supplies '
        'only the three answers the kit refuses to guess -- which trees are walked, what a file in '
        'each is called, and the two numbers that bound the population. RE-MEASURED 2026-09-21: own=11 '
        'repo=0 -> 0.00%, down from own=16, thirty-nine lines under the 50-line binder ceiling, so it is '
        'admitted by the BINDER arm alone and owes no `BELOW_THE_BAR` row. THE FIVE LINES LEFT WITH THE '
        'HAND-WRITTEN RATCHET: the exemption arm is now one call to the kit, so what the density scan '
        'used to read as this repo naming its own waiver is the kit naming it. THE ZERO IS HONEST RATHER THAN A '
        'MISCLASSIFICATION: every repo fact in the file is a PATH STRING in `ROOTS` or a NUMBER in '
        'the two floors, and an identifier scan can see neither. MOVES was refused by the roots -- '
        'moving them would put one checkout tree layout into a package three repos share, and a '
        'guessed pair does not raise, it walks a tree that is not there and reports CLEAN.',
    ),
    'tests/architecture/test_injected_doc_width_ceiling.py': Placement(
        STAYS,
        'RE-READ 2026-09-19 AGAINST THE PUBLISHED KIT, which is the reading no bar in this table takes: the density bar '
        'asks whether a file is mostly generic and never asks whether the family half it was waiting for has ALREADY '
        'SHIPPED. IT HAD, ON 2026-09-18. `dev_lab.dev.famtests.injectedwidth` publishes `take_scan`, '
        '`assert_widths_are_the_named_set`, `assert_the_declaration_is_the_shape_the_ratchet_keys_on` and '
        "`assert_the_scanner_still_convicts` over `dev_lab.dev.docwidth`'s 120-column ceiling, corpus and two-sided "
        'ratchet; this file imports both and holds no arm of its own. THE ADOPTION IS RECORDED UPSTREAM AS A REFUSED '
        'MERGE, which is why it is a neighbor of the CJK guard and not the same body: their surfaces share no name, '
        'this one keys its declaration by `path:line` where the other keys by FILE, and only this one has a ceiling on '
        "its hatch. LOCAL: this tree's corpus, its DECLARED set of over-width `path:line` sites (EMPTY -- no injected "
        "document has a line past the ceiling), that set's ceiling, and the "
        'floor with its headroom. RE-MEASURED 2026-11-26: own=28 hits=0 once the rules prefix left with the rules pages, down from own=31 hits=0 on 2026-11-01 with AGENTS.md and CLAUDE.md named in its corpus, up from own=29 on 2026-10-29 (the principles page) and own=25 on 2026-09-21, the scan-and-compare pair '
        'now one call to `assert_every_document_handed_in_was_read`, admitted by the 50-line binder '
        'ceiling. THE RELABEL COST THIS FILE ONE WORD AND THE WORD IS THE POINT. Property 2 refuses a STAYS with no '
        'repo noun anywhere in it, and this file had none -- it said "this repo" throughout and never said WHICH. That '
        'is the evidence the label is paid for, so the pronoun is now the name; no sentence was added to make a scan '
        'fire.',
    ),
    'tests/architecture/test_every_temp_entry_carries_the_family_prefix.py': Placement(
        STAYS,
        'ADOPTED 2026-11-11 and a binder from its first line: `dev_lab.dev.famtests.tempprefix` owns the '
        'walk, the verdict and the planted control; what is local is the two roots this repo walks (`src`, '
        '`scripts`) and the measured file floor its walk must reach.',
    ),
    'tests/architecture/test_memory_lives_under_a_date.py': Placement(
        STAYS,
        'RE-READ 2026-09-19 AGAINST THE PUBLISHED KIT, which is the reading no bar in this table takes: the '
        'density bar asks whether a file is mostly generic and never asks whether the family half it was '
        'waiting for has ALREADY SHIPPED. IT HAD. `dev_lab.dev.famtests.datedmemory` publishes the walk, '
        'the four readings (`entries`, `undated`, `silent`, `date_disagreements`), the four assertions and '
        'the planted control, and `dev_lab.dev.floors` publishes both sides of the entry floor; this file '
        'imports them. What is left is the LOCAL half: the ONE memory tree optimi-lab declares and its '
        'floors. THE CORRECTION THIS ROW RECORDED IN 2026-09-17 STANDS AND IS WHY THE ADOPTION IS NOT A MOVE '
        '-- the two copies were 33.2% identical, the LOWEST pair in the census, because the tree set is '
        'structural and differs per repo; the kit answered that by making the tree set a keyword with no '
        'default. RE-MEASURED 2026-12-02: own=27 hits=0, up from the 2026-11-26 reading of own=23 hits=0, up from own=21 hits=0 on 2026-09-19, down from own=87, admitted by the binder ceiling. Its '
        '`BELOW_THE_BAR` entry was deleted on 2026-09-18 when its shortfall went away.',
    ),
    'tests/architecture/test_no_allow_entry_names_a_denied_shape.py': Placement(
        STAYS,
        'EXECUTED 2026-09-17 AND THE SIDE CORRECTED 2026-09-19. The body is `dev_lab.dev.famtests.allowguard` -- '
        '`allow_entries`, `contradictions`, `probe_command`, `GLOB_CASES`, `assert_no_allow_contradicts` and '
        '`assert_the_scan_can_still_see` -- and the local copy was deleted with the adoption; the census that decided '
        "it measured this file and the sibling lab's twin 88.9% identical over 324 lines with ZERO repo nouns in code. FAMILY: "
        'the glob instantiation and its cases (the `Bash(...)` spelling belongs to the agent client, not to any repo), '
        'the engine driving, and the `probed` floor that refuses a scan of zero rows. LOCAL: the sanctioned exit a red '
        "is redirected to and the two planted rows, which are optimi-lab's because `deny_rules.py` DROPS a rule whose "
        'remedy a repo lacks -- a row denied here is permitted elsewhere. THE FIRST HONEST RUN REDDED AND STILL DOES: '
        '`.claude/settings.json` declares no `permissions` block at all, so this guard has been green over ZERO probed '
        'rows for its whole life, and the property arm is a strict xfail carrying that measurement until a human adds '
        "the first allow row. THAT XFAIL IS NOT THIS ROW'S TO CLOSE: an agent edit adding the block was refused as "
        "Self-Modification, so the remedy is a human's. RE-MEASURED 2026-12-27 after the settings file kept one renderer and its local floor went: own=13 hits=0, down from own=33 on 2026-10-29 after the guard ran on the locked Node and both box markers left, down from own=35 on 2026-10-19 after the two `node` box markers, up from own=33 on 2026-10-05 after AUTO-MODE-RUNS-THE-DOORS, up from own=12 on 2026-09-19, down from own=77, admitted "
        'by the 50-line binder ceiling. THE RELABEL COST THIS FILE ONE WORD AND THE WORD IS THE POINT. Property 2 '
        'refuses a STAYS with no repo noun anywhere in it, and this file had none -- it said "this repo" throughout and '
        'never said WHICH. That is the evidence the label is paid for, so the pronoun is now the name; no sentence was '
        'added to make a scan fire.',
    ),
    'tests/architecture/test_code_lives_only_where_code_belongs.py': Placement(
        STAYS,
        'BORN ADOPTED 2026-10-01. `dev_lab.dev.codeplace` publishes the filesystem walk and the scratch '
        "lifecycle; what is left here is optimi_lab's ANSWER, which the kit deliberately has no default for: "
        'its code roots, the two generated trees it prunes and the age bound on `scratch/`. MEASURED '
        '2026-10-01 with `_placement.measure`: a binder well under the 50-line ceiling.',
    ),
    'tests/architecture/test_no_tracked_file_carries_private_markers.py': Placement(
        STAYS,
        "ARRIVED 2026-10-04 with lab-commons ec5e8c5's `privatemarkers`: the scan is the family's; this "
        'binder holds the names this public repo publishes on purpose and the file floor. RE-MEASURED '
        '2026-10-29 after the public-tip cleanup dropped its private-name rows: own=17 hits=1, down from '
        'own=20 hits=1 on 2026-10-18.',
    ),
    'tests/architecture/test_push_admission_is_delegated.py': Placement(
        STAYS,
        "ARRIVED 2026-10-04 with lab-commons ec5e8c5's `famtests.localadmission`: the AST scan and its planted control are the family's; this binder holds the trees walked and the read floor. MEASURED 2026-10-04: own=8 hits=0.",
    ),
    'tests/architecture/test_the_pyproject_sections_are_owned.py': Placement(
        STAYS,
        "ARRIVED 2026-10-04 with the consumer-facts merge: `famconfig.inspect_section` over this repo's [project] and pytest deltas, which live in `_famconfig.py`. RE-MEASURED 2026-11-26: own=16 hits=0 with the pending sections read, up from own=13 hits=0 on 2026-10-04.",
    ),
    'tests/architecture/test_the_ruff_waivers_wider_than_an_ignore_are_declared.py': Placement(
        STAYS,
        "ARRIVED 2026-10-04 with the consumer-facts merge: the family's `ruffwaivers` scan over this repo's lint config. MEASURED 2026-10-04: own=9 hits=0.",
    ),
    'tests/architecture/test_the_test_tree_collects_after_a_sync.py': Placement(
        STAYS,
        "ARRIVED 2026-10-04 with the consumer-facts merge: the family's `collectcensus` row for this repo's "
        'test tree. RE-MEASURED 2026-11-18 after the D42 adoption (unresolved pytest recorded): own=23 hits=2, up from own=20 hits=2 on 2026-11-08 after A1 (scikit-learn left the dev group), down from own=21 hits=1 on 2026-10-23 after dependency-group adoption, itself up from own=20 hits=1 on 2026-10-04.',
    ),
    'tests/architecture/test_the_library_keeps_its_walls.py': Placement(
        STAYS,
        "ARRIVED 2026-12-07 with D158: three guards stated in this library's terms -- refuse() not raw "
        'ValueError/TypeError/assert under src, no file I/O in metric/ or core/, no seed/rng defaulting to None. '
        'Each scans `src/optimi_lab` with its own planted control; nothing here is a twin of a family scanner.',
    ),
    'tests/architecture/test_no_reflection.py': Placement(
        STAYS,
        'ARRIVED 2026-09-26 with the family-wide reflection ban. Since lab-commons a2f50b9 the AST walk is the '
        "family's (`famtests.noreflection`); this binder holds only optimi-lab's empty allow-set and its "
        'files-read floor. MEASURED 2026-10-04: own=9 hits=0, down from own=27 hits=0 on 2026-10-01.',
    ),
    'tests/architecture/test_no_clause_checks_its_own_echo.py': Placement(
        STAYS,
        'BORN ADOPTED 2026-09-19, AND IT CLOSES THE OTHER SIDE OF THE RATCHET. `dev_lab.dev.famtests.echoedtoken` '
        'was published with `take_scan`, `echoed_tokens`, `assert_no_clause_checks_its_own_echo` and '
        '`assert_the_scanner_still_convicts`, and measured that day optimi-lab imported it NOWHERE and carried no '
        'row for it -- an unclaimed published capability, which is the stale-roster defect pointing the other way. '
        'FAMILY: the whole AST reading of an intraprocedural echo, its data-flow rule and its planted control. '
        "LOCAL, and every one of these the kit refuses to default: optimi-lab's two assertion-body trees with what "
        'a file in each is called, its EMPTY exemption set (the kit plants its control into `tmp_path`, so this '
        'tree keeps no offender fixture), and the MEASURED function floor with its headroom. MEASURED 2026-09-19: '
        'own=13 hits=0, admitted by the 50-line binder ceiling; the scan reads 243 function bodies and names zero '
        'offenders, which is a floor-backed clean rather than an empty one.',
    ),
    'tests/architecture/test_optimi_lab_adopts_the_shared_registry.py': Placement(
        STAYS,
        "IT IS THIS REPO'S HALF OF THE SHARED REGISTRY BY CONSTRUCTION: `dev_lab.dev.rules` authors each "
        "rule's universal statement and `assert_adopted` demands that the adopting tree name the MECHANISM in "
        'its own files. 51 of 58 enforced with the other 7 named as gaps is a statement about optimi-lab and '
        'is false of every other checkout. RE-MEASURED 2026-10-01 after VERDICT-AS-STATUS and '
        'ISSUE-IS-INTENT, and again 2026-10-03 after WORKTREES-STAY-INSIDE and PROJECT-FILES-HAVE-ONE-SOURCE, '
        '2026-10-04 after NO-REFLECTION, and again that day after ONE-BRANCH-PER-SESSION, 2026-10-05 after '
        'AUTO-MODE-RUNS-THE-DOORS, 2026-10-07 after MERGE-DEVIATIONS-NAMED was admitted as a gap, 2026-10-09 '
        'after lab-commons 2cca293. Re-measured 2026-12-07 after the dev-lab 7720c7d2 relock`s nine rules were adopted or '
        'admitted: own=220 hits=3 -> 1.36% on 2026-12-22 with two retired rules out (4a107b88 relock), down from own=222 hits=3 -> 1.35% on 2026-12-19 after the e3ff99b0 relock`s four admissions, up from own=218 hits=3 -> 1.38%, up from own=209 hits=3 -> 1.44% on 2026-12-02 after mapping the Python 3.14 '
        'lock rules, up from '
        'own=186 hits=3 -> 1.61% on 2026-11-26 after the relock`s fifteen rules were adopted or admitted, up from own=168 hits=3 -> 1.79% earlier that day (ONLY-VERSION-TAGS and DECLARED-LAYOUT adopted with the layout allow-list), up from own=166 hits=3 -> 1.81% the same day (MONTHLY-PLANS-CARRIED retired by the kit), down from own=168 hits=3 -> 1.79% on 2026-11-22 (the dev-lab 6f785fe7 relock: WORKTREE-NAMES-ITS-TASK and IMAGES-BY-ABSOLUTE-PATH adopted, SCHEDULER-ONLY-FOR-SERVING and SSH-HOST-KEY-DECLARED admitted absent on the user ruling of that day), up from own=164 hits=3 -> 1.83% on 2026-11-22 (the dev-lab e8646709 relock: TASK-HEARS-ITS-FORGE-EVENTS renamed, OUTPUT-HOLDS-NO-CODE and ALL-EXTRAS-REFUSED adopted), up from own=157 hits=3 -> 1.91% on 2026-11-18 (HEAVY-IS-THE-MAIN-SESSIONS and HOOK-UNDER-FIVE-SECONDS adopted), up from own=155 hits=3 -> 1.94% on 2026-11-13 (the dev-lab 6cc2d023 relock: WALLS-ARE-RECORDED, BASE-HOLDS-THE-MILESTONE and VERSION-TAG-NEEDS-APPROVAL mapped), up from own=152 hits=3 -> 1.97% on 2026-11-11 (the dev-lab #443 relock), up from own=151 hits=3 -> 1.99% on 2026-11-10 (LANDED-BRANCH-CONTINUES and NO-PUSH-ONTO-A-CLOSED-PR replaced the retired NO-PUSH-ONTO-A-LANDED-PR), up from own=150 hits=3 -> 2.00% on 2026-11-07 (NO-CJK-IN-TRACKED-SOURCE left for the always-on family test, PR-HEAD-IS-CURRENT joined), down from own=152 hits=3 -> 1.97% the same day (the PR-REVIEW rename and the WRITES-STAY-IN-THE-TREE row), up from own=149 hits=3 -> 2.01% on 2026-11-05 (the DRAFT-UNTIL-READY, FORGE-DOORS-ARE-CONSENT and NO-PUSH-ONTO-A-LANDED-PR rows), up from own=146 hits=3 -> 2.05% on 2026-10-29 (RECURSIVE-DELETE and PUSHED-HEAD-IS-WATCHED mapped to mechanisms), up from own=144 hits=3 -> 2.08% on 2026-10-26 (the ORIGIN-HOLDS-ONLY-DECLARED-BRANCHES row), up from own=143 hits=3 -> 2.10% on 2026-10-25 (the MERGE-RESOLUTION-DECLARED row), up from own=142 hits=3 -> 2.11% on 2026-10-24 (the MONTHLY-PLANS-CARRIED row), up from own=140 hits=3 -> 2.14% on 2026-10-23, up from own=116 repo=3 -> 2.59% on 2026-10-09, down from own=114 repo=3 -> '
        '2.63%, down from own=113 repo=3 -> 2.65%, down from own=111 repo=3 -> 2.70%, down from own=110 '
        'repo=3 -> 2.73%, down from own=108 repo=3 -> 2.78%, down from own=105 repo=3 -> 2.86%, up from '
        'own=102 repo=3 -> 2.94% earlier that day, up from own=100 repo=3 -> 3.00% on 2026-09-19, itself up '
        'from own=98 repo=3 -> 3.06% on 2026-09-17: three rules arrived and the row fell UNDER the 3.0% bar, '
        'recorded in `BELOW_THE_BAR` -- because the file is a table of rule IDs and mechanism paths, and '
        'neither spelling is a noun this scan can see.',
    ),
    'tests/architecture/test_per_machine_config_is_not_in_the_checkout.py': Placement(
        STAYS,
        'A FACT ABOUT THIS CHECKOUT: per-machine preferences live in the lab-commons machine file '
        '(user ruling 2026-10-09) and optimi-lab reads none, so the retired `usr/` config files are '
        'refused by name with the remedy. The scan is three lines over two paths; the planted control '
        'is the rest.',
    ),
    'tests/architecture/test_the_agent_guard_is_live.py': Placement(
        STAYS,
        'EXECUTED 2026-09-17 AND THE SIDE CORRECTED 2026-09-19. The seven arms are '
        '`dev_lab.dev.famtests.agentguard` -- `assert_the_guard_is_live`, '
        '`assert_the_shipped_set_is_pinned`, `assert_committed_rules_are_rendered`, '
        '`assert_every_rule_is_accounted_for`, `assert_refused_by`, `assert_sanctioned` and '
        "`assert_node_is_available` -- and the local copy was deleted. THE FAMILY BODY TOOK THE SIBLING LAB'S "
        'STRUCTURE, which is the integration rule applied to assertions: the deny arm NAMES the rule it '
        'expects, where this file asked only whether SOMETHING refused -- a question upstream measured being '
        'fooled by registry order on two real rules that both match `git push --force`. THAT IS A STRICTENING '
        'AND NO CALLER DEPENDED ON THE WEAKER READING: the six command-plus-rule rows were re-read against '
        "the real registry when the arm landed. LOCAL: optimi-lab's nine-name shipped set, the nine "
        'command-plus-rule rows and the six sanctioned exits. RE-MEASURED 2026-10-23 after adopting the two '
        'new reset/stage guards and their controls: own=95 hits=1 on 2026-12-22 with HARNESS-OUTPUT-IS-NO-RECORD and PYTHON-STDIN pinned, down from own=93 hits=1 on 2026-12-19 with MAIN-CHECKOUT-STAYS-ON-INTEGRATION and SESSION-WORKTREE-CAP and the upstream refusal-budget xfail dropped, down from own=98 hits=1 on 2026-12-07 with BOXED-CARGO, RECORDS-NEVER-LAND-IN-SCRATCH and TASK-AUTHORITY-FROM-THE-HARNESS pinned and the upstream budget xfail, up from own=88 hits=1 on 2026-12-02 after the new probes, up from own=86 hits=1 on 2026-11-26 with ENVIRONMENT-THROUGH-DEP pinned, up from own=85 hits=1 earlier that day (the relock to current heads), up from own=81 hits=1 on 2026-11-22 (the dev-lab 6f785fe7 relock: MAIN-ONLY-DOOR and WORKTREE-NAMES-ITS-TASK pinned), up from own=79 hits=1 on 2026-11-22 (FAMILY-REPO-IS-CHECKED-OUT, MACHINE-FILE-IS-RENDERED and OUTPUT-HOLDS-NO-CODE pinned), up from own=76 hits=1 on 2026-11-18 (CI-CRON-NEEDS-CONSENT, HEAVY-IS-THE-MAIN-SESSIONS and TRACKED-CITES-NO-EPHEMERAL pinned), up from own=73 hits=1 on 2026-11-16 (BACKGROUND-SHELL-IS-BOUNDED pinned), up from own=72 hits=1 on 2026-11-13 (COMMIT-HOOKS-RUN pinned), up from own=71 hits=1 on 2026-11-10 (CONSENT-CODE-FROM-THE-USER and REMOTE-WRITE-THROUGH-A-DOOR pinned), up from own=69 hits=1 on 2026-11-07 (HPC-THROUGH-THE-DOOR and WRITES-STAY-IN-THE-TREE pinned), up from own=67 hits=1 on 2026-10-30 (the guard-is-live `workstation` marker dropped, user ruling 10-30), down from own=68 hits=1 on 2026-10-29 (two engine-only `workstation` markers dropped), down from own=69 hits=1 on 2026-10-26 (REVIEW-STATUS-VIA-DOORS pinned), up from own=68 hits=1 on 2026-10-25 (WORKTREE-BASE-IS-EXPLICIT is a hint now, its deny probe row gone), down from own=69 hits=1 on 2026-10-25 (BARE-PYTHON pinned), up from own=68 hits=1 on 2026-10-24 (TREE-HAS-A-LIVE-RUN pinned), up from own=67 hits=1 on 2026-10-23, up from own=61 hits=0 on 2026-10-19, '
        'up from own=58 on 2026-10-18 after SUBAGENT-NO-PUSH and REPORTS-LIVE-IN-MEMORY, up from own=57 on 2026-10-09, up from own=55 on '
        '2026-10-05, up from own=52 on 2026-10-03 after the progressive injected-text control was adopted, '
        'itself up from own=50 on 2026-10-01 by the two names lab-commons 9ce57c3 shipped (BARE-INTERPRETER, '
        'WORKTREES-STAY-INSIDE) and recorded in `BELOW_THE_BAR`; own=50 was itself up from own=43 on '
        '2026-09-19 (itself down from own=79) by the three FORGE-WRITE-* names, their three refusals and two '
        'exits; the 43 stays the calibration point the binder ceiling was derived from. THE RELABEL COST THIS '
        'FILE ONE WORD AND THE WORD IS THE POINT. Property 2 refuses a STAYS with no repo noun anywhere in '
        'it, and this file had none -- it said "this repo" throughout and never said WHICH. That is the '
        'evidence the label is paid for, so the pronoun is now the name; no sentence was added to make a scan '
        'fire.',
    ),
    'tests/architecture/test_every_project_file_has_one_source.py': Placement(
        STAYS,
        'THE CONSUMER CALL SITE of five `dev_lab.dev.famtests` bodies (WORKTREES-STAY-INSIDE and '
        'PROJECT-FILES-HAVE-ONE-SOURCE, adopted 2026-10-03 with lab-commons 9ce57c3). The mechanism is the '
        "family's; what is local is this repo's section deltas, its empty `OWNED_HERE`, its re-render "
        'command and where the shared dev pages sit relative to its index. A binder by construction.',
    ),
    'tests/architecture/test_the_family_config_is_rendered.py': Placement(
        STAYS,
        'EXECUTED 2026-09-17, RE-READ 2026-09-19 AND 2026-10-18. The verdict half is '
        '`dev_lab.dev.famtests.configrender` and this file drives its arms over every declared artifact. '
        'LOCAL: the directory floor, the re-render remedy, the planted edit and the agreed modes. RE-MEASURED '
        '2026-10-18: own=30 hits=0 -> 0.00%, down from own=67 on 2026-09-19 -- the pre-commit engine arms '
        'left with the retired YAML artifact -- so it is twenty lines under the binder ceiling and its '
        '`BELOW_THE_BAR` entry is deleted with the shortfall.',
    ),
    'tests/architecture/test_the_ci_workflow_is_rendered.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.ciworkflows`, adopted 2026-10-29 with the GitHub Actions PR lifecycle: '
        'the renderer, the family workflow template and the drift reader are upstream. LOCAL: that this '
        'checkout runs the named set of family PR-lifecycle workflows (review-prepare.yml left it on 2026-11-21, retired by D77), and '
        'that each committed file is its rendering. RE-MEASURED 2026-12-19: own=9 hits=0 with relock.yml retired (one relock producer), down from own=10 hits=0 on 2026-12-07 with relock.yml joining the set, up from own=9 on 2026-11-22, down from own=10 on 2026-11-12, down from own=11 on 2026-11-11, up from own=5 on '
        '2026-10-29 by the named workflow set, far under the 50-line binder ceiling.',
    ),
    'tests/architecture/test_the_declared_hooks_are_installed.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.hook_install` (the MEASUREMENT) and '
        '`dev_lab.dev.famtests.hookinstall` (the TEST); this file holds no arm of its own. LOCAL: the '
        'optimi-lab tree under test and the named set of stages `[tool.dev_lab.hooks]` declares, and '
        'nothing else -- the definition of a binder. RE-MEASURED 2026-11-05: own=20 hits=0 (stages one per line), up from own=13 on 2026-10-19, '
        'up from own=10 on 2026-10-18, down from own=11 on 2026-09-19 when the declaration was a YAML file and the remedy arm '
        'still took its name; thirty lines under the binder ceiling.',
    ),
    'tests/architecture/test_the_dependency_door_is_wired.py': Placement(
        STAYS,
        'A BINDER over `dev_lab.dev.famtests.depdoor`, whose arms drive the real `dev_lab.dev.dep` '
        "door; the shape is the sibling lab's twin, measured 91.5% identical on 2026-09-17 before the arms moved "
        "upstream. LOCAL: the repo name the report prints, `scripts/dep.py`'s anchor adapter and port, the "
        "dated `verify/verify-*.log` shape, the box-ledger isolation for the arms' own seats, and the one JOIN the "
        'kit cannot ask -- that the anchors are read from the directory the verdict entry point writes. '
        'RE-MEASURED 2026-11-26: own=54 hits=1 -> 1.85% with the private box machine file (optimi-lab #221), '
        'up from own=50 hits=1 on 2026-11-07 after the anchors moved to the output tree, up from own=49 on '
        '2026-10-07; four lines over the binder ceiling, recorded in BELOW_THE_BAR.',
    ),
    'tests/architecture/test_the_private_box_keeps_its_own_floor.py': Placement(
        STAYS,
        'A BINDER over `lab_commons.box.disk.verdict` and `lab_commons.storage.free_floor`: it proves the '
        'dependency-door module machine file, not the host free disk, decides whether its private box is '
        'refused (optimi-lab #221), with the 50 GiB default as the planted control. LOCAL: that module machine file '
        'and the hosted runner free disk. MEASURED 2026-11-26: own=19 hits=0, far '
        'under the binder ceiling.',
    ),
    'tests/architecture/test_the_migration_boundary_is_declared.py': Placement(
        STAYS,
        'THE FAMILY HALF IS PAID AND RE-CONFIRMED 2026-09-19. All five sections now run on '
        '`dev_lab.dev.famtests.placement` and `.density`: the completeness arm with both sides of the '
        'floor, `assert_no_stale_debt`, `assert_ceiling_is_bounded`, `assert_minimum_is_bounded` and '
        '`assert_the_meter_still_convicts`, with four hand-written density controls collapsed into one kit '
        'call. Nothing in the kit is left unadopted here, which is why the row is no longer a SPLITS. LOCAL: '
        'the shell-row ceiling with its planted control, the prose-versus-code asymmetry pinned on two live '
        "rows, and the two planted shapes that use this repo's nouns. RE-MEASURED 2026-09-19: own=160 hits=5 "
        '-> 3.12%, which clears the bar -- AND ALL FIVE HITS ARE PLANTED CONTROL FIXTURES, the strings a '
        'control writes into a temporary tree to prove the noun scan can still fire, not facts this file '
        'asserts about optimi-lab. The number is TRUE and the reading behind it is weak, which is stated here '
        'rather than left for the density to imply. THE FIRST DRAFT OF THIS ROW PREDICTED 0.00% AND WAS '
        'WRONG, and the strict xfail it was given XPASSED -- which is the ratchet working in the direction '
        'nobody plans for.',
    ),
    'tests/architecture/test_the_public_surface_is_declared.py': Placement(
        STAYS,
        'IT SCANS `src/optimi_lab` AND NOTHING ELSE, and the twin comparison refutes a move rather '
        "than supporting one: MEASURED 2026-09-17, this file and the sibling lab's same-named module are 462 "
        'lines together with 410 differing -- 89% DIFFERENT, so the shared name is not shared code. '
        "Its three properties are stated in this package's terms and its size band is this "
        "package's datum (320, measured against a largest module of 261). RE-MEASURED 2026-12-07: "
        'own=173 hits=9 -> 5.2% after the pareto_bo pin left (D158), down from own=174 hits=10 -> 5.75% on 2026-11-26, over the bar since its LAZY_IMPORT_PINS name the optimi_lab solver modules, '
        'up from own=162 repo=1 -> 0.62% on 2026-10-17 and own=153 repo=1 -> 0.65% on 2026-09-17, when it was '
        'a `BELOW_THE_BAR` row.',
    ),
    'tests/architecture/test_the_rules_pages_are_a_ratchet.py': Placement(
        STAYS,
        'EXECUTED 2026-09-18 on kit `0.2.2.dev74+ga177ba62f`, AND THE SIDE CORRECTED 2026-09-19: the row has '
        'read SPLITS since the day its whole local mechanism was deleted, which is one day longer than the '
        'label was true. `dev_lab.dev.famtests.rulespages` drives the verdict -- the reading, the '
        'four-movement comparison, the vacuity floor and the TOTAL CEILING, the one arm this copy never had '
        'and the reason the swap is not a wash: every per-page pin is a LOCAL decision, so nothing capped '
        'their sum and a third and fourth page would have been two defensible pins and one document nobody '
        'sized. LOCAL: the corpus definition (optimi-lab WALKS `.claude/rules/`, lab-commons takes its own '
        'from git, and the kit ships no default because neither is right for the other), the two pins, the '
        'ceiling and the floor. BOTH CONTROLS WENT UPSTREAM to `tests/test_famtests_rulespages.py` rather '
        'than being copied: a duplicate control that cannot diverge from its original is maintenance cost '
        'with no evidence value. THE SWAP WAS NOT A RENAME: exactly ONE of the six public names survived the '
        'move (`ratchet_breaks`; `rule_pages` became `page_lines`, and every repo fact became a keyword with '
        'no default), so every call site was re-read against the new signatures rather than mapped. '
        'RE-MEASURED 2026-11-26: own=23 hits=0 once the corpus became AGENTS.md alone, down from own=26 hits=0 on 2026-10-29 with the principles pin, up from own=25 on 2026-09-19, well under the 50-line binder ceiling and justified as a '
        'binder rather than by density; what is left is four numbers and two paths, the shape the noun scan '
        'cannot see. THE CENSUS MISS THIS ROW RECORDED IS CLOSED, AND THE RECORD IS KEPT BECAUSE THE MISS WAS '
        'WORTH MORE THAN THE ROW. On kit `0.2.2.dev71+gf6c46bb90` `supersede.take_census` graded this pair '
        'UNTOUCHED while it was already upstream, because BOTH detectors were blind at once -- `rulespages` '
        'named no consumer path, so PROVENANCE could not fire, and this file imported nothing from the kit, '
        'so IMPORT could not either. That is the live-fork-that-imports-nothing shape the instrument names as '
        'the worst case it was built for, invisible whenever provenance is ALSO absent. BOTH HALVES ARE NOW '
        'FIXED AND BY DIFFERENT ROUTES: upstream turned provenance into DATA (`_provenance_rows.py`, audited '
        'by `undeclared_modules`, so a published module naming nobody REDS -- forgetting is the failure '
        'rather than the absence of one) and declares this pair `supersedes` with this exact path; and this '
        "file now imports the kit, so IMPORT fires too. The registry's three kinds are why that declaration "
        'is readable at all: `supersedes` (the consumer file was replaced -- the only kind that opens a '
        'case), `adopted_by` (the consumer delegates and STAYS) and `original` (no consumer fork). Prose '
        'could not tell the first two apart, which is how a mention of `scripts/gate/runner.py` became a '
        'false positive. ONE UPSTREAM EXPECTATION IS NOW HISTORICAL AND IS REPORTED RATHER THAN EDITED: '
        "lab-commons's `tests/_supersede_rows.py` pins this file as a fixture case, hand-read "
        '`already_in_the_kit` and expected PARTIAL on the strength of its three `test_*` functions plus '
        '`PAGE_FLOOR` and `rule_pages` being remainder. Those are exactly what the 2026-09-18 commit deleted, '
        "so the fixture now describes a file that no longer has that remainder. That is lab-commons's row to "
        "re-take, not this roster's to edit.",
    ),
    'tests/architecture/test_the_roster_is_re_read_against_the_kit.py': Placement(
        STAYS,
        'THE SPLIT THIS ROW OWED WAS PAID BEFORE THE ROW WAS RE-READ, WHICH IS THE VERY DEFECT THIS FILE '
        'EXISTS TO CATCH, FOUND IN ITS OWN ROSTER ENTRY. The row said the assertion body -- census floors, '
        'the stale-MOVES arm, the named waiver and the planted control -- "belongs beside `supersede` in '
        '`dev_lab.dev.famtests` as a body a repo parametrizes". It is there: '
        '`dev_lab.dev.famtests.rostercensus` publishes `assert_reach`, `assert_no_stale_moves`, '
        '`assert_every_waived_row_adopted`, `assert_waiver_is_the_named_set`, '
        '`assert_the_grader_still_convicts`, `named_only_paths` and `kit_directory`, and this file calls five '
        'of them. LOCAL: the answers `supersede` refuses to guess -- the optimi-lab roster source, this '
        'checkout as the root, `dev_lab.dev` spelled at full depth, the two floors, and (from '
        '2026-09-19) the one-member `NAMED_BY_AN_EXAMPLE` waiver. RE-MEASURED '
        '2026-09-19: own=23 hits=0, down from own=88, admitted by the 50-line binder ceiling; its '
        '`BELOW_THE_BAR` entry went with the adoption. THE READING TO KEEP: this file detects a KIT module '
        'nobody imports, and an unimported kit module is not the only stale shape -- a ROSTER ROW nobody '
        're-reads is the other, and no mechanism here catches it. That gap is named in the row for '
        '`test_a_pin_is_a_named_set.py`, not closed by this one.',
    ),
    'tests/architecture/test_importing_optimi_lab_stays_light.py': Placement(
        STAYS,
        "THE IMPORT BUDGET IS THIS PACKAGE'S OWN: which modules `import optimi_lab` may load, and how many. "
        'It names optimi_lab and the optimi_lab solvers whose surrogate imports are deferred.',
    ),
    'tests/architecture/test_equation_solving_is_numerics_labs.py': Placement(
        STAYS,
        "THE BOUNDARY IT CHECKS IS THIS PACKAGE'S OWN (plan R4, P9): which numeric kernels optimi_lab "
        'may not define because numerics-lab owns them, and that the gradient methods import it. No other '
        'repo has that boundary. (Its R1 scipy half went to `test_the_runtime_stays_pure.py`, the one R1 guard.)',
    ),
    'tests/architecture/test_the_layers_point_one_way.py': Placement(
        STAYS,
        "THE LAYER TABLE IS THIS PACKAGE'S ARCHITECTURE (plan II.7, D28): which of `optimi_lab`'s own "
        'subpackages -- problem, oracle, archive, metric, operator, model, solver, policy, run -- may '
        'import which. No other repo has these layers, so the table and the walk over `optimi_lab` '
        'stay here; the floor helpers it calls are already the kit.',
    ),
    'tests/architecture/test_the_runtime_stays_pure.py': Placement(
        STAYS,
        "THE CLAIM IT CHECKS IS THIS PACKAGE'S OWN SENTENCE: `src/optimi_lab/__init__.py` states the runtime "
        'is numpy, scipy, numerics-lab and lab_commons.outcomes -- "no plotting, no logging framework, no '
        'path resolution, no configuration file" -- and `pyproject.toml` repeats it in a comment. Until this '
        'file both were PROSE, and a `structlog` import added to one function would have left every word of '
        "the claim reading exactly as it does now. Which three distributions are permitted is this library's "
        "decision and nobody else's. RE-MEASURED 2026-12-19 after ai-lab joined the runtime (D50) beside the D158 surfaces: own=192 hits=2 -> 1.04%, up from own=191 hits=2 -> 1.05% on 2026-12-08 after Box came from learn-lab's public surface and the internal-reach gap closed at 0: own=191 hits=2 -> 1.05%, down from own=193 hits=3 -> 1.55% on 2026-12-07 after LEARN_LAB_SURFACES narrowed learn-lab to its public surfaces (D158), up from own=152 hits=2 -> 1.32% on 2026-11-13 after lab_commons.temp was admitted by name, up from own=151 hits=2 -> 1.32% on 2026-11-08 after A1 (learn-lab joined the runtime), up from own=150 hits=2 -> 1.33% on 2026-10-23 after development-group isolation and URL-composition guards, itself up from "
        'own=126 hits=2 -> 1.59% after P11, up from own=125 repo=2 -> 1.6% after P9 admitted numerics-lab, up from own=109 repo=1 -> 0.92% after P12 '
        'added the R1 scipy guard, down from own=90 repo=1 -> 1.11% after P8 admitted lab_commons.outcomes on '
        '2026-10-17, down from own=84 repo=2 -> 2.38% on 2026-09-19, down from own=86 repo=2 -> 2.33% on '
        '2026-09-17, a `BELOW_THE_BAR` row: the facts are three distribution NAMES, which are strings.',
    ),
    'tests/architecture/test_the_verdict_run_takes_the_box.py': Placement(
        STAYS,
        'THE FAMILY BODY THIS BOUND WAS RETIRED UPSTREAM (2026-10-13) with the lock and wait modules it '
        "drove: the machine-wide claim is `lab_commons.box`, whose ledger the kit's suite plants contention "
        "on. LOCAL, and it is the whole file: the reading that THIS repo's cited entry point, "
        '`dev_lab.dev.verify`, still routes its run through `verifybox.boxed` -- by AST over the '
        'installed source, with a planted source that names the call without making it. RE-MEASURED '
        "2026-10-23 after retired helper removal: own=21 hits=0, up from own=17 on 2026-09-19 when the arms were a famtest's; the shape is "
        "the sibling lab's, under the binder ceiling.",
    ),
    'tests/architecture/test_this_checkout_is_visible_on_origin.py': Placement(
        STAYS,
        'EXECUTED 2026-09-17 AND THE SIDE CORRECTED 2026-09-19; the seam was narrower than the row ever read. '
        '`dev_lab.dev.checkout` already answered "what is here that origin does not have" and this file already '
        'imported it; what was still forked were the assertions and, above all, the two planted git FIXTURES -- '
        'factored out here and inlined per function in the sibling lab, which is a control written twice and therefore '
        'a control that can be wrong in one copy. `dev_lab.dev.famtests.visibility` now ships `plant_checkout` and '
        '`commit` beside `assert_readable`, `assert_origin_branch_set`, `assert_the_remote_is_the_authority`, '
        '`assert_one_pushable_branch`, `assert_local_only_branches` and `assert_the_planted_debris_is_named`. LOCAL, '
        "each a keyword with NO DEFAULT upstream: optimi-lab's trunk NAME (the `LAB_CZ_BASE_REF` shape -- a repo judged "
        'against a guessed `main` resolves to nothing, finds no commits and REPORTS ITSELF CLEAN), and the two '
        'two-sided branch pins, one of which still names `fix/p0-integration-blockers`. MEASURED 2026-10-25: own=13 '
        'hits=0 once the live-branch tests left for the forge `branchset` status, down from own=17 on 2026-10-19 and from own=74, admitted by the 50-line binder ceiling. THE RELABEL COST THIS FILE ONE WORD AND THE '
        'WORD IS THE POINT. Property 2 refuses a STAYS with no repo noun anywhere in it, and this file had none -- it '
        'said "this repo" throughout and never said WHICH. That is the evidence the label is paid for, so the pronoun '
        'is now the name; no sentence was added to make a scan fire.',
    ),
}


# --------------------------------------------------------------------------- THE MEASUREMENT
#
# THE READERS AND THE METER ARE `dev_lab.dev.famtests.{placement,density}`. Everything below is a
# BINDER: it supplies the repo-shaped arguments the kit refuses to default, and holds no mechanism of
# its own. What used to be here -- the walk, the docstring/comment blanker, the delegation-import
# reader, the `Density` dataclass and `measure_density` -- was one of FOUR hand-rolled copies of one
# body in this family, and it is DELETED rather than wrapped.


def placed_files(root: Path | None = None) -> tuple[str, ...]:
    """Every runnable file this table must classify, as sorted repo-relative POSIX paths."""
    return placement.placed_files(root or repo_root(), trees=SCANNED, suffixes=RUNNABLE_SUFFIXES, not_placed=NOT_PLACED)


def nouns_in_prose(rel: str, root: Path | None = None) -> set[str]:
    """Every repo noun anywhere in *rel*, PROSE INCLUDED -- what property 2 reads.

    Property 2 asks only whether evidence EXISTS, and it is deliberately the generous reading: a
    file that explains in its docstring which optimization fact it is about has said something true.
    That generosity is exactly why property 4 exists, and section 4's own controls pin that prose
    buys no DENSITY. Renamed from `nouns_in` in the same edit that adopted the kit, because the kit
    publishes a `nouns_in` that takes TEXT and this one takes a PATH -- one spelling for two
    signatures is how a caller passes the wrong thing and gets an answer anyway.
    """
    text = (root or repo_root()).joinpath(rel).read_text(encoding='utf-8', errors='replace')
    return density.nouns_in(text, noun=NOUN)


def nouns_in_code(rel: str, root: Path | None = None) -> set[str]:
    """Every repo noun in *rel*'s CODE, docstrings and comments blanked -- what property 3 reads.

    THE ASYMMETRY WITH `nouns_in_prose` IS DELIBERATE AND IT WAS MEASURED IN THE SIBLING. Property
    3's hazard is carrying a repo fact into a vendor-neutral package, and a fact only a SENTENCE
    carries is rewritten by the move itself. Reading prose there produces FALSE REFUSALS: on the
    first run of the sibling lab's copy of this guard, 2026-09-17, three correct `MOVES` rows were refused
    because their docstrings used an English word and named their own repo while explaining where a
    contradiction had been found. None of those is a domain fact.

    A non-Python file has no AST, so its whole text is its code: a shell script carries no docstring
    to be generous about.
    """
    path = (root or repo_root()).joinpath(rel)
    text = path.read_text(encoding='utf-8', errors='replace')
    if path.suffix != '.py':
        return density.nouns_in(text, noun=NOUN)
    return density.nouns_in('\n'.join(density.code_only(text)), noun=NOUN)


def measure(source: str) -> density.Density:
    """The density reading for *source*, with this repo's signal and delegation home supplied."""
    return density.measure_density(source, signals=(NOUN,), delegation_homes=DELEGATION_HOMES)


def is_justified(reading: density.Density) -> bool:
    """Whether a row clears THIS repo's two bars -- OURS or a BINDER, and nothing between."""
    return density.justified(reading, ceiling=OWN_MECHANISM_CEILING, minimum_pct=MIN_REPO_DENSITY_PCT)


#: CALIBRATED ON THIS TREE, 2026-09-17, and BOUNDED BY MEASUREMENT ON BOTH SIDES rather than chosen.
#: Every number below is `measure_density` run on the real file.
#:
#:     ADMIT   scripts/dep.py                              own= 22  repo=1   the reference binder
#:     ADMIT   the no-CJK binder (deleted 2026-11-07)      own= 38  repo=0   declaration + control
#:     ADMIT   test_a_bounded_wait_names_its_remedy.py     own= 43  repo=0   the LARGEST admitted
#:     REFUSE  test_a_pin_is_a_named_set.py                own= 67  repo=0   carries its own scan
#:     REFUSE  test_a_relative_tolerance_carries_its_floor own= 71  repo=0   carries its own scan
#:
#: The ceiling must exceed 43 and fall below 67; 50 is the round number in that interval.
#:
#: BOTH REFUSED ROWS ARE NOW DATED CALIBRATION READINGS AND NEITHER DESCRIBES ITS FILE, which is
#: said here rather than silently corrected. `test_a_relative_tolerance_carries_its_floor` adopted
#: `famtests.approxfloors` on 2026-09-18 and now reads own=27; `test_a_pin_is_a_named_set` adopted
#: `famtests.countpins` on 2026-09-19 and now reads own=20. Both would ADMIT today, so NO LIVE FILE
#: HOLDS THE INTERVAL'S UPPER END -- and that is the ordinary end state of a finished migration, not
#: a defect: the ceiling's job was to refuse the forked bodies, and there are none left to refuse.
#: The rows are kept, and `CEILING_REFUSES` is NOT re-taken from today's tree, because deleting them
#: would erase the evidence the ceiling was derived from and a ceiling re-derived from files that
#: all pass is a number tuned to pass them. A calibration whose refused end is unrecorded is a
#: number nobody can re-argue.
#:
#: IT IS NOT A FAMILY CONSTANT AND THE KIT DELIBERATELY DOES NOT SHIP ONE, which is the finding the
#: placement half exists to carry. Three of the family's four rosters read 50 and the fourth --
#: a downstream repo's `scripts/` -- reads 40 over an interval of (35, 42) that EXCLUDES 50, while this
#: tree's (43, 67) excludes 40. A module shipping one number would have been wrong for one consumer
#: on that consumer's own evidence, and wrong in the ADMITTING direction, which is the silent one.
#: What ships instead is `assert_ceiling_is_bounded`, and the two readings below are its arguments --
#: until now this bracket lived in the comment above, where nothing could check it and where a bar
#: quietly widens to absorb the row that reds.
OWN_MECHANISM_CEILING: Final = 50

#: `test_a_bounded_wait_names_its_remedy.py`, own=43 -- the LARGEST reading the ceiling must ADMIT.
CEILING_ADMITS: Final = 43

#: `test_a_pin_is_a_named_set.py`, own=67 when the interval was bounded -- the SMALLEST reading the
#: ceiling must REFUSE. The calibration reading is not re-taken: a ceiling re-derived from today's
#: files is a number tuned to pass them.
CEILING_REFUSES: Final = 67

#: BOUNDED THE SAME WAY, measured 2026-09-17: above `test_the_public_surface_is_declared.py` (0.65%,
#: which scans this package and still reads near zero) and at or below
#: `test_optimi_lab_adopts_the_shared_registry.py` (3.06%, which is this repo's adoption table and
#: could not belong anywhere else). 3.0 is the round number in that interval, and the interval here
#: is TIGHT -- 3.06% clears it by six hundredths -- which is stated rather than hidden: a bar this
#: close to a live row is a bar whose next re-measurement may move a label. All four rosters in the
#: family measured 3.0 independently and the kit STILL does not ship it: four independent
#: measurements of a number are evidence FOR the number, not a license to stop measuring it.
MIN_REPO_DENSITY_PCT: Final = 3.0

#: `test_optimi_lab_adopts_the_shared_registry.py`, 3.06% -- the SMALLEST percentage the bar must
#: ADMIT, and the tightest bracket in the family.
MINIMUM_ADMITS: Final = 3.06

#: `test_the_public_surface_is_declared.py`, 0.65% when the interval was bounded (2026-09-17) -- the
#: LARGEST percentage the bar must REFUSE. The calibration reading is not re-taken.
MINIMUM_REFUSES: Final = 0.65

#: THE SHORTFALL ON RECORD. FOUR `STAYS` rows fail the density guard today, and the count is
#: re-taken here rather than trusted: this line read "Six" on 2026-09-19 against a dict of five, which
#: is the count-pin failure inside the very table that refuses count pins. The set itself was always
#: right -- `test_the_migration_boundary_is_declared.py` parametrizes over the KEYS and never over this
#: sentence, so nothing could fail on the digit. It reads FOUR from 2026-09-19 because
#: `test_a_pin_is_a_named_set.py` adopted `famtests.countpins` and fell from own=68 to own=20, under
#: the binder ceiling; that adoption also emptied the `SPLITS` side of the table, so every remaining
#: row here is a `STAYS`.
#:
#: TWO ROWS LEFT THIS SET ON 2026-09-18 AND THEY LEFT BY BEING DELETED rather than re-worded:
#: `test_memory_lives_under_a_date.py` (own 87 -> 21) and
#: `test_the_roster_is_re_read_against_the_kit.py` (own 88 -> 21) both adopted their family halves
#: and fell under the binder ceiling. A strict xfail that starts passing is a row to REMOVE, which is
#: the direction this ratchet exists to make cheap. Two others JOINED for the opposite reason: their
#: own counts rose when the kit adoption gave them headroom constants and planted controls to carry.
#:
#: Every row is xfailed STRICTLY with its measurement and its date, so each must be REMOVED in the
#: same commit that fixes its file, and no new row can join the list by accident. Loosening either
#: bar to absorb them was available and is refused: it would delete the finding rather than record it.
#:
#: CONFIDENCE IS NOT UNIFORM AND SAYING SO IS THE POINT. ONE reads 0.00% -- re-measured 2026-09-19,
#: down from four as the adopting rows left -- which is the same reading a
#: genuine misclassification gives. `test_the_runtime_stays_pure.py` (1.52%) and the registry
#: adoption (2.27%) sit under the bar with hits (re-read 2026-10-18, when `_famconfig.py` left the set under the binder ceiling), and for those this says "no evidence of density", never "this row is wrong".
#: `test_the_public_surface_is_declared.py` LEFT on 2026-11-26 (own=174 hits=10 -> 5.75%): its
#: LAZY_IMPORT_PINS now name the optimi_lab solver modules whose surrogate imports are deferred.
BELOW_THE_BAR: Final[dict[str, str]] = {
    'tests/architecture/test_the_library_keeps_its_walls.py': (
        'MEASURED 2026-12-07: own=93 hits=2 -> 2.15%, forty-three lines over the binder ceiling. The lines are '
        'three AST walks (raw raise/assert, I/O imports, None-defaulted seed) and their planted controls, stated '
        'in Python nouns a repo-noun scan cannot see. THE SEAM IT OWES is upstream: a `dev_lab.dev.famtests` '
        'scanner per wall would leave only the allow-set and the package names here.'
    ),
    'tests/architecture/test_the_dependency_door_is_wired.py': (
        'MEASURED 2026-11-26: own=54 hits=1 -> 1.85%, four lines over the binder ceiling. The four are the '
        'private box machine file (optimi-lab #221): a TOML string and the fixture lines that declare it, '
        'which no noun scan sees. THE SEAM IT OWES is upstream: dev-lab ships its own `_a_box_of_its_own` '
        'only in its tests/conftest.py; a `dev_lab.dev.famtests` fixture would leave one import here.'
    ),
    'tests/architecture/test_equation_solving_is_numerics_labs.py': (
        'MEASURED 2026-10-18: own=57 hits=1 -> 1.75%, seven lines over the binder ceiling. The lines are '
        "the KERNEL NAME list -- numerics-lab's nouns (line search, trust region, quasi-Newton, Krylov, "
        "Cholesky, KKT), which are another repo's names by construction, so a scan for this repo's nouns "
        'cannot see the very thing the guard is about. Thinning it would delete the list it enforces.'
    ),
    'tests/architecture/test_the_install_doors_deliver_the_declared_kit.py': (
        'RE-MEASURED 2026-10-18: own=66 hits=1 -> 1.52%, sixteen lines over the binder ceiling, down from '
        'own=75 on 2026-10-04 when the pre-commit row was still declared. The lines are the door-census ROWS '
        'that came home from lab-commons -- paths, counts and reasons, which no noun scan sees. They are '
        'facts about this tree and belong here; THE SEAM IT OWES is upstream, a census read from data rather '
        'than a hand-typed tuple.'
    ),
    'tests/architecture/test_optimi_lab_adopts_the_shared_registry.py': (
        'RE-MEASURED 2026-10-18 after the branch-flow adoption: own=132 repo=3 -> 2.27%, up from own=108 '
        'repo=3 -> 2.78% on 2026-10-03; the new lines are rule IDs mapped to mechanism paths (the hook table, '
        'the forge declaration, the delegated admission), and the noun scan sees neither spelling. THE SEAM '
        'IT OWES is upstream: `dev_lab.dev.rules` could read the mechanism table from data rather than a '
        'hand-typed dict, leaving only the repo facts here.'
    ),
    'tests/architecture/test_the_agent_guard_is_live.py': (
        'RE-MEASURED 2026-10-24: own=68 hits=1 -> 1.47% with TREE-HAS-A-LIVE-RUN pinned, up from own=67 hits=1 -> 1.49% on 2026-10-23, eighteen lines over the binder ceiling after the '
        'new reset/stage controls and workstation marker, up from own=61 hits=0 on 2026-10-19, '
        'up from own=58 on 2026-10-18, up from own=52 '
        'on 2026-10-03. The lines are rule names the kit shipped unconditionally (BARE-INTERPRETER, '
        'WORKTREES-STAY-INSIDE, RECURSIVE-GREP, REPORTS-LIVE-IN-MEMORY and the rest) added to the shipped-set '
        'pin -- rule IDs, which no noun scan sees. THE SEAM IT OWES is upstream: the shipped set is derivable '
        'from the adoption plus the registry, leaving only the exits here.'
    ),
    'tests/architecture/test_the_runtime_stays_pure.py': (
        'RE-MEASURED 2026-10-18: own=125 repo=2 -> 1.6%, up from own=109 repo=1 -> 0.92% (P12) the same day, down from own=90 repo=1 -> 1.11% on 2026-10-17, down from own=84 repo=2 -> 2.38% on 2026-09-19, from own=86 repo=2 -> 2.33% on '
        '2026-09-17, under the 3.0% bar and over the ceiling. The '
        'reading is honest: the fact this file enforces is WHICH THREE DISTRIBUTIONS are permitted, '
        "and `numpy`, `scipy` and `numerics-lab` are other people's names, so a scan for this "
        "repo's nouns cannot see the very thing the guard is about. THE REMEDY IS NOT TO THIN IT: "
        'the import walk is twenty lines and the permitted set is the deliverable. It sits under a '
        'bar written for a different shape, which is what this row records rather than argues away.'
    ),
}


def stays_rows() -> list:
    """Return every `STAYS` and `SPLITS` row as a param, strict-xfailed where `BELOW_THE_BAR` says so.

    `SPLITS` IS PARAMETRIZED HERE DELIBERATELY AND THAT IS THE CEILING ON THE LABEL. `SPLITS` is the
    escape hatch the density guard's own failure message offers, and an escape hatch needs a CEILING
    rather than just a reason: holding it to the SAME bar as `STAYS` means relabelling a red row
    cannot green it. A finished split leaves a binder or a file that is genuinely ours, which is
    precisely what `STAYS` must satisfy, so a separate gentler bar would let the label the author
    picked decide the standard -- and a label the author picks is not a measurement.
    """
    params = []
    rows = sorted(rel for rel, row in PLACEMENT.items() if row.side in (STAYS, SPLITS) and rel not in SHELL_ROWS)
    for rel in rows:
        reason = BELOW_THE_BAR.get(rel)
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        params.append(pytest.param(rel, marks=marks))
    return params
