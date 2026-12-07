"""Three walls of the library, read off the source tree (D158, 2026-12-07).

* A failure a caller hits is a ``Refusal`` from ``optimi_lab.core.errors.refuse``, naming its cause and its door:
  no raw ``raise ValueError(`` / ``raise TypeError(`` and no ``assert`` (it vanishes under ``python -O``) under
  ``src/``, except the internal invariants ``RAW_FAILURE_ALLOWED`` declares by ``path::line text``.
* ``metric/`` and ``core/`` are pure numerics: they import no ``pathlib``, ``json`` or ``os``. Persistence
  belongs to ``study`` (which owns the record lock).
* Randomness enters through an explicit seed or generator: no parameter named ``seed`` or ``rng`` defaults to
  ``None``, the shape that draws operating-system entropy when a caller forgets it.

Each guard is one function, run on the tree and on a planted control.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

import pytest

_ROOT: Final = Path(__file__).resolve().parents[2]
_SRC: Final = _ROOT / 'src' / 'optimi_lab'

#: Declared internal invariants that may stay a raw raise or assert, as ``relative/path.py::stripped source``.
#: Empty: none is needed today. An entry is a decision taken here, by name.
RAW_FAILURE_ALLOWED: Final = frozenset[str]()

#: The packages that stay pure numerics, and the modules they may not import.
PURE_PACKAGES: Final = ('metric', 'core')
IO_MODULES: Final = frozenset({'pathlib', 'json', 'os'})

#: Parameter names that carry randomness.
RANDOM_PARAMETERS: Final = frozenset({'seed', 'rng'})


def _files() -> list[Path]:
    return sorted(p for p in _SRC.rglob('*.py') if p.name != '__version__.py')


def raw_failures(module: ast.Module) -> list[tuple[int, str]]:
    """THE GUARD: ``(line, kind)`` of every raw ``raise ValueError/TypeError(...)`` and every ``assert``."""
    found = []
    for node in ast.walk(module):
        if isinstance(node, ast.Assert):
            found.append((node.lineno, 'assert'))
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            func = node.exc.func
            if isinstance(func, ast.Name) and func.id in {'ValueError', 'TypeError'}:
                found.append((node.lineno, f'raise {func.id}'))
    return found


def io_imports(module: ast.Module) -> frozenset[str]:
    """THE GUARD: every module of ``IO_MODULES`` *module* imports."""
    names: list[str] = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return frozenset(n.split('.')[0] for n in names if n.split('.')[0] in IO_MODULES)


def entropy_defaults(module: ast.Module) -> list[str]:
    """THE GUARD: ``function(parameter)`` for every ``seed``/``rng`` parameter defaulting to ``None``."""
    found = []
    for node in ast.walk(module):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        pairs = list(zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True))
        pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if d is not None]
        for arg, default in pairs:
            if arg.arg in RANDOM_PARAMETERS and isinstance(default, ast.Constant) and default.value is None:
                found.append(f'{node.name}({arg.arg})')
    return found


def test_src_raises_refusals_not_raw_errors_or_asserts() -> None:
    offenders = []
    for path in _files():
        lines = path.read_text(encoding='utf-8').splitlines()
        rel = path.relative_to(_ROOT).as_posix()
        for line, kind in raw_failures(ast.parse('\n'.join(lines))):
            if f'{rel}::{lines[line - 1].strip()}' not in RAW_FAILURE_ALLOWED:
                offenders.append(f'{rel}:{line} {kind}')
    assert not offenders, (
        f'{offenders}: a failure a caller hits is refuse(...) from optimi_lab.core.errors, naming its cause and its '
        'door; an assert vanishes under python -O. A true internal invariant is declared in RAW_FAILURE_ALLOWED here.'
    )


def test_pure_packages_import_no_io() -> None:
    offenders = {
        p.relative_to(_ROOT).as_posix(): sorted(found)
        for package in PURE_PACKAGES
        for p in sorted((_SRC / package).rglob('*.py'))
        if (found := io_imports(ast.parse(p.read_text(encoding='utf-8'))))
    }
    assert not offenders, f'{offenders}: metric/ and core/ are pure numerics; persistence moves to study.'


def test_no_randomness_parameter_defaults_to_operating_system_entropy() -> None:
    offenders = {
        p.relative_to(_ROOT).as_posix(): found
        for p in _files()
        if (found := entropy_defaults(ast.parse(p.read_text(encoding='utf-8'))))
    }
    assert not offenders, (
        f'{offenders}: a seed or rng defaulting to None draws OS entropy, so the run cannot be reproduced; '
        'make it required (seed: int) or take a numpy Generator.'
    )


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ('def f():\n    raise ValueError("x")\n', [(2, 'raise ValueError')]),
        ('def f():\n    raise TypeError("x")\n', [(2, 'raise TypeError')]),
        ('def f(x):\n    assert x\n', [(2, 'assert')]),
        ('def f():\n    refuse("x")\n', []),
    ],
)
def test_the_raw_failure_guard_names_a_planted_one(source: str, expected: list[tuple[int, str]]) -> None:
    assert raw_failures(ast.parse(source)) == expected


def test_the_io_guard_names_a_planted_import() -> None:
    planted = ast.parse('import json\nfrom pathlib import Path\nimport os.path\nimport numpy\n')
    assert io_imports(planted) == {'json', 'pathlib', 'os'}


def test_the_entropy_guard_names_a_planted_default() -> None:
    planted = ast.parse(
        'def f(a, seed=None):\n    pass\ndef g(*, rng=None, seed: int):\n    pass\ndef h(seed):\n    pass\n'
    )
    assert entropy_defaults(planted) == ['f(seed)', 'g(rng)']
