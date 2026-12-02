"""CONFIG-VALUES-CARRY-UNITS on optimi-lab's tracked TOML, documented TOML and declared Python schemas."""

from pathlib import Path

import pytest
from dev_lab.dev import configkeys, floors
from dev_lab.dev.rules import tracked_files

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(('suffix', 'floor', 'headroom'), [('.toml', 2, 2), ('.md', 35, 12), ('.py', 295, 32)])
def test_a_tracked_config_key_does_not_spell_its_unit(suffix: str, floor: int, headroom: int) -> None:
    files = sorted(name for name in tracked_files(_ROOT) if name.endswith(suffix))
    floors.assert_floor(len(files), floor=floor, what=suffix)
    floors.assert_floor_still_binds(len(files), floor=floor, headroom=headroom, what=suffix)
    failures = [configkeys.refusal(site) for name in files for site in configkeys.sites_in(_ROOT / name, name)]
    assert not failures, '\n'.join(failures)


def test_a_unit_belongs_in_the_value_not_the_key() -> None:
    assert [site.key for site in configkeys.toml_sites('wall_minutes = 3', 'control')] == ['wall_minutes']
    assert not configkeys.toml_sites('wall = "3 min"', 'control')
