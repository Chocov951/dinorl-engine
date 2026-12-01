"""Checkpoint diagnostics are planned without counting uncommitted units."""

import pytest

from dinorl_engine.rl.evaluation.player_schedule import due_checkpoint_units


def test_initial_and_five_unit_boundaries_are_planned_once() -> None:
    assert due_checkpoint_units(base=0, validated=0, reserved=12, recorded=set()) == (0,)
    assert due_checkpoint_units(base=0, validated=5, reserved=12, recorded={0}) == (5,)
    assert due_checkpoint_units(base=0, validated=10, reserved=12, recorded={0, 5}) == (10,)
    assert due_checkpoint_units(base=0, validated=12, reserved=12, recorded={0, 5, 10}) == (12,)


def test_branch_initial_checkpoint_and_absolute_boundaries() -> None:
    assert due_checkpoint_units(base=3, validated=0, reserved=6, recorded=set()) == (3,)
    assert due_checkpoint_units(base=3, validated=2, reserved=6, recorded={3}) == (5,)
    assert due_checkpoint_units(base=3, validated=6, reserved=6, recorded={3, 5}) == (9,)


@pytest.mark.parametrize("base,validated,reserved", [(-1, 0, 1), (0, 2, 1), (0, 0, 0)])
def test_invalid_counters_are_rejected(base: int, validated: int, reserved: int) -> None:
    with pytest.raises(ValueError):
        due_checkpoint_units(base=base, validated=validated, reserved=reserved, recorded=set())
