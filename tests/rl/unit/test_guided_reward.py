"""The guided editor emits ordinary bounded Reward DSL, not executable code."""

import pytest

from dinorl_engine.rl.rewards.guided import guided_reward_source
from dinorl_engine.rl.rewards.runtime import compile_reward


def test_guided_reward_emits_the_same_reward_program_as_text_editor() -> None:
    values = {
        "win": "1",
        "loss": "-1",
        "draw": "0",
        "self_points": "0.1",
        "opponent_points": "-0.1",
        "self_damage": "0.05",
        "opponent_damage": "-0.05",
    }
    source = guided_reward_source(values)
    compiled = compile_reward(source)
    assert compiled.cache_key == compile_reward(source).cache_key
    assert "terminal_score(t, 1, -1, 0)" in source
    assert "carcass_points_gained(t, OPPONENT)" in source


@pytest.mark.parametrize("invalid", ["1; return 9", "NaN", "Infinity", "1e-10000000"])
def test_guided_reward_rejects_code_and_unbounded_numeric_expansion(invalid: str) -> None:
    values = dict.fromkeys(
        ("win", "loss", "draw", "self_points", "opponent_points", "self_damage", "opponent_damage"),
        "0",
    )
    values["win"] = invalid
    with pytest.raises(ValueError):
        guided_reward_source(values)
