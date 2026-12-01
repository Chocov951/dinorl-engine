"""Immutable player configuration independent of the frozen RL-S6 campaign."""

import pytest

from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
from dinorl_engine.rl.training.config import ConfigError, PPOConfig
from dinorl_engine.rl.training.player_config import PlayerTrainingConfig


def test_branch_kind_distinguishes_reward_gamma_and_other_ppo_changes() -> None:
    from dinorl_engine.rl.training.player_config import branch_transfer_kind

    parent = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    equivalent = PlayerTrainingConfig("\n" + REFERENCE_REWARD_SOURCE, PPOConfig())
    different_reward = PlayerTrainingConfig(
        "fn reward(t: Transition) -> Number { return 0.0; }", PPOConfig()
    )
    different_gamma = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.5))
    different_rate = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(learning_rate=0.001))
    assert branch_transfer_kind(parent, parent) == "exact"
    assert branch_transfer_kind(parent, equivalent) == "reward_or_gamma"
    assert branch_transfer_kind(parent, different_reward) == "reward_or_gamma"
    assert branch_transfer_kind(parent, different_gamma) == "reward_or_gamma"
    assert branch_transfer_kind(parent, different_rate) == "ppo_changed"


def test_player_configuration_freezes_reward_and_all_ppo_parameters() -> None:
    defaults = PlayerTrainingConfig.from_mapping(
        {"reward_source": REFERENCE_REWARD_SOURCE, "ppo": PPOConfig().to_mapping()}
    )
    changed = PlayerTrainingConfig.from_mapping(
        {
            "reward_source": REFERENCE_REWARD_SOURCE,
            "ppo": {**PPOConfig().to_mapping(), "gamma": 0.75},
        }
    )
    assert defaults.sha256 != changed.sha256
    assert defaults.reward_sha256 == changed.reward_sha256
    assert PlayerTrainingConfig.from_mapping(defaults.to_mapping()).sha256 == defaults.sha256
    assert len(defaults.sha256) == len(defaults.reward_sha256) == 64


@pytest.mark.parametrize(
    "value",
    [
        {"reward_source": "", "ppo": PPOConfig().to_mapping()},
        {"reward_source": "not a reward program", "ppo": PPOConfig().to_mapping()},
        {"reward_source": REFERENCE_REWARD_SOURCE, "ppo": {**PPOConfig().to_mapping(), "gamma": 2}},
        {
            "reward_source": REFERENCE_REWARD_SOURCE,
            "ppo": PPOConfig().to_mapping(),
            "device": "cuda",
        },
    ],
)
def test_player_configuration_rejects_invalid_and_server_controlled_fields(
    value: object,
) -> None:
    with pytest.raises((ConfigError, ValueError)):
        PlayerTrainingConfig.from_mapping(value)
