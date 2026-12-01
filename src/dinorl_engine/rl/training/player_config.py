"""Validated, immutable player settings, distinct from the frozen RL-S6 campaign."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from dinorl_engine.rl.contracts import canonical_sha256
from dinorl_engine.rl.rewards.runtime import compile_reward
from dinorl_engine.rl.training.config import ConfigError, PPOConfig


@dataclass(frozen=True, slots=True)
class PlayerTrainingConfig:
    """A compiled Reward DSL source and the exact player-selectable PPO settings."""

    reward_source: str
    ppo: PPOConfig

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reward_source, str)
            or not self.reward_source
            or len(self.reward_source.encode("utf-8")) > 32 * 1024
        ):
            raise ConfigError("reward_source must be non-empty and at most 32 KiB UTF-8")
        if not isinstance(self.ppo, PPOConfig):
            raise ConfigError("ppo must be a validated PPOConfig")
        compile_reward(self.reward_source)

    @classmethod
    def from_mapping(cls, value: object) -> PlayerTrainingConfig:
        if not isinstance(value, Mapping) or set(value) != {"reward_source", "ppo"}:
            raise ConfigError("player configuration must contain exactly reward_source and ppo")
        if not isinstance(value["reward_source"], str) or not isinstance(value["ppo"], Mapping):
            raise ConfigError("invalid player configuration types")
        return cls(reward_source=value["reward_source"], ppo=PPOConfig.from_mapping(value["ppo"]))

    def to_mapping(self) -> dict[str, object]:
        return {"reward_source": self.reward_source, "ppo": self.ppo.to_mapping()}

    @property
    def reward_sha256(self) -> str:
        return compile_reward(self.reward_source).cache_key

    @property
    def warnings(self) -> tuple[str, ...]:
        return compile_reward(self.reward_source).warnings

    @property
    def sha256(self) -> str:
        return canonical_sha256(
            {
                "format": "player-training-config-v1",
                "reward_sha256": self.reward_sha256,
                **self.to_mapping(),
            }
        )


def branch_transfer_kind(
    parent: PlayerTrainingConfig, child: PlayerTrainingConfig
) -> Literal["exact", "reward_or_gamma", "ppo_changed"]:
    """Select the V1 weight and optimizer transfer rules without touching state."""
    if parent.reward_source != child.reward_source or parent.ppo.gamma != child.ppo.gamma:
        return "reward_or_gamma"
    if parent.ppo != child.ppo:
        return "ppo_changed"
    return "exact"
