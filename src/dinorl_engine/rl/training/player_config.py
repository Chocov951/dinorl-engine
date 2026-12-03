"""Validated, immutable player settings, distinct from the frozen RL-S6 campaign."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from dinorl_engine.rl.contracts import canonical_sha256
from dinorl_engine.rl.rewards.runtime import compile_reward
from dinorl_engine.rl.training.config import ConfigError, PPOConfig
from dinorl_engine.rl.training.opponent_pool import OFFICIAL_IDENTITY, FrozenOpponentPool

_POOL_SETTINGS_FORMAT = "player-training-config-v2"
_SELF_PLAY_FORMAT = "player-training-config-v3"


@dataclass(frozen=True, slots=True)
class PlayerTrainingConfig:
    """A compiled Reward DSL source and the exact player-selectable PPO settings."""

    reward_source: str
    ppo: PPOConfig
    opponent_pool: FrozenOpponentPool | None = None
    self_play: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reward_source, str)
            or not self.reward_source
            or len(self.reward_source.encode("utf-8")) > 32 * 1024
        ):
            raise ConfigError("reward_source must be non-empty and at most 32 KiB UTF-8")
        if not isinstance(self.ppo, PPOConfig):
            raise ConfigError("ppo must be a validated PPOConfig")
        if type(self.self_play) is not bool or (self.self_play and self.opponent_pool is not None):
            raise ConfigError("self-play and a bot pool are mutually exclusive")
        compile_reward(self.reward_source)

    @classmethod
    def from_mapping(cls, value: object) -> PlayerTrainingConfig:
        if not isinstance(value, Mapping) or set(value) not in (
            {"reward_source", "ppo"},
            {"format", "reward_source", "ppo", "opponent_pool"},
            {"format", "reward_source", "ppo", "self_play"},
        ):
            raise ConfigError("player configuration fields or format are invalid")
        if "opponent_pool" in value and value["format"] != _POOL_SETTINGS_FORMAT:
            raise ConfigError("unknown player configuration format")
        if "self_play" in value and (
            value["format"] != _SELF_PLAY_FORMAT or value["self_play"] is not True
        ):
            raise ConfigError("unknown self-play configuration format")
        if not isinstance(value["reward_source"], str) or not isinstance(value["ppo"], Mapping):
            raise ConfigError("invalid player configuration types")
        return cls(
            reward_source=value["reward_source"],
            ppo=PPOConfig.from_mapping(value["ppo"]),
            opponent_pool=(
                FrozenOpponentPool.from_mapping(value["opponent_pool"])
                if "opponent_pool" in value
                else None
            ),
            self_play="self_play" in value,
        )

    def to_mapping(self) -> dict[str, object]:
        mapping: dict[str, object] = {
            "reward_source": self.reward_source,
            "ppo": self.ppo.to_mapping(),
        }
        if self.opponent_pool is not None:
            mapping["format"] = _POOL_SETTINGS_FORMAT
            mapping["opponent_pool"] = self.opponent_pool.to_mapping()
        if self.self_play:
            mapping.update(format=_SELF_PLAY_FORMAT, self_play=True)
        return mapping

    @property
    def reward_sha256(self) -> str:
        return compile_reward(self.reward_source).cache_key

    @property
    def warnings(self) -> tuple[str, ...]:
        return compile_reward(self.reward_source).warnings

    @property
    def sha256(self) -> str:
        mapping = self.to_mapping()
        mapping.setdefault("format", "player-training-config-v1")
        mapping["reward_sha256"] = self.reward_sha256
        return canonical_sha256(mapping)


def branch_transfer_kind(
    parent: PlayerTrainingConfig, child: PlayerTrainingConfig
) -> Literal["exact", "reward_or_gamma", "ppo_changed", "weights_only"]:
    """Select the weight, optimizer and episode transfer rules without touching state."""
    if parent.self_play or child.self_play:
        return "weights_only"
    parent_pool = (
        OFFICIAL_IDENTITY if parent.opponent_pool is None else parent.opponent_pool.identity
    )
    child_pool = OFFICIAL_IDENTITY if child.opponent_pool is None else child.opponent_pool.identity
    if parent_pool != child_pool:
        return "weights_only"
    if parent.reward_source != child.reward_source or parent.ppo.gamma != child.ppo.gamma:
        return "reward_or_gamma"
    if parent.ppo != child.ppo:
        return "ppo_changed"
    return "exact"
