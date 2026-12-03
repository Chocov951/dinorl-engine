from pathlib import Path
from typing import cast

from dinorl_engine.core.actions import Action
from dinorl_engine.core.constants import Actor
from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.rl.training.config import PPOConfig
from dinorl_engine.rl.training.player_config import PlayerTrainingConfig, branch_transfer_kind
from dinorl_engine.rl.training.player_self_play import PlayerSelfPlayPool


def test_self_play_mode_is_frozen_and_starts_a_new_branch_environment() -> None:
    bot_pool = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    self_play = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(), self_play=True)
    assert PlayerTrainingConfig.from_mapping(self_play.to_mapping()) == self_play
    assert self_play.sha256 != bot_pool.sha256
    assert branch_transfer_kind(bot_pool, self_play) == "weights_only"
    assert branch_transfer_kind(self_play, bot_pool) == "weights_only"
    assert branch_transfer_kind(self_play, self_play) == "weights_only"


def test_self_play_restores_the_original_snapshot_and_uses_new_weights_for_new_games(
    tmp_path: Path,
) -> None:
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(), self_play=True)
    bridge = PPORecoveryBridge(
        tmp_path,
        run_id="run-self",
        units=2,
        metadata=player_metadata(config, seed=20, player_config=settings),
    )
    bridge.train_one(1, config=config, seed=20, player_config=settings)
    record = bridge.latest()
    assert record is not None
    states = cast(list[dict[str, object]], record.state["environments"])
    assert {state["opponent_id"] for state in states} == {"self-play-unit-0"}

    def load(unit: int):
        return bridge._load_self_play_policy(config, 20, unit)

    original = DinoRLSingleAgentEnv(
        seed=20, training_opponent_pool=PlayerSelfPlayPool(base=0, current=0, load_policy=load)
    )
    resumed = DinoRLSingleAgentEnv(
        seed=20, training_opponent_pool=PlayerSelfPlayPool(base=0, current=1, load_policy=load)
    )
    try:
        original.reset(options={"learner_actor": Actor.A, "first_actor": Actor.B})
        state = original.export_recovery_state()
        resumed.restore_recovery_state(state)
        assert resumed.export_recovery_state() == state
        original.step(int(Action.END_TURN))
        resumed.step(int(Action.END_TURN))
        assert original.export_recovery_state() == resumed.export_recovery_state()
        resumed.reset()
        assert resumed.export_recovery_state()["opponent_id"] == "self-play-unit-1"
    finally:
        original.close()
        resumed.close()

    bridge.train_one(2, config=config, seed=20, player_config=settings)
    record = bridge.latest()
    assert record is not None
    assert "self-play-unit-1" in cast(dict[str, object], record.state["opponent_diagnostics"])
    child = PPORecoveryBridge(
        tmp_path / "child", run_id="run-child", units=1, base_unit=2, metadata=bridge.metadata
    )
    child.fork_from(
        bridge,
        parent_unit=2,
        transfer_kind="weights_only",
        parent_config=settings,
        child_config=settings,
    )
    child.train_one(1, config=config, seed=20, player_config=settings)
    branch = child.latest()
    assert branch is not None
    assert set(cast(dict[str, object], branch.state["opponent_diagnostics"])) == {
        "self-play-unit-2"
    }
