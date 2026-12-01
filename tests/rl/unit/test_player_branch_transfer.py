"""Branch weight transfers never copy an optimizer or train a model."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
from dinorl_engine.rl.training.branch import transfer_branch_policy
from dinorl_engine.rl.training.unit import create_maskable_ppo


def test_changed_branch_restores_markers_with_fresh_optimizer_without_ppo(tmp_path: Path) -> None:
    from dinorl_engine.rl.env.vectorization import (
        VectorBackend,
        VectorEnvironmentConfig,
        create_vector_environment,
    )
    from dinorl_engine.rl.orchestration.player_ppo import (
        PPORecoveryBridge,
        _reinitialize_branch_runner,
        player_metadata,
    )
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.rewards.runtime import compile_reward
    from dinorl_engine.rl.s6 import _UniformScriptedPool
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
    from dinorl_engine.rl.training.resume import (
        capture_process_rng_state,
        export_vector_recovery_state,
    )
    from dinorl_engine.rl.training.runner import AtomicPPOUnitRunner, _save_ppo_resume_arrays

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    old = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    new = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.8))
    vector = VectorEnvironmentConfig(VectorBackend.DUMMY, 2, 20)
    env = create_vector_environment(
        vector,
        training_opponent_pool=_UniformScriptedPool(),
        reward_program=compile_reward(old.reward_source),
    )
    restored = None
    try:
        model = create_maskable_ppo(
            env,
            seed=20,
            n_steps=vector.n_steps,
            architecture=LocalMLPV2Architecture.COMPACT,
            ppo=old.ppo,
        )
        model._last_obs = env.reset()
        model._last_episode_starts = np.ones(2, dtype=bool)
        model.num_timesteps = 123
        with torch.no_grad():
            model.policy.action_net.weight.fill_(0.125)
            model.policy.value_net.weight.fill_(0.125)
        parent = PPORecoveryBridge(
            tmp_path / "parent",
            run_id="parent",
            units=1,
            metadata=player_metadata(config, seed=20, player_config=old),
        )
        parent.recovery.commit_json_state(
            unit_id="unit-1",
            sequence=1,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": "parent",
                "metadata": parent.metadata,
                "configuration": {"backend": "dummy", "n_envs": 2, "seed": 20},
                "environments": export_vector_recovery_state(env),
                "process_rng": capture_process_rng_state(),
                "metrics": {
                    "learner_transitions": 0,
                    "engine_actions": 0,
                    "epochs": 0,
                    "optimizer_steps": 0,
                    "diagnostics": {},
                },
            },
            write_files=lambda directory: _save_ppo_resume_arrays(model, directory),
        )
        parent.reconcile(1)
        child = PPORecoveryBridge(
            tmp_path / "child",
            run_id="child",
            units=1,
            base_unit=1,
            metadata=player_metadata(config, seed=20, player_config=new),
        )
        child.fork_from(parent, parent_unit=1, transfer_kind="reward_or_gamma")
        runner, _, record = AtomicPPOUnitRunner.restore_latest(
            run_id="child",
            configuration=vector,
            recovery_store=child.recovery,
            ledger=child.ledger,
            recovery_metadata=child.metadata,
            environment_factory=lambda v: create_vector_environment(
                v,
                training_opponent_pool=_UniformScriptedPool(),
                reward_program=compile_reward(new.reward_source),
            ),
            reconcile_debit=False,
        )
        restored = runner.environment
        branch = _reinitialize_branch_runner(
            runner,
            bridge=child,
            record=record,
            vector=vector,
            seed=20,
            player_config=new,
            kind="reward_or_gamma",
        )
        assert branch.model.gamma == 0.8
        assert branch.model.num_timesteps == 123
        assert np.array_equal(branch.model._last_obs["grid"], model._last_obs["grid"])
        assert torch.equal(branch.model.policy.action_net.weight, model.policy.action_net.weight)
        assert not torch.equal(branch.model.policy.value_net.weight, model.policy.value_net.weight)
        assert not branch.model.policy.optimizer.state
        assert child.ledger.debited_units("child") == 0
    finally:
        env.close()
        if restored is not None:
            restored.close()


@pytest.mark.parametrize("kind", ["reward_or_gamma", "ppo_changed"])
def test_branch_copies_policy_and_selectively_preserves_critic(kind: str) -> None:
    parent_env = DinoRLSingleAgentEnv(seed=20)
    child_env = DinoRLSingleAgentEnv(seed=21)
    try:
        parent = create_maskable_ppo(
            parent_env, seed=20, architecture=LocalMLPV2Architecture.COMPACT
        )
        child = create_maskable_ppo(child_env, seed=21, architecture=LocalMLPV2Architecture.COMPACT)
        with torch.no_grad():
            for parameter in parent.policy.parameters():
                parameter.fill_(0.125)
        fresh_value = child.policy.value_net.weight.detach().clone()
        transfer_branch_policy(parent, child, kind=kind)
        assert torch.equal(child.policy.action_net.weight, parent.policy.action_net.weight)
        assert torch.equal(
            child.policy.features_extractor.network[0].weight,
            parent.policy.features_extractor.network[0].weight,
        )
        if kind == "reward_or_gamma":
            assert torch.equal(child.policy.value_net.weight, fresh_value)
        else:
            assert torch.equal(child.policy.value_net.weight, parent.policy.value_net.weight)
        assert not child.policy.optimizer.state
    finally:
        parent_env.close()
        child_env.close()
