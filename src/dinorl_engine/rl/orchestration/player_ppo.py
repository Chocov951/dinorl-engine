"""Trusted PPO recovery and billing bridge for a single player training run."""

import hashlib
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecEnv

from dinorl_engine.rl.env.single_agent import TrainingOpponentPool
from dinorl_engine.rl.env.vectorization import (
    VectorBackend,
    VectorEnvironmentConfig,
    create_vector_environment,
)
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.ledger import UnitLedger
from dinorl_engine.rl.orchestration.player_worker import run_player_unit
from dinorl_engine.rl.rewards.runtime import compile_reward
from dinorl_engine.rl.s6 import _starter_model, _UniformScriptedPool
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
from dinorl_engine.rl.training.runner import (
    AtomicPPOUnitRunner,
    AtomicRecoveryStore,
    RecoveryRecord,
)


class PlayerPPOError(RuntimeError):
    """A player checkpoint cannot safely be resumed or billed."""


def player_config_sha256(config: S6Config) -> str:
    """Identify the player server configuration independently of storage paths."""
    from dinorl_engine.rl.contracts import canonical_sha256

    mapping = config.mapping
    for name in ("output_directory", "starter_directory", "beta_validation_pool"):
        del mapping[name]
    return canonical_sha256({"format": "player-server-config-v1", "configuration": mapping})


def compatible_player_config_hash(config: S6Config, value: object) -> bool:
    """Accept current portable identities and path-bound historical identities."""
    return value in (config.sha256, player_config_sha256(config))


def player_metadata(
    config: S6Config,
    *,
    seed: int,
    player_config: PlayerTrainingConfig | None = None,
    config_sha256: str | None = None,
) -> dict[str, object]:
    if config_sha256 is not None and not compatible_player_config_hash(config, config_sha256):
        raise PlayerPPOError("server configuration identity differs")
    result: dict[str, object] = {
        "phase": "player-ppo-v1",
        "architecture": config.architecture,
        "seed": seed,
        "s6_config_sha256": config.sha256 if config_sha256 is None else config_sha256,
        "starter_weights_sha256": config.starter_weights_sha256,
        "reward_sha256": (
            compile_reward(config.reward_dsl).cache_key
            if player_config is None
            else player_config.reward_sha256
        ),
        "training_opponents": list(config.training_opponents),
    }
    if player_config is not None:
        result["player_config_sha256"] = player_config.sha256
    return result


def _player_starter_model(
    config: S6Config,
    *,
    seed: int,
    pool: TrainingOpponentPool,
    player_config: PlayerTrainingConfig,
) -> tuple[VectorEnvironmentConfig, VecEnv, MaskablePPO]:
    from safetensors.torch import load_file

    from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
    from dinorl_engine.rl.training.unit import create_maskable_ppo

    vector = VectorEnvironmentConfig(VectorBackend.DUMMY, 2, seed)
    environment = create_vector_environment(
        vector,
        training_opponent_pool=pool,
        reward_program=compile_reward(player_config.reward_source),
    )
    try:
        model = create_maskable_ppo(
            environment,
            seed=seed,
            n_steps=vector.n_steps,
            architecture=LocalMLPV2Architecture.COMPACT,
            ppo=player_config.ppo,
        )
        model.policy.load_state_dict(
            load_file(config.starter_directory / "weights.safetensors", device="cpu"), strict=True
        )
    except Exception:
        environment.close()
        raise
    return vector, environment, model


def _reinitialize_branch_runner(
    runner: AtomicPPOUnitRunner,
    *,
    bridge: "PPORecoveryBridge",
    record: RecoveryRecord,
    vector: VectorEnvironmentConfig,
    seed: int,
    player_config: PlayerTrainingConfig,
    kind: str,
) -> AtomicPPOUnitRunner:
    """Build a fresh optimizer and apply the versioned transfer to a trusted checkpoint."""
    from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
    from dinorl_engine.rl.training.branch import transfer_branch_policy
    from dinorl_engine.rl.training.resume import (
        restore_process_rng_state,
        restore_vector_recovery_state,
    )
    from dinorl_engine.rl.training.runner import _restore_ppo_resume_arrays
    from dinorl_engine.rl.training.unit import create_maskable_ppo

    model = create_maskable_ppo(
        runner.environment,
        seed=seed,
        n_steps=vector.n_steps,
        architecture=LocalMLPV2Architecture.COMPACT,
        ppo=player_config.ppo,
    )
    transfer_branch_policy(runner.model, model, kind=kind)
    _restore_ppo_resume_arrays(model, record.directory / "ppo_state.npz")
    restore_vector_recovery_state(runner.environment, record.state.get("environments"))
    restore_process_rng_state(record.state.get("process_rng"))
    return AtomicPPOUnitRunner(
        run_id=bridge.run_id,
        configuration=vector,
        model=model,
        environment=runner.environment,
        recovery_store=bridge.recovery,
        ledger=bridge.ledger,
        recovery_metadata=bridge.metadata,
    )


class PPORecoveryBridge:
    """Reconcile verified atomic PPO records against the real unit ledger."""

    def __init__(
        self,
        root: Path,
        *,
        run_id: str,
        units: int,
        metadata: Mapping[str, object],
        base_unit: int = 0,
        runtime_validator: Callable[[Mapping[str, object]], bool] | None = None,
    ) -> None:
        if type(base_unit) is not int or base_unit < 0:
            raise ValueError("base unit must be a non-negative integer")
        self.run_id = run_id
        self.units = units
        self.base_unit = base_unit
        self.metadata = dict(metadata)
        self.runtime_validator = runtime_validator
        self.units_path = root / "recovery" / "units"
        self.recovery = AtomicRecoveryStore(root / "recovery")
        self.ledger = UnitLedger(root / "ledger.sqlite3")
        self.ledger.reserve(run_id=run_id, units=units, idempotency_key=f"{run_id}-reserve")

    def latest(self) -> RecoveryRecord | None:
        record = self.recovery.load_latest()
        for path in self.units_path.iterdir():
            if path.is_dir() and path.name.startswith("unit-"):
                suffix = path.name.removeprefix("unit-")
                if not suffix.isascii() or not suffix.isdigit() or int(suffix) <= 0:
                    raise PlayerPPOError("invalid recovery unit directory")
                if record is None or int(suffix) > record.sequence:
                    raise PlayerPPOError("latest recovery is missing or corrupt")
        if record is not None and (
            record.unit_id != f"unit-{record.sequence}"
            or not self.base_unit <= record.sequence <= self.base_unit + self.units
            or record.state.get("format") != "dinorl-ppo-unit-recovery-v1"
            or record.state.get("run_id") != self.run_id
            or record.state.get("metadata") != self.metadata
            or (self.runtime_validator is not None and not self.runtime_validator(record.state))
            or not {"model.zip", "ppo_state.npz"}.issubset(record.files)
        ):
            raise PlayerPPOError("recovery provenance or PPO files are invalid")
        return record

    def sequence(self) -> int:
        record = self.latest()
        if record is None:
            if self.base_unit:
                raise PlayerPPOError("continuation checkpoint is not initialized")
            return 0
        return record.sequence - self.base_unit

    def reconcile(self, unit: int) -> None:
        record = self.latest()
        if record is None or unit < 1 or record.sequence != self.base_unit + unit:
            raise PlayerPPOError("cannot debit an unverified recovery")
        self.ledger.debit_validated_unit(
            run_id=self.run_id,
            unit_id=record.unit_id,
            idempotency_key=f"{self.run_id}-debit-{record.unit_id}",
        )

    def train_one(
        self,
        unit: int,
        *,
        config: S6Config,
        seed: int,
        player_config: PlayerTrainingConfig | None = None,
        pre_commit: Callable[[], None] | None = None,
        recovery_provenance: Mapping[str, object] | None = None,
    ) -> None:
        """Run one PPO unit from the common starter or the last verified recovery."""
        config.validate()
        vector = VectorEnvironmentConfig(VectorBackend.DUMMY, 2, seed)
        if self.metadata != player_metadata(
            config,
            seed=seed,
            player_config=player_config,
            config_sha256=str(self.metadata.get("s6_config_sha256")),
        ):
            raise PlayerPPOError("training configuration differs from frozen recovery provenance")
        if self.sequence() != unit - 1:
            raise PlayerPPOError("training unit is not the next recovery sequence")
        weights = config.starter_directory / "weights.safetensors"
        try:
            valid = (
                hashlib.sha256(weights.read_bytes()).hexdigest() == config.starter_weights_sha256
            )
        except OSError:
            valid = False
        if not valid:
            raise PlayerPPOError("starter weights missing or invalid")
        pool: TrainingOpponentPool = (
            _UniformScriptedPool()
            if player_config is None or player_config.opponent_pool is None
            else player_config.opponent_pool
        )
        if player_config is not None and player_config.self_play:
            from dinorl_engine.rl.training.player_self_play import PlayerSelfPlayPool

            pool = PlayerSelfPlayPool(
                base=self.base_unit,
                current=self.base_unit + unit - 1,
                load_policy=lambda source: self._load_self_play_policy(config, seed, source),
            )
        baseline = self.latest() if unit == 1 and self.base_unit else None
        weights_only = (
            baseline is not None and baseline.state.get("branch_transfer") == "weights_only"
        )
        if unit == 1 and (self.base_unit == 0 or weights_only):
            if player_config is None:
                _, environment, model = _starter_model(
                    config, seed=seed, pool=_UniformScriptedPool()
                )
            else:
                _, environment, model = _player_starter_model(
                    config, seed=seed, pool=pool, player_config=player_config
                )
            if baseline is not None:
                try:
                    parent_model = MaskablePPO.load(baseline.directory / "model.zip", device="cpu")
                    model.policy.load_state_dict(parent_model.policy.state_dict(), strict=True)
                except Exception:
                    environment.close()
                    raise
            runner = AtomicPPOUnitRunner(
                run_id=self.run_id,
                configuration=vector,
                model=model,
                environment=environment,
                recovery_store=self.recovery,
                ledger=self.ledger,
                recovery_metadata=self.metadata,
            )
        else:
            runner, _, record = AtomicPPOUnitRunner.restore_latest(
                run_id=self.run_id,
                configuration=vector,
                recovery_store=self.recovery,
                ledger=self.ledger,
                environment_factory=lambda value: create_vector_environment(
                    value,
                    training_opponent_pool=pool,
                    reward_program=compile_reward(
                        config.reward_dsl if player_config is None else player_config.reward_source
                    ),
                ),
                recovery_metadata=self.metadata,
                reconcile_debit=not (unit == 1 and self.base_unit > 0),
            )
            if unit == 1 and self.base_unit > 0:
                kind = record.state.get("branch_transfer", "exact")
                if kind != "exact":
                    if player_config is None or kind not in {"reward_or_gamma", "ppo_changed"}:
                        runner.environment.close()
                        raise PlayerPPOError("branch transfer configuration is invalid")
                    try:
                        runner = _reinitialize_branch_runner(
                            runner,
                            bridge=self,
                            record=record,
                            vector=vector,
                            seed=seed,
                            player_config=player_config,
                            kind=kind,
                        )
                    except Exception:
                        runner.environment.close()
                        raise
        try:
            absolute_unit = self.base_unit + unit
            if pre_commit is None and recovery_provenance is None:
                runner.run_unit(unit_id=f"unit-{absolute_unit}", sequence=absolute_unit)
            else:
                from dinorl_engine.rl.training.config import PPOConfig

                settings = player_config or PlayerTrainingConfig(config.reward_dsl, PPOConfig())
                runner.run_unit(
                    unit_id=f"unit-{absolute_unit}",
                    sequence=absolute_unit,
                    pre_commit=pre_commit,
                    recovery_provenance=recovery_provenance,
                    recovery_settings=(
                        None if recovery_provenance is None else settings.to_mapping()
                    ),
                )
        finally:
            runner.environment.close()

    def _load_self_play_policy(self, config: S6Config, seed: int, unit: int) -> MaskablePPO:
        import random

        import numpy as np
        import torch
        from safetensors.torch import load_file

        from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
        from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
        from dinorl_engine.rl.training.unit import create_maskable_ppo

        # Loading a model can reseed the process. It must not perturb the learner.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                if unit:
                    directory = self.units_path / f"unit-{unit}"
                    record = self.recovery._read_record(directory)
                    if (
                        record is None
                        or record.sequence != unit
                        or record.state.get("run_id") != self.run_id
                        or record.state.get("metadata") != self.metadata
                        or "model.zip" not in record.files
                    ):
                        raise PlayerPPOError("Self-play checkpoint missing or invalid")
                    return MaskablePPO.load(directory / "model.zip", device="cpu")
                environment = DinoRLSingleAgentEnv(seed=seed)
                try:
                    model = create_maskable_ppo(
                        environment, seed=seed, architecture=LocalMLPV2Architecture.COMPACT
                    )
                    model.policy.load_state_dict(
                        load_file(config.starter_directory / "weights.safetensors", device="cpu"),
                        strict=True,
                    )
                    return model
                finally:
                    environment.close()
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)

    def fork_from(
        self,
        parent: "PPORecoveryBridge",
        *,
        parent_unit: int,
        transfer_kind: str = "exact",
        parent_config: PlayerTrainingConfig | None = None,
        child_config: PlayerTrainingConfig | None = None,
        historical: bool = False,
    ) -> None:
        """Clone one billed immutable recovery as an unbilled continuation baseline."""
        if type(parent_unit) is not int or parent_unit <= 0 or parent_unit != self.base_unit:
            raise PlayerPPOError("invalid parent checkpoint")
        if self.run_id == parent.run_id or self.units_path.resolve() == parent.units_path.resolve():
            raise PlayerPPOError("continuation must use a separate run")
        if transfer_kind not in {"exact", "reward_or_gamma", "ppo_changed", "weights_only"}:
            raise PlayerPPOError("invalid branch transfer")
        if parent_config is not None or child_config is not None:
            from dinorl_engine.rl.training.player_config import branch_transfer_kind

            if (
                parent_config is None
                or child_config is None
                or (
                    (
                        "weights_only"
                        if historical
                        else branch_transfer_kind(parent_config, child_config)
                    )
                    != transfer_kind
                )
                or parent.metadata.get("reward_sha256") != parent_config.reward_sha256
                or self.metadata.get("reward_sha256") != child_config.reward_sha256
                or (
                    parent.metadata.get("player_config_sha256") is not None
                    and parent.metadata["player_config_sha256"] != parent_config.sha256
                )
                or (
                    self.metadata.get("player_config_sha256") is not None
                    and self.metadata["player_config_sha256"] != child_config.sha256
                )
            ):
                raise PlayerPPOError("branch transfer does not match its settings")
        if (
            transfer_kind == "exact"
            and self.metadata != parent.metadata
            and (
                parent_config is None
                or child_config is None
                or any(
                    self.metadata.get(key) != parent.metadata.get(key)
                    for key in (
                        "phase",
                        "architecture",
                        "seed",
                        "s6_config_sha256",
                        "starter_weights_sha256",
                        "training_opponents",
                        "reward_sha256",
                    )
                )
            )
        ):
            raise PlayerPPOError("exact continuation requires identical configuration")
        if transfer_kind != "exact" and (
            "player_config_sha256" not in self.metadata
            or any(
                self.metadata.get(key) != parent.metadata.get(key)
                for key in (
                    "phase",
                    "architecture",
                    "seed",
                    "s6_config_sha256",
                    "starter_weights_sha256",
                    "training_opponents",
                )
            )
        ):
            raise PlayerPPOError("branch configuration is incompatible")
        original = parent.recovery._read_record(parent.units_path / f"unit-{parent_unit}")
        if (
            original is None
            or original.sequence != parent_unit
            or original.state.get("run_id") != parent.run_id
            or original.state.get("format") != "dinorl-ppo-unit-recovery-v1"
            or original.state.get("metadata") != parent.metadata
            or (historical and "runtime_provenance" not in original.state)
            or (
                parent.runtime_validator is not None
                and not parent.runtime_validator(original.state)
            )
            or not {"model.zip", "ppo_state.npz"}.issubset(original.files)
            or not parent.ledger.has_debit(run_id=parent.run_id, unit_id=f"unit-{parent_unit}")
        ):
            raise PlayerPPOError("parent checkpoint is invalid or not billed")
        provenance = {
            "run_id": parent.run_id,
            "unit": parent_unit,
            "model_sha256": original.files["model.zip"],
        }
        baseline_path = self.units_path / f"unit-{parent_unit}"
        if baseline_path.exists():
            baseline = self.recovery._read_record(baseline_path)
            if (
                baseline is None
                or baseline.state.get("run_id") != self.run_id
                or baseline.state.get("branch_parent") != provenance
                or baseline.state.get("metadata") != self.metadata
                or (
                    self.runtime_validator is not None
                    and not self.runtime_validator(baseline.state)
                )
                or baseline.state.get("branch_transfer", "exact") != transfer_kind
                or baseline.files.get("model.zip") != original.files["model.zip"]
                or baseline.files.get("ppo_state.npz") != original.files["ppo_state.npz"]
            ):
                raise PlayerPPOError("existing continuation baseline differs")
            return
        if self.recovery.load_latest() is not None:
            raise PlayerPPOError("continuation recovery is not empty")
        state = dict(original.state)
        state["run_id"] = self.run_id
        state["branch_parent"] = provenance
        state["metadata"] = self.metadata
        state.pop("runtime_provenance", None)
        state.pop("player_training_config", None)
        if transfer_kind != "exact":
            state["branch_transfer"] = transfer_kind

        def copy_files(directory: Path) -> tuple[str, ...]:
            for name in ("model.zip", "ppo_state.npz"):
                shutil.copyfile(original.directory / name, directory / name)
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id=f"unit-{parent_unit}", sequence=parent_unit, state=state, write_files=copy_files
        )


def run_real_player_unit(
    scheduler: OrchestrationStore,
    *,
    bridge_for_job: Callable[[str], PPORecoveryBridge],
    config_for_job: Callable[[str], tuple[S6Config, int]],
    player_config_for_job: Callable[[str], PlayerTrainingConfig | None] | None = None,
    runtime_check_for_job: Callable[[str], None] | None = None,
    runtime_provenance_for_job: Callable[[str], Mapping[str, object] | None] | None = None,
) -> str | None:
    """Connect the exclusive scheduler worker to trusted PPO and its unit ledger."""
    bridges: dict[str, PPORecoveryBridge] = {}

    def bridge(job_id: str) -> PPORecoveryBridge:
        if job_id not in bridges:
            candidate = bridge_for_job(job_id)
            status = scheduler.status(job_id)
            if (
                status.get("run_id") != candidate.run_id
                or status.get("reserved_units") != candidate.units
            ):
                raise PlayerPPOError("recovery authority does not match the reserved run")
            bridges[job_id] = candidate
        return bridges[job_id]

    def train(job_id: str, unit: int) -> None:
        config, seed = config_for_job(job_id)
        player_config = None if player_config_for_job is None else player_config_for_job(job_id)
        if runtime_check_for_job is not None:
            runtime_check_for_job(job_id)
            bridge(job_id).train_one(
                unit,
                config=config,
                seed=seed,
                player_config=player_config,
                pre_commit=lambda: runtime_check_for_job(job_id),
                recovery_provenance=(
                    None
                    if runtime_provenance_for_job is None
                    else runtime_provenance_for_job(job_id)
                ),
            )
            return
        if player_config is None:
            bridge(job_id).train_one(unit, config=config, seed=seed)
        else:
            bridge(job_id).train_one(unit, config=config, seed=seed, player_config=player_config)

    return run_player_unit(
        scheduler,
        recovery_sequence=lambda job: bridge(job).sequence(),
        train=train,
        reconcile=lambda job, unit: bridge(job).reconcile(unit),
    )
