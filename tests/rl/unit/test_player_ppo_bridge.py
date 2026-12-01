from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.player_ppo import PlayerPPOError, PPORecoveryBridge
from dinorl_engine.rl.training.runner import AtomicRecoveryStore


def test_player_specific_settings_bind_provenance_and_reach_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7))
    metadata = player_metadata(config, seed=20, player_config=settings)
    bridge = PPORecoveryBridge(tmp_path, run_id="run-a", units=1, metadata=metadata)
    calls: list[object] = []

    class Environment:
        def close(self) -> None:
            calls.append("closed")

    env = Environment()

    def starter(*args: object, **kwargs: object) -> tuple[object, Environment, object]:
        calls.append(kwargs["player_config"])
        return object(), env, object()

    class Runner:
        def __init__(self, **kwargs: object) -> None:
            self.environment = env

        def run_unit(self, *, unit_id: str, sequence: int) -> None:
            calls.append((unit_id, sequence))

    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo._player_starter_model", starter)
    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo.AtomicPPOUnitRunner", Runner)
    bridge.train_one(1, config=config, seed=20, player_config=settings)
    assert calls == [settings, ("unit-1", 1), "closed"]
    assert metadata["player_config_sha256"] == settings.sha256
    assert metadata["reward_sha256"] == settings.reward_sha256


def test_bridge_passes_frozen_player_settings_to_checkpoint_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7))
    bridge = PPORecoveryBridge(
        tmp_path,
        run_id="run-a",
        units=1,
        metadata=player_metadata(config, seed=20, player_config=settings),
    )
    calls = []

    class Environment:
        def close(self) -> None:
            pass

    class Runner:
        def __init__(self, **kwargs: object) -> None:
            self.environment = kwargs["environment"]

        def run_unit(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(
        "dinorl_engine.rl.orchestration.player_ppo._player_starter_model",
        lambda *a, **k: (object(), Environment(), object()),
    )
    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo.AtomicPPOUnitRunner", Runner)
    bridge.train_one(
        1, config=config, seed=20, player_config=settings, recovery_provenance={"format": "test"}
    )
    assert calls[0]["recovery_settings"] == settings.to_mapping()


def test_committed_recovery_is_billed_once(tmp_path: Path) -> None:
    bridge = PPORecoveryBridge(tmp_path, run_id="run-a", units=2, metadata={"seed": 20})
    store = AtomicRecoveryStore(tmp_path / "recovery")

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted")
        (directory / "ppo_state.npz").write_bytes(b"trusted-state")
        return "model.zip", "ppo_state.npz"

    store.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "run-a",
            "metadata": {"seed": 20},
        },
        write_files=write,
    )
    assert bridge.sequence() == 1
    bridge.reconcile(1)
    bridge.reconcile(1)
    assert bridge.ledger.debited_units("run-a") == 1


def test_refuses_wrong_recovery_provenance(tmp_path: Path) -> None:
    bridge = PPORecoveryBridge(tmp_path, run_id="run-a", units=2, metadata={"seed": 20})
    AtomicRecoveryStore(tmp_path / "recovery").commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "other",
            "metadata": {"seed": 20},
        },
    )
    with pytest.raises(PlayerPPOError):
        bridge.sequence()


def test_refuses_checkpoint_when_embedded_runtime_differs(tmp_path: Path) -> None:
    bridge = PPORecoveryBridge(
        tmp_path,
        run_id="run-a",
        units=1,
        metadata={"seed": 20},
        runtime_validator=lambda state: state.get("runtime_provenance") == {"expected": True},
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"model")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    bridge.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "run-a",
            "metadata": {"seed": 20},
            "runtime_provenance": {"expected": False},
        },
        write_files=write,
    )
    with pytest.raises(PlayerPPOError, match="provenance"):
        bridge.sequence()


def test_corrupted_newer_recovery_does_not_fall_back(tmp_path: Path) -> None:
    bridge = PPORecoveryBridge(tmp_path, run_id="run-a", units=2, metadata={"seed": 20})
    (tmp_path / "recovery" / "units" / "unit-2").mkdir()
    with pytest.raises(PlayerPPOError, match="corrupt"):
        bridge.sequence()


def test_branch_from_checkpoint_keeps_parent_untouched_and_does_not_charge_it(
    tmp_path: Path,
) -> None:
    metadata = {"seed": 20}
    parent = PPORecoveryBridge(tmp_path / "parent", run_id="run-parent", units=2, metadata=metadata)

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted-model")
        (directory / "ppo_state.npz").write_bytes(b"trusted-state")
        return "model.zip", "ppo_state.npz"

    original = parent.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "run-parent",
            "metadata": metadata,
            "process_rng": {"sentinel": 1},
        },
        write_files=write,
    )
    parent.reconcile(1)
    child = PPORecoveryBridge(
        tmp_path / "child", run_id="run-child", units=3, metadata=metadata, base_unit=1
    )
    child.fork_from(parent, parent_unit=1)
    child.fork_from(parent, parent_unit=1)
    assert child.sequence() == 0
    assert child.ledger.debited_units("run-child") == 0
    assert parent.latest() == original
    clone = child.latest()
    assert clone is not None and clone.state["run_id"] == "run-child"
    assert clone.state["process_rng"] == original.state["process_rng"]
    assert clone.files["model.zip"] == original.files["model.zip"]


def test_branch_rejects_an_unbilled_checkpoint(tmp_path: Path) -> None:
    parent = PPORecoveryBridge(tmp_path / "parent", run_id="parent", units=1, metadata={})
    child = PPORecoveryBridge(tmp_path / "child", run_id="child", units=1, metadata={}, base_unit=1)

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"model")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    parent.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={"format": "dinorl-ppo-unit-recovery-v1", "run_id": "parent", "metadata": {}},
        write_files=write,
    )
    with pytest.raises(PlayerPPOError, match="not billed"):
        child.fork_from(parent, parent_unit=1)
    assert child.ledger.debited_units("child") == 0


def test_changed_branch_preserves_parent_bytes_and_records_transfer_kind(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    old = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    new = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.8))
    parent = PPORecoveryBridge(
        tmp_path / "parent",
        run_id="parent",
        units=1,
        metadata=player_metadata(config, seed=20, player_config=old),
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"model")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    record = parent.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "parent",
            "metadata": parent.metadata,
        },
        write_files=write,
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
    child.fork_from(parent, parent_unit=1, transfer_kind="reward_or_gamma")
    baseline = child.latest()
    assert baseline is not None and baseline.state["branch_transfer"] == "reward_or_gamma"
    assert parent.latest() == record
    assert child.ledger.debited_units("child") == 0


def test_changed_branch_reinitializes_before_training_its_first_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    old = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    new = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.8))
    parent = PPORecoveryBridge(
        tmp_path / "parent",
        run_id="parent",
        units=1,
        metadata=player_metadata(config, seed=20, player_config=old),
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"model")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    parent.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "parent",
            "metadata": parent.metadata,
        },
        write_files=write,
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
    calls: list[object] = []

    class Environment:
        def close(self) -> None:
            calls.append("closed")

    class Runner:
        environment = Environment()

        @classmethod
        def restore_latest(cls, **kwargs: object) -> tuple[object, object, object]:
            calls.append(("restore", kwargs["reconcile_debit"]))
            return cls(), object(), child.latest()

        def run_unit(self, *, unit_id: str, sequence: int) -> None:
            calls.append((unit_id, sequence))

    def reinitialize(runner: object, **kwargs: object) -> object:
        calls.append(("reinitialize", kwargs["player_config"], kwargs["kind"]))
        return runner

    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo.AtomicPPOUnitRunner", Runner)
    monkeypatch.setattr(
        "dinorl_engine.rl.orchestration.player_ppo._reinitialize_branch_runner", reinitialize
    )
    child.train_one(1, config=config, seed=20, player_config=new)
    assert calls == [
        ("restore", False),
        ("reinitialize", new, "reward_or_gamma"),
        ("unit-2", 2),
        "closed",
    ]


def test_training_wires_ppo_runner_and_closes_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata
    from dinorl_engine.rl.s6_config import S6Config

    config = S6Config.load(Path("configs/rl/s6.yaml"))
    metadata = player_metadata(config, seed=20)
    bridge = PPORecoveryBridge(tmp_path, run_id="run-a", units=2, metadata=metadata)
    calls: list[object] = []

    class Environment:
        def close(self) -> None:
            calls.append("closed")

    env = Environment()

    def starter(*args: object, **kwargs: object) -> tuple[object, Environment, object]:
        return object(), env, object()

    class Runner:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs["run_id"])
            self.environment = env

        def run_unit(self, *, unit_id: str, sequence: int) -> None:
            calls.append((unit_id, sequence))

    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo._starter_model", starter)
    monkeypatch.setattr("dinorl_engine.rl.orchestration.player_ppo.AtomicPPOUnitRunner", Runner)
    bridge.train_one(1, config=config, seed=20)
    assert calls == ["run-a", ("unit-1", 1), "closed"]


def test_worker_reconciles_real_checkpoint_and_ledger_without_retraining(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import run_real_player_unit

    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = scheduler.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    bridge = PPORecoveryBridge(tmp_path / "run", run_id="run-a", units=2, metadata={"seed": 20})

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted")
        (directory / "ppo_state.npz").write_bytes(b"trusted-state")
        return "model.zip", "ppo_state.npz"

    bridge.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": "run-a",
            "metadata": {"seed": 20},
        },
        write_files=write,
    )
    assert (
        run_real_player_unit(
            scheduler,
            bridge_for_job=lambda _: bridge,
            config_for_job=lambda _: pytest.fail("should not train"),
        )
        == job
    )
    assert bridge.ledger.debited_units("run-a") == 1
    assert scheduler.status(job)["validated_units"] == 1
