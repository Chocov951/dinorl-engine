import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests


def test_player_settings_are_frozen_and_bound_to_idempotency_key(tmp_path: Path) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7))
    args = dict(owner="alice", agent_id="a", seed=20, units=2, key="key", config_sha256="a" * 64)
    request = requests.submit(**args, player_config=settings)
    assert requests.submit(**args, player_config=settings) == request
    with pytest.raises(RequestConflict, match="idempotency"):
        requests.submit(
            **args,
            player_config=PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.8)),
        )
    with sqlite3.connect(db) as connection:
        row = connection.execute(
            "SELECT player_config_sha256,player_config_json FROM player_training_requests "
            "WHERE run_id=?",
            (request["run_id"],),
        ).fetchone()
    assert row[0] == settings.sha256
    import json

    assert PlayerTrainingConfig.from_mapping(json.loads(row[1])) == settings


def test_reward_runtime_failure_settles_budget_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.rewards.runtime import RewardRuntimeError
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.jobs import JobStore
    from dinorl_engine.standalone.training_worker import worker_cycle

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    JobStore(db)
    requests = TrainingRequests(db, daily_limit=2)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="first", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")

    def bad_reward(*args: object, **kwargs: object) -> None:
        raise RewardRuntimeError("REWARD_RUNTIME_DIVISION", "division by zero")

    monkeypatch.setattr(PPORecoveryBridge, "train_one", bad_reward)
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *args, **kwargs: None,
    )
    worker_cycle(requests, scheduler, root=tmp_path / "runs", config=config)
    state = scheduler.status_for_run(str(run["run_id"]))
    assert state["status"] == "failed" and state["failure_code"] == "REWARD_RUNTIME_DIVISION"
    with sqlite3.connect(db) as connection:
        assert connection.execute(
            "SELECT settled_units FROM player_training_requests WHERE run_id=?", (run["run_id"],)
        ).fetchone() == (0,)
    assert (
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=2, key="second", config_sha256=config.sha256
        )["units"]
        == 2
    )


def test_web_budget_waits_for_real_ledger_reconciliation_after_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.training_worker import worker_cycle

    database, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    config_path, root = Path("configs/rl/s6.yaml"), tmp_path / "runs"
    app = create_app(
        database=database,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=root,
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 2},
        headers={"Idempotency-Key": "key"},
    ).json["run_id"]
    requests, scheduler = TrainingRequests(database), OrchestrationStore(scheduler_path)
    config = S6Config.load(config_path)
    trains = []

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        trains.append(unit)

        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(b"trusted-model")
            (directory / "ppo_state.npz").write_bytes(b"trusted-state")
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id=f"unit-{unit}",
            sequence=unit,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
                "runtime_provenance": kwargs["recovery_provenance"],
            },
            write_files=write,
        )

    def fail_reconcile(*_args: object, **_kwargs: object) -> None:
        raise OSError("temporary ledger failure")

    original_reconcile = PPORecoveryBridge.reconcile
    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    monkeypatch.setattr(PPORecoveryBridge, "reconcile", fail_reconcile)
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *a, **k: None,
    )
    for _ in range(3):
        worker_cycle(requests, scheduler, root=root, config=config)
    assert trains == [1]
    assert client.get(f"/api/training/{run}").json["reconciliation_pending"] is True
    assert client.get("/api/training-budget").json["reserved_units"] == 2
    assert client.post(f"/api/training/{run}/cancel").status_code == 200
    assert client.get("/api/training-budget").json["reserved_units"] == 2
    monkeypatch.setattr(PPORecoveryBridge, "reconcile", original_reconcile)
    worker_cycle(requests, scheduler, root=root, config=config)
    state = client.get(f"/api/training/{run}").json
    budget = client.get("/api/training-budget").json
    assert state["status"] == "cancelled" and state["validated_units"] == 1
    assert budget["reserved_units"] == 0 and budget["consumed_units"] == 1
    assert trains == [1]


def test_portable_player_run_resumes_after_relocation_on_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    import shutil

    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.training_worker import worker_cycle

    web, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    root, config_path = tmp_path / "runs", Path("configs/rl/s6.yaml")
    app = create_app(
        database=web,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=root,
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 2},
        headers={"Idempotency-Key": "key"},
    ).json["run_id"]
    requests, scheduler = TrainingRequests(web), OrchestrationStore(scheduler_path)
    trains = []

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        trains.append(unit)

        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(f"model-{unit}".encode())
            (directory / "ppo_state.npz").write_bytes(b"state")
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id=f"unit-{unit}",
            sequence=unit,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
                "runtime_provenance": kwargs["recovery_provenance"],
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *a, **k: None,
    )
    worker_cycle(requests, scheduler, root=root, config=S6Config.load(config_path))
    destination = tmp_path / "restored"
    destination.mkdir()
    restored_web, restored_scheduler = (
        destination / "web.sqlite3",
        destination / "scheduler.sqlite3",
    )
    for source, target in ((web, restored_web), (scheduler_path, restored_scheduler)):
        with sqlite3.connect(source) as source_db, sqlite3.connect(target) as target_db:
            source_db.backup(target_db)
    shutil.copytree(root, destination / "runs")
    relocated_config_path = destination / "s6.yaml"
    original_config = S6Config.load(config_path)
    shutil.copytree(original_config.starter_directory, destination / "starter")
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    configuration["starter_directory"] = str(destination / "starter")
    relocated_config_path.write_text(json.dumps(configuration), encoding="utf-8")
    restored_config = S6Config.load(relocated_config_path)
    assert restored_config.sha256 != S6Config.load(config_path).sha256
    restored_app = create_app(
        database=restored_web,
        training_config=relocated_config_path,
        training_scheduler=restored_scheduler,
        training_root=destination / "runs",
    )
    assert restored_app.test_client().get(f"/api/training/{run}/checkpoints").status_code == 200
    worker_cycle(
        TrainingRequests(restored_web),
        OrchestrationStore(restored_scheduler),
        root=destination / "runs",
        config=restored_config,
    )
    assert trains == [1, 2]
    assert OrchestrationStore(restored_scheduler).status_for_run(run)["validated_units"] == 2
    assert scheduler.status_for_run(run)["validated_units"] == 1
    checkpoints = restored_app.test_client().get(f"/api/training/{run}/checkpoints")
    assert checkpoints.status_code == 200
    restored_checkpoint = next(item for item in checkpoints.json if item["unit"] == 2)
    assert restored_checkpoint["sha256"] == hashlib.sha256(b"model-2").hexdigest()


def test_worker_receives_exact_frozen_player_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
    from dinorl_engine.standalone.training_requests import run_pending_training

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7))
    submitted = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="k",
        config_sha256=config.sha256,
        player_config=settings,
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    received = []
    received_runtime = []

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        received.append(kwargs["player_config"])
        received_runtime.append(kwargs["recovery_provenance"])

        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(b"model")
            (directory / "ppo_state.npz").write_bytes(b"state")
            return "model.zip", "ppo_state.npz"

        absolute_unit = self.base_unit + unit
        self.recovery.commit_json_state(
            unit_id=f"unit-{absolute_unit}",
            sequence=absolute_unit,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
                "runtime_provenance": kwargs["recovery_provenance"],
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    assert run_pending_training(requests, scheduler, root=tmp_path / "runs", config=config)
    assert received == [settings]
    assert received_runtime[0]["format"] == "player-runtime-provenance-v2"
    assert scheduler.status_for_run(str(submitted["run_id"]))["validated_units"] == 1
    from dinorl_engine.rl.orchestration.database import JobStatus

    state = scheduler.status_for_run(str(submitted["run_id"]))
    scheduler.transition(str(state["job_id"]), JobStatus.COMPLETED, "test")
    requests.settle(scheduler, str(submitted["run_id"]))
    from dinorl_engine.rl.orchestration.player_ppo import player_metadata

    parent = PPORecoveryBridge(
        tmp_path / "runs" / str(submitted["run_id"]),
        run_id=str(submitted["run_id"]),
        units=1,
        metadata=player_metadata(config, seed=20, player_config=settings),
    )
    digest = parent.latest().files["model.zip"]
    assert parent.latest().state["runtime_provenance"] == received_runtime[0]
    child = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="child",
        config_sha256=config.sha256,
        player_config=settings,
        parent_run_id=str(submitted["run_id"]),
        parent_unit=1,
        parent_sha256=digest,
    )
    requests.dispatch_one(scheduler)
    assert run_pending_training(requests, scheduler, root=tmp_path / "runs", config=config)
    assert received == [settings, settings]
    assert scheduler.status_for_run(str(child["run_id"]))["validated_units"] == 1


@pytest.mark.parametrize("legacy_parent", [False, True])
@pytest.mark.parametrize("change", ["exact", "ppo_changed", "reward_or_gamma"])
def test_changed_branch_uses_parent_provenance_and_new_transfer_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_parent: bool, change: str
) -> None:
    from dinorl_engine.rl.orchestration.database import JobStatus
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
    from dinorl_engine.standalone.training_requests import run_pending_training

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    old = None if legacy_parent else PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    new = PlayerTrainingConfig(
        REFERENCE_REWARD_SOURCE,
        PPOConfig(gamma=0.7)
        if change == "reward_or_gamma"
        else PPOConfig(learning_rate=0.001)
        if change == "ppo_changed"
        else PPOConfig(),
    )
    parent = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="parent",
        config_sha256=config.sha256,
        player_config=old,
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    job = scheduler.claim_next()
    root = tmp_path / "runs"
    bridge = PPORecoveryBridge(
        root / str(parent["run_id"]),
        run_id=str(parent["run_id"]),
        units=1,
        metadata=player_metadata(config, seed=20, player_config=old),
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"model")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    record = bridge.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": bridge.run_id,
            "metadata": bridge.metadata,
        },
        write_files=write,
    )
    bridge.reconcile(1)
    scheduler.complete_unit(job, "unit-1")
    scheduler.transition(job, JobStatus.COMPLETED, "test")
    requests.settle(scheduler, bridge.run_id)
    child = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="child",
        config_sha256=config.sha256,
        parent_run_id=bridge.run_id,
        parent_unit=1,
        parent_sha256=record.files["model.zip"],
        player_config=new,
    )
    requests.dispatch_one(scheduler)
    calls = []

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        baseline = self.latest()
        assert baseline is not None
        calls.append((baseline.state.get("branch_transfer", "exact"), kwargs["player_config"]))
        self.recovery.commit_json_state(
            unit_id="unit-2",
            sequence=2,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    assert run_pending_training(requests, scheduler, root=root, config=config)
    assert calls == [(change, new)]
    assert scheduler.status_for_run(str(child["run_id"]))["validated_units"] == 1
    assert bridge.latest() == record


def test_worker_rejects_a_different_quota_timezone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC

    monkeypatch.setattr("dinorl_engine.standalone.training_requests.ZoneInfo", lambda _: UTC)
    path = tmp_path / "web.sqlite3"
    TrainingRequests(path, timezone="Europe/Paris")
    TrainingRequests(path, timezone="Europe/Paris")
    with pytest.raises(RequestConflict, match="timezone"):
        TrainingRequests(path, timezone="UTC")


def test_legacy_requests_get_timezone_without_losing_budget(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(path, daily_limit=1)
    requests.submit(owner="alice", agent_id="a", seed=20, units=1, key="k", config_sha256="a" * 64)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE player_training_settings")
    migrated = TrainingRequests(path, daily_limit=1)
    with pytest.raises(RequestConflict, match="budget"):
        migrated.submit(
            owner="alice", agent_id="a", seed=20, units=1, key="other", config_sha256="a" * 64
        )


def test_continuation_is_owner_bound_budgeted_and_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db, daily_limit=10)
    parent = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="parent", config_sha256="a" * 64
    )
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE player_training_requests SET settled_units=2 WHERE run_id=?",
            (parent["run_id"],),
        )
    args = dict(
        owner="alice",
        agent_id="a",
        seed=20,
        units=2,
        key="child",
        config_sha256="a" * 64,
        parent_run_id=parent["run_id"],
        parent_unit=2,
        parent_sha256="b" * 64,
    )
    child = requests.submit(**args)
    assert requests.submit(**args) == child
    with pytest.raises(RequestConflict):
        requests.submit(**{**args, "parent_sha256": "c" * 64})
    with pytest.raises(RequestConflict):
        requests.submit(**{**args, "key": "other", "owner": "bob"})


def test_continuation_worker_copies_checkpoint_and_bills_only_new_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import run_pending_training

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    requests = TrainingRequests(db, daily_limit=10)
    parent = requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="parent", config_sha256=config.sha256
    )
    parent_id = str(parent["run_id"])
    root = tmp_path / "runs"
    original = PPORecoveryBridge(
        root / parent_id, run_id=parent_id, units=1, metadata=player_metadata(config, seed=20)
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted-model")
        (directory / "ppo_state.npz").write_bytes(b"trusted-state")
        return "model.zip", "ppo_state.npz"

    record = original.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": parent_id,
            "metadata": player_metadata(config, seed=20),
        },
        write_files=write,
    )
    original.reconcile(1)
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE player_training_requests SET settled_units=1 WHERE run_id=?", (parent_id,)
        )
    child = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="child",
        config_sha256=config.sha256,
        parent_run_id=parent_id,
        parent_unit=1,
        parent_sha256=record.files["model.zip"],
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE player_training_requests SET status='dispatched' WHERE run_id=?", (parent_id,)
        )
    requests.dispatch_one(scheduler)

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        assert unit == 1 and self.sequence() == 0
        self.recovery.commit_json_state(
            unit_id="unit-2",
            sequence=2,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    assert run_pending_training(requests, scheduler, root=root, config=config) is not None
    assert scheduler.status_for_run(str(child["run_id"]))["validated_units"] == 1
    ledger = PPORecoveryBridge(
        root / str(child["run_id"]),
        run_id=str(child["run_id"]),
        units=1,
        metadata=player_metadata(config, seed=20),
        base_unit=1,
    )
    assert ledger.ledger.debited_units(str(child["run_id"])) == 1
    assert original.ledger.debited_units(parent_id) == 1


def test_configuration_hash_is_immutable_at_submission(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="key", config_sha256="a" * 64
    )
    with pytest.raises(RequestConflict):
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=1, key="key", config_sha256="b" * 64
        )


def test_worker_rejects_configuration_changed_since_submission(tmp_path: Path) -> None:
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import run_pending_training

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="key", config_sha256="a" * 64
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    with pytest.raises(RequestConflict):
        run_pending_training(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=S6Config.load(Path("configs/rl/s6.yaml")),
        )
    assert not (tmp_path / "runs").exists()


def test_cancelled_run_refunds_unused_budget_once(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db, daily_limit=2)
    first = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="first", config_sha256="a" * 64
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    job = scheduler.status_for_run(str(first["run_id"]))["job_id"]
    scheduler.cancel(str(job))
    assert requests.settle(scheduler, str(first["run_id"])) == 0
    assert requests.settle(scheduler, str(first["run_id"])) == 0
    assert (
        requests.submit(
            owner="alice", agent_id="a", seed=21, units=2, key="second", config_sha256="a" * 64
        )["units"]
        == 2
    )


def test_running_run_cannot_release_its_reservation(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db, daily_limit=2)
    first = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="first", config_sha256="a" * 64
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    with pytest.raises(RequestConflict, match="not settled"):
        requests.settle(scheduler, str(first["run_id"]))
    with pytest.raises(RequestConflict, match="budget"):
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=1, key="second", config_sha256="a" * 64
        )


def test_worker_cycle_dispatches_and_settles_cancelled_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.standalone.training_worker import worker_cycle

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db, daily_limit=2)
    first = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="first", config_sha256="a" * 64
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.run_pending_training",
        lambda *args, **kwargs: None,
    )
    worker_cycle(requests, scheduler, root=tmp_path / "runs", config=object())
    job = scheduler.status_for_run(str(first["run_id"]))["job_id"]
    scheduler.cancel(str(job))
    worker_cycle(requests, scheduler, root=tmp_path / "runs", config=object())
    assert (
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=2, key="second", config_sha256="a" * 64
        )["units"]
        == 2
    )


def test_due_checkpoint_evaluation_precedes_the_next_training_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.jobs import JobStore
    from dinorl_engine.standalone.training_worker import worker_cycle

    path = tmp_path / "web.sqlite3"
    requests = TrainingRequests(path)
    JobStore(path)
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    calls = []
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *args, **kwargs: calls.append("evaluation") or "run-a",
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.run_pending_training",
        lambda *args, **kwargs: pytest.fail("must wait for checkpoint evaluation"),
    )
    result = worker_cycle(
        requests,
        scheduler,
        root=tmp_path / "runs",
        config=S6Config.load(Path("configs/rl/s6.yaml")),
    )
    assert result["checkpoint_evaluation"] == "run-a"
    assert calls == ["evaluation"]


def test_submission_is_owned_idempotent_and_budgeted(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db, daily_limit=2)
    first = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="key", config_sha256="a" * 64
    )
    assert (
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=2, key="key", config_sha256="a" * 64
        )
        == first
    )
    with pytest.raises(RequestConflict):
        requests.submit(
            owner="bob", agent_id="a", seed=20, units=1, key="other", config_sha256="a" * 64
        )
    with pytest.raises(RequestConflict):
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=1, key="other", config_sha256="a" * 64
        )


def test_dispatch_retries_idempotently_after_scheduler_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    request = requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="key", config_sha256="a" * 64
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    real_mark = requests._mark_dispatched
    monkeypatch.setattr(
        requests, "_mark_dispatched", lambda *_: (_ for _ in ()).throw(OSError("crash"))
    )
    with pytest.raises(OSError):
        requests.dispatch_one(scheduler)
    monkeypatch.setattr(requests, "_mark_dispatched", real_mark)
    assert requests.dispatch_one(scheduler) == request["run_id"]
    with sqlite3.connect(scheduler.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM jobs").fetchone() == (1,)
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone() == (1,)


def test_worker_uses_frozen_request_for_reconciliation(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import run_pending_training

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(db)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    request = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="key", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    root = tmp_path / "trusted-runs"
    bridge = PPORecoveryBridge(
        root / str(request["run_id"]),
        run_id=str(request["run_id"]),
        units=2,
        metadata=player_metadata(config, seed=20),
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted")
        (directory / "ppo_state.npz").write_bytes(b"trusted")
        return "model.zip", "ppo_state.npz"

    bridge.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": request["run_id"],
            "metadata": player_metadata(config, seed=20),
        },
        write_files=write,
    )
    assert run_pending_training(requests, scheduler, root=root, config=config) is not None
    assert scheduler.status_for_run(str(request["run_id"]))["validated_units"] == 1
    assert bridge.ledger.debited_units(str(request["run_id"])) == 1


def test_cancel_before_dispatch_releases_budget_and_prevents_late_dispatch(tmp_path: Path) -> None:
    import sqlite3

    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.training_requests import TrainingRequests

    path, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=scheduler_path,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "first"},
    ).json["run_id"]
    response = client.post(f"/api/training/{run}/cancel")
    assert response.status_code == 200 and response.json["status"] == "cancelled"
    assert client.get("/api/training-budget").json["remaining_units"] == 100
    assert client.get(f"/api/training/{run}").json["status"] == "cancelled"
    retry = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "first"},
    )
    assert retry.json["run_id"] == run and retry.json["status"] == "cancelled"
    assert TrainingRequests(path).dispatch_one(OrchestrationStore(scheduler_path)) is None
    with sqlite3.connect(scheduler_path) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_cancel_after_interrupted_dispatch_cancels_orphan_job_and_refunds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    requests = TrainingRequests(path)
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    run = str(
        requests.submit(
            owner="alice", agent_id="agent", seed=20, units=5, key="key", config_sha256="a" * 64
        )["run_id"]
    )
    original = requests._mark_dispatched
    monkeypatch.setattr(
        requests, "_mark_dispatched", lambda *_: (_ for _ in ()).throw(OSError("crash"))
    )
    with pytest.raises(OSError):
        requests.dispatch_one(scheduler)
    monkeypatch.setattr(requests, "_mark_dispatched", original)
    assert scheduler.status_for_run(run)["status"] == "queued"
    assert requests.cancel_before_dispatch(scheduler, owner="alice", run_id=run) == "cancelled"
    assert scheduler.status_for_run(run)["status"] == "cancelled"
    assert requests.budget(owner="alice")["remaining_units"] == 100
    assert requests.dispatch_one(scheduler) is None


def test_cancellation_serializes_with_inflight_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from dinorl_engine.standalone import create_app

    path, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=scheduler_path,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "first"},
    ).json["run_id"]
    requests, scheduler = TrainingRequests(path), OrchestrationStore(scheduler_path)
    created, release = Event(), Event()
    original = scheduler.submit_training

    def submit_then_pause(**kwargs: object) -> str:
        job = original(**kwargs)  # type: ignore[arg-type]
        created.set()
        assert release.wait(5)
        return job

    monkeypatch.setattr(scheduler, "submit_training", submit_then_pause)

    def cancel() -> object:
        return app.test_client().post(f"/api/training/{run}/cancel")

    with ThreadPoolExecutor(max_workers=2) as executor:
        dispatch = executor.submit(requests.dispatch_one, scheduler)
        assert created.wait(5)
        cancellation = executor.submit(cancel)
        release.set()
        assert dispatch.result(timeout=10) == run
        response = cancellation.result(timeout=10)
    assert response.status_code == 200 and response.json["status"] == "cancelled"  # type: ignore[attr-defined]
    assert scheduler.status_for_run(run)["status"] == "cancelled"
    assert requests.budget(owner="local")["remaining_units"] == 100
