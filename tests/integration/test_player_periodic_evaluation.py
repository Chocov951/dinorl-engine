"""Durable checkpoint evaluation state with no actual matches or training."""

import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.standalone.checkpoint_evaluations import (
    CheckpointEvaluationConflict,
    begin_checkpoint_evaluation,
    finish_checkpoint_evaluation,
    list_checkpoint_evaluations,
    process_checkpoint_evaluation,
)
from dinorl_engine.standalone.training_requests import TrainingRequests


def test_checkpoint_evaluation_is_idempotent_and_preserves_the_record(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    TrainingRequests(path)
    assert (
        begin_checkpoint_evaluation(path, run_id="run-a", unit=5, checkpoint_sha256="a" * 64)
        == "pending"
    )
    assert (
        begin_checkpoint_evaluation(path, run_id="run-a", unit=5, checkpoint_sha256="a" * 64)
        == "pending"
    )
    report = {
        "scores": {
            "random-legal-v1": 0.9,
            "aggressive-v1": 0.6,
            "prudent-v1": 0.6,
            "opportunist-v1": 0.6,
        }
    }
    finish_checkpoint_evaluation(
        path, run_id="run-a", unit=5, checkpoint_sha256="a" * 64, evaluation=report
    )
    finish_checkpoint_evaluation(
        path, run_id="run-a", unit=5, checkpoint_sha256="a" * 64, evaluation=report
    )
    assert list_checkpoint_evaluations(path, run_id="run-a")[0]["status"] == "completed"
    with pytest.raises(CheckpointEvaluationConflict):
        begin_checkpoint_evaluation(path, run_id="run-a", unit=5, checkpoint_sha256="b" * 64)
    with pytest.raises(CheckpointEvaluationConflict):
        finish_checkpoint_evaluation(
            path, run_id="run-a", unit=5, checkpoint_sha256="a" * 64, evaluation={"scores": {}}
        )
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM player_checkpoint_evaluations"
        ).fetchone() == (1,)


def test_legacy_diagnostic_table_migrates_without_losing_completed_result(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE player_checkpoint_evaluations (run_id TEXT NOT NULL, "
            "unit INTEGER NOT NULL, checkpoint_sha256 TEXT NOT NULL, status TEXT NOT NULL, "
            "report_json TEXT, PRIMARY KEY(run_id,unit))"
        )
        db.execute(
            "INSERT INTO player_checkpoint_evaluations VALUES ('run-a',0,?,'completed',?)",
            ("a" * 64, '{"scores":{}}'),
        )
    TrainingRequests(path)
    row = list_checkpoint_evaluations(path, run_id="run-a")[0]
    assert row["status"] == "completed" and row["attempts"] == 0
    assert row["evaluation"] == {"scores": {}}


def test_initial_evaluation_retries_without_consuming_budget(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests = TrainingRequests(path)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=2, key="k", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    calls = []

    def interrupted(*args: object, **kwargs: object) -> object:
        calls.append("interrupted")
        raise SystemExit("test interruption")

    def succeed(*args: object, **kwargs: object) -> dict[str, object]:
        calls.append("completed")
        return {
            "scores": {
                "random-legal-v1": 0.5,
                "aggressive-v1": 0.5,
                "prudent-v1": 0.5,
                "opportunist-v1": 0.5,
            }
        }

    with pytest.raises(SystemExit):
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=interrupted,
            evaluate_checkpoint=lambda *_: pytest.fail("not a checkpoint"),
        )
    assert list_checkpoint_evaluations(path, run_id=str(run["run_id"]))[0]["status"] == "pending"
    assert scheduler.status_for_run(str(run["run_id"]))["validated_units"] == 0
    assert (
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=succeed,
            evaluate_checkpoint=lambda *_: pytest.fail("not a checkpoint"),
        )
        == run["run_id"]
    )
    assert calls == ["interrupted", "completed"]
    assert list_checkpoint_evaluations(path, run_id=str(run["run_id"]))[0]["status"] == "completed"


def test_changed_runtime_stops_new_run_without_evaluation_or_debit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a','alice')")
    requests = TrainingRequests(path)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run = str(
        requests.submit(
            owner="alice", agent_id="a", seed=20, units=5, key="key", config_sha256=config.sha256
        )["run_id"]
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    monkeypatch.setattr(
        "dinorl_engine.rl.training.provenance.capture_runtime_provenance",
        lambda: {"format": "changed"},
    )
    assert (
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=lambda *args: pytest.fail("unexpected evaluation"),
            evaluate_checkpoint=lambda *args: pytest.fail("unexpected evaluation"),
        )
        == run
    )
    status = scheduler.status_for_run(run)
    assert status["status"] == "failed" and status["failure_code"] == "PROVENANCE_INVALID"
    assert status["validated_units"] == 0 and status["released_units"] == 5


def test_failed_diagnostic_stops_retrying_after_three_attempts_without_debit(
    tmp_path: Path,
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests, config = TrainingRequests(path), S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="k", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)

    def fails(*args: object, **kwargs: object) -> object:
        raise OSError("test diagnostic failure")

    for attempt in range(1, 4):
        assert (
            process_checkpoint_evaluation(
                requests,
                scheduler,
                root=tmp_path / "runs",
                config=config,
                evaluate_initial=fails,
                evaluate_checkpoint=lambda *_: pytest.fail("unexpected checkpoint"),
            )
            == run["run_id"]
        )
        result = list_checkpoint_evaluations(path, run_id=str(run["run_id"]))[0]
        assert result["attempts"] == attempt
        assert result["status"] == ("failed" if attempt == 3 else "pending")
    assert (
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=fails,
            evaluate_checkpoint=lambda *_: pytest.fail("unexpected checkpoint"),
        )
        is None
    )
    assert scheduler.status_for_run(str(run["run_id"]))["validated_units"] == 0


def test_checkpoint_diagnostics_are_visible_only_to_the_owner(tmp_path: Path) -> None:
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.accounts import create_account

    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
    )
    create_account(path, "alice", "un-mot-de-passe-solide")
    create_account(path, "bob", "un-mot-de-passe-solide")
    alice = app.test_client()
    token = alice.post(
        "/login", json={"username": "alice", "password": "un-mot-de-passe-solide"}
    ).json["csrf"]
    headers = {"X-CSRF-Token": token, "Idempotency-Key": "train"}
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers=headers).json
    run = alice.post(
        f"/api/agents/{agent['id']}/training", json={"seed": 20, "units": 1}, headers=headers
    ).json["run_id"]
    begin_checkpoint_evaluation(path, run_id=run, unit=0, checkpoint_sha256="a" * 64)
    assert alice.get(f"/api/training/{run}/checkpoint-evaluations").json[0]["status"] == "pending"
    bob = app.test_client()
    bob.post("/login", json={"username": "bob", "password": "un-mot-de-passe-solide"})
    assert bob.get(f"/api/training/{run}/checkpoint-evaluations").status_code == 404


def test_worker_evaluates_initial_and_final_once_then_completes_without_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.jobs import JobStore
    from dinorl_engine.standalone.training_worker import worker_cycle

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    JobStore(path)
    requests, config = TrainingRequests(path), S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="k", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    calls = []
    score = {
        "scores": {
            "random-legal-v1": 0.5,
            "aggressive-v1": 0.5,
            "prudent-v1": 0.5,
            "opportunist-v1": 0.5,
        }
    }
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker._evaluate_initial_checkpoint",
        lambda *args, **kwargs: calls.append("initial") or score,
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker._evaluate_checkpoint",
        lambda *args, **kwargs: calls.append("checkpoint") or score,
    )

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(b"model")
            (directory / "ppo_state.npz").write_bytes(b"state")
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id="unit-1",
            sequence=1,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    root = tmp_path / "runs"
    for _ in range(4):
        worker_cycle(requests, scheduler, root=root, config=config)
    assert calls == ["initial", "checkpoint"]
    assert scheduler.status_for_run(str(run["run_id"]))["status"] == "completed"
    assert [
        row["unit"] for row in list_checkpoint_evaluations(path, run_id=str(run["run_id"]))
    ] == [0, 1]


def test_fifth_checkpoint_is_verified_and_evaluated_without_new_debit(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests, config = TrainingRequests(path), S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=6, key="k", config_sha256=config.sha256
    )
    run_id = str(run["run_id"])
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    score = {
        "scores": {
            "random-legal-v1": 0.5,
            "aggressive-v1": 0.5,
            "prudent-v1": 0.5,
            "opportunist-v1": 0.5,
        }
    }
    begin_checkpoint_evaluation(
        path, run_id=run_id, unit=0, checkpoint_sha256=config.starter_weights_sha256
    )
    finish_checkpoint_evaluation(
        path,
        run_id=run_id,
        unit=0,
        checkpoint_sha256=config.starter_weights_sha256,
        evaluation=score,
    )
    root = tmp_path / "runs"
    bridge = PPORecoveryBridge(
        root / run_id, run_id=run_id, units=6, metadata=player_metadata(config, seed=20)
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted")
        (directory / "ppo_state.npz").write_bytes(b"state")
        return "model.zip", "ppo_state.npz"

    record = bridge.recovery.commit_json_state(
        unit_id="unit-5",
        sequence=5,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": run_id,
            "metadata": bridge.metadata,
        },
        write_files=write,
    )
    bridge.reconcile(5)
    with sqlite3.connect(scheduler.database_path) as db:
        db.execute("UPDATE runs SET validated_units=5 WHERE run_id=?", (run_id,))
    calls = []

    def evaluate(checkpoint: Path, seed: int) -> dict[str, object]:
        calls.append((checkpoint, seed))
        return score

    assert (
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate_initial=lambda *_: pytest.fail("already evaluated"),
            evaluate_checkpoint=evaluate,
        )
        == run_id
    )
    assert calls == [(record.directory / "model.zip", config.evaluation_seed)]
    assert bridge.ledger.debited_units(run_id) == 1
    rows = list_checkpoint_evaluations(path, run_id=run_id)
    assert rows[-1]["unit"] == 5 and rows[-1]["status"] == "completed"
    assert rows[-1]["checkpoint_sha256"] == record.files["model.zip"]


def test_changed_runtime_defers_failure_until_committed_unit_is_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a','alice')")
    requests = TrainingRequests(path)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=5, key="key", config_sha256=config.sha256
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    monkeypatch.setattr(
        "dinorl_engine.rl.training.provenance.capture_runtime_provenance",
        lambda: {"format": "changed"},
    )
    monkeypatch.setattr(PPORecoveryBridge, "sequence", lambda self: 1)
    assert (
        process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=lambda *_: pytest.fail("must not evaluate"),
            evaluate_checkpoint=lambda *_: pytest.fail("must not evaluate"),
        )
        is None
    )
    assert scheduler.status_for_run(str(run["run_id"]))["status"] == "queued"


def test_final_diagnostic_failure_recovers_after_interruption_without_refund(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.s6_config import S6Config

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    requests, config = TrainingRequests(path), S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="a", seed=20, units=1, key="k", config_sha256=config.sha256
    )
    run_id = str(run["run_id"])
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    score = {
        "scores": {
            "random-legal-v1": 0.5,
            "aggressive-v1": 0.5,
            "prudent-v1": 0.5,
            "opportunist-v1": 0.5,
        }
    }
    begin_checkpoint_evaluation(
        path, run_id=run_id, unit=0, checkpoint_sha256=config.starter_weights_sha256
    )
    finish_checkpoint_evaluation(
        path,
        run_id=run_id,
        unit=0,
        checkpoint_sha256=config.starter_weights_sha256,
        evaluation=score,
    )
    job = scheduler.claim_next()
    assert job is not None
    bridge = PPORecoveryBridge(
        tmp_path / "runs" / run_id,
        run_id=run_id,
        units=1,
        metadata=player_metadata(config, seed=20),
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
            "run_id": run_id,
            "metadata": bridge.metadata,
        },
        write_files=write,
    )
    bridge.reconcile(1)
    scheduler.complete_unit(job, "unit-1")

    def fails(*args: object) -> object:
        raise OSError("test diagnostic failure")

    def process() -> str | None:
        return process_checkpoint_evaluation(
            requests,
            scheduler,
            root=tmp_path / "runs",
            config=config,
            evaluate_initial=lambda *_: pytest.fail("already evaluated"),
            evaluate_checkpoint=fails,
        )

    assert process() == run_id
    assert process() == run_id
    real_failure = scheduler.evaluation_failure
    monkeypatch.setattr(
        scheduler, "evaluation_failure", lambda _: (_ for _ in ()).throw(SystemExit("crash"))
    )
    with pytest.raises(SystemExit):
        process()
    assert list_checkpoint_evaluations(path, run_id=run_id)[-1]["status"] == "failed"
    assert scheduler.status(job)["status"] == "evaluating"
    monkeypatch.setattr(scheduler, "evaluation_failure", real_failure)
    assert process() == run_id
    status = scheduler.status(job)
    assert status["status"] == "failed" and status["failure_code"] == "EVALUATION_FAILED"
    assert status["validated_units"] == 1 and status["released_units"] == 0
    assert bridge.ledger.debited_units(run_id) == 1
