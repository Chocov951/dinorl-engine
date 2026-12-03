from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account


def test_agent_rename_is_private_and_requires_csrf(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    app = create_app(database=path, beta=True, secret_key="s" * 64)
    for name in ("alice", "bob"):
        create_account(path, name, "mot-de-passe-solide")
    alice, bob = app.test_client(), app.test_client()
    alice_token = alice.post(
        "/login", json={"username": "alice", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    bob_token = bob.post(
        "/login", json={"username": "bob", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    agent = alice.post(
        "/api/agents", json={"name": "Ancien"}, headers={"X-CSRF-Token": alice_token}
    ).json
    endpoint = f"/api/agents/{agent['id']}/name"
    assert alice.post(endpoint, json={"name": "Nouveau"}).status_code == 403
    assert (
        bob.post(endpoint, json={"name": "Vol"}, headers={"X-CSRF-Token": bob_token}).status_code
        == 404
    )
    assert (
        alice.post(
            endpoint, json={"name": "   "}, headers={"X-CSRF-Token": alice_token}
        ).status_code
        == 400
    )
    assert (
        alice.post(
            endpoint, json={"name": " Nouveau "}, headers={"X-CSRF-Token": alice_token}
        ).status_code
        == 200
    )
    assert alice.get(f"/api/agents/{agent['id']}").json["name"] == "Nouveau"


def test_training_budget_exposes_reservations_and_consumed_units(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    assert 'id="training-budget"' in client.get("/").get_data(as_text=True)
    assert client.get("/api/training-budget").json["remaining_units"] == 100
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "test"},
    ).json["run_id"]
    budget = client.get("/api/training-budget").json
    assert (budget["reserved_units"], budget["consumed_units"], budget["remaining_units"]) == (
        5,
        0,
        95,
    )
    with sqlite3.connect(path) as db:
        db.execute("UPDATE player_training_requests SET settled_units=2 WHERE run_id=?", (run,))
    budget = client.get("/api/training-budget").json
    assert (budget["reserved_units"], budget["consumed_units"], budget["remaining_units"]) == (
        0,
        2,
        98,
    )


def test_training_budget_is_private_between_accounts(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    for name in ("alice", "bob"):
        create_account(path, name, "mot-de-passe-solide")
    alice, bob = app.test_client(), app.test_client()
    token = alice.post(
        "/login", json={"username": "alice", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    bob.post("/login", json={"username": "bob", "password": "mot-de-passe-solide"})
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers={"X-CSRF-Token": token}).json
    assert (
        alice.post(
            f"/api/agents/{agent['id']}/training",
            json={"seed": 20, "units": 5},
            headers={"X-CSRF-Token": token, "Idempotency-Key": "test"},
        ).status_code
        == 202
    )
    assert alice.get("/api/training-budget").json["remaining_units"] == 95
    assert bob.get("/api/training-budget").json["remaining_units"] == 100


def test_training_budget_exhaustion_has_a_clear_message(tmp_path: Path) -> None:
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    first = client.post("/api/agents", json={"name": "Un"}).json
    second = client.post("/api/agents", json={"name": "Deux"}).json
    assert (
        client.post(
            f"/api/agents/{first['id']}/training",
            json={"seed": 20, "units": 100},
            headers={"Idempotency-Key": "one"},
        ).status_code
        == 202
    )
    result = client.post(
        f"/api/agents/{second['id']}/training",
        json={"seed": 20, "units": 1},
        headers={"Idempotency-Key": "two"},
    )
    assert result.status_code == 409 and result.json["code"] == "budget_exhausted"
    assert "budget" in result.json["error"].lower()


def test_training_status_exposes_worker_activity(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.standalone.training_requests import TrainingRequests

    path, sched = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=sched,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 1},
        headers={"Idempotency-Key": "one"},
    ).json["run_id"]
    scheduler = OrchestrationStore(sched)
    TrainingRequests(path).dispatch_one(scheduler)
    job = scheduler.claim_next()
    assert job is not None and scheduler.heartbeat(job, phase="training")
    detail = client.get(f"/api/training/{run}").json
    listing = client.get("/api/training").json[0]
    assert detail["phase"] == listing["phase"] == "training"
    assert detail["heartbeat_at"] == listing["heartbeat_at"] is not None


def test_agent_creation_uses_configured_verified_starter_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import shutil

    from dinorl_engine.rl.s6_config import S6Config

    original = S6Config.load(Path("configs/rl/s6.yaml"))
    directory = tmp_path / "starter"
    directory.mkdir()
    shutil.copy2(
        original.starter_directory / "weights.safetensors", directory / "weights.safetensors"
    )
    settings = json.loads(Path("configs/rl/s6.yaml").read_text(encoding="utf-8"))
    settings["starter_directory"] = str(directory)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr("dinorl_engine.standalone._STARTER_PATH", tmp_path / "absent.safetensors")
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=path,
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    assert app.test_client().post("/api/agents", json={"name": "Raptor"}).status_code == 201


def test_beta_rejects_a_substituted_starter_hash(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import TrainingRequests
    from dinorl_engine.standalone.training_worker import worker_cycle

    settings = json.loads(Path("configs/rl/s6.yaml").read_text(encoding="utf-8"))
    settings["starter_weights_sha256"] = "a" * 64
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="starter"):
        create_app(
            database=tmp_path / "web.sqlite3",
            training_config=config_path,
            training_scheduler=tmp_path / "scheduler.sqlite3",
            training_root=tmp_path / "runs",
        )
    original = S6Config.load(Path("configs/rl/s6.yaml"))
    bad = replace(original, starter_weights_sha256="a" * 64)
    with pytest.raises(ValueError, match="starter"):
        worker_cycle(
            TrainingRequests(tmp_path / "worker.sqlite3"),
            OrchestrationStore(tmp_path / "worker-scheduler.sqlite3"),
            root=tmp_path / "runs",
            config=bad,
        )


def test_player_can_submit_custom_ppo_and_reward_without_changing_rl_s6(
    tmp_path: Path,
) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig

    path, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=scheduler_path,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    settings = {
        "reward_source": REFERENCE_REWARD_SOURCE + "\n// " + "é" * 15000,
        "ppo": {**PPOConfig().to_mapping(), "gamma": 0.7},
    }
    response = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 1, "player_config": settings},
        headers={"Idempotency-Key": "one"},
    )
    assert response.status_code == 202
    detail = client.get(f"/api/training/{response.json['run_id']}")
    assert detail.status_code == 200
    persisted = detail.json["player_config"]
    assert {key: persisted[key] for key in settings} == settings
    assert persisted["opponent_pool"]["id"] == "training-reference-v1"


def test_guided_reward_endpoint_rejects_non_numeric_source(tmp_path: Path) -> None:
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
    )
    client = app.test_client()
    coefficients = {
        "win": "1",
        "loss": "-1",
        "draw": "0",
        "self_points": "0.1",
        "opponent_points": "-0.1",
        "self_damage": "0.05",
        "opponent_damage": "-0.05",
    }
    result = client.post("/api/reward/guided", json=coefficients)
    assert result.status_code == 200
    assert "fn reward(t: Transition)" in result.json["source"]
    coefficients["win"] = "1; return 9"
    assert client.post("/api/reward/guided", json=coefficients).status_code == 400


def test_invalid_reward_returns_diagnostic_without_reserving_budget(tmp_path: Path) -> None:
    from dinorl_engine.rl.training.config import PPOConfig

    db = tmp_path / "web.sqlite3"
    app = create_app(
        database=db,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    response = client.post(
        f"/api/agents/{agent['id']}/training",
        json={
            "seed": 20,
            "units": 1,
            "player_config": {"reward_source": "fn broken", "ppo": PPOConfig().to_mapping()},
        },
        headers={"Idempotency-Key": "invalid"},
    )
    assert response.status_code == 400
    assert response.json["code"].startswith("REWARD_")
    assert response.json["line"] >= 1 and response.json["column"] >= 1
    import sqlite3

    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM player_training_requests").fetchone() == (
            0,
        )


def test_training_unavailable_is_explained_in_interface(tmp_path: Path) -> None:
    app = create_app(database=tmp_path / "local.sqlite3")
    response = app.test_client().get("/")
    assert "Entraînement indisponible" in response.get_data(as_text=True)
    assert "contactez son administrateur" in response.get_data(as_text=True)


def test_beta_creates_private_agent_from_frozen_starter(tmp_path: Path) -> None:
    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="s" * 64)
    create_account(path, "alice", "un-mot-de-passe-solide-1")
    create_account(path, "bob", "un-mot-de-passe-solide-2")
    alice = app.test_client()
    login = alice.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"})
    agent = alice.post(
        "/api/agents", json={"name": "Mon raptor"}, headers={"X-CSRF-Token": login.json["csrf"]}
    )
    assert agent.status_code == 201
    assert agent.json["architecture"] == "mlp-compact-v2"
    assert agent.json["starter"] == "starter-zero-v1"
    assert (
        agent.json["starter_sha256"]
        == "50018e5c7b87ea369d0e01b4f2d4be9f1a24e3cab554c8170886fd6fb3c065e5"
    )
    assert alice.get("/api/agents").json[0]["id"] == agent.json["id"]
    bob = app.test_client()
    bob.post("/login", json={"username": "bob", "password": "un-mot-de-passe-solide-2"})
    assert bob.get("/api/agents").json == []
    assert bob.get(f"/api/agents/{agent.json['id']}").status_code == 404


def test_creation_refuses_modified_starter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "weights.safetensors"
    fake.write_bytes(b"wrong weights")
    monkeypatch.setattr("dinorl_engine.standalone._STARTER_PATH", fake)
    app = create_app(database=tmp_path / "local.sqlite3")
    assert app.test_client().post("/api/agents", json={"name": "Raptor"}).status_code == 503


def test_player_training_submission_and_status_are_private(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    create_account(path, "alice", "un-mot-de-passe-solide-1")
    create_account(path, "bob", "un-mot-de-passe-solide-2")
    alice = app.test_client()
    token = alice.post(
        "/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"}
    ).json["csrf"]
    headers = {"X-CSRF-Token": token, "Idempotency-Key": "test-key"}
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers=headers).json
    response = alice.post(
        f"/api/agents/{agent['id']}/training", json={"seed": 20, "units": 3}, headers=headers
    )
    assert response.status_code == 202
    run_id = response.json["run_id"]
    assert alice.get(f"/api/training/{run_id}").json["status"] == "pending_dispatch"
    listed = alice.get("/api/training").json[0]
    assert listed["run_id"] == run_id
    assert listed["agent_name"] == agent["name"]
    assert (
        alice.post(
            f"/api/agents/{agent['id']}/training", json={"seed": 20, "units": 3}, headers=headers
        ).json["run_id"]
        == run_id
    )
    bob = app.test_client()
    bob.post("/login", json={"username": "bob", "password": "un-mot-de-passe-solide-2"})
    assert bob.get(f"/api/training/{run_id}").status_code == 404
    assert bob.get(f"/api/training/{run_id}/checkpoints").status_code == 404
    assert bob.get("/api/training").json == []


def test_cancel_queued_training_releases_budget(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.standalone.training_requests import TrainingRequests

    path, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=path, training_config=Path("configs/rl/s6.yaml"), training_scheduler=scheduler_path
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    first = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 100},
        headers={"Idempotency-Key": "one"},
    ).json
    scheduler = OrchestrationStore(scheduler_path)
    TrainingRequests(path).dispatch_one(scheduler)
    assert client.post(f"/api/training/{first['run_id']}/cancel").status_code == 200
    second = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 21, "units": 100},
        headers={"Idempotency-Key": "two"},
    )
    assert second.status_code == 202


def test_web_request_is_processed_by_worker_and_shows_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import TrainingRequests
    from dinorl_engine.standalone.training_worker import worker_cycle

    path, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    config_path = Path("configs/rl/s6.yaml")
    app = create_app(
        database=path,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    result = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 1},
        headers={"Idempotency-Key": "one"},
    )
    assert result.status_code == 202

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(b"trusted")
            (directory / "ppo_state.npz").write_bytes(b"trusted")
            return "model.zip", "ppo_state.npz"

        absolute = self.base_unit + unit
        self.recovery.commit_json_state(
            unit_id=f"unit-{absolute}",
            sequence=absolute,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *args, **kwargs: None,
    )
    worker_cycle(
        TrainingRequests(path),
        OrchestrationStore(scheduler_path),
        root=tmp_path / "runs",
        config=S6Config.load(config_path),
    )
    progress = client.get(f"/api/training/{result.json['run_id']}").json
    assert progress["validated_units"] == 1
    assert progress["status"] == "evaluating"
    checkpoints = client.get(f"/api/training/{result.json['run_id']}/checkpoints")
    assert checkpoints.status_code == 200
    assert checkpoints.json[0]["unit"] == 1
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker._evaluate_checkpoint",
        lambda *args, **kwargs: {
            "scores": {
                name: 0.75
                for name in ("random-legal-v1", "aggressive-v1", "prudent-v1", "opportunist-v1")
            }
        },
    )
    worker_cycle(
        TrainingRequests(path),
        OrchestrationStore(scheduler_path),
        root=tmp_path / "runs",
        config=S6Config.load(config_path),
    )
    continuation = client.post(
        f"/api/agents/{agent['id']}/training",
        json={
            "seed": 20,
            "units": 1,
            "parent_run_id": result.json["run_id"],
            "parent_unit": 1,
            "parent_sha256": checkpoints.json[0]["sha256"],
        },
        headers={"Idempotency-Key": "two"},
    )
    assert continuation.status_code == 202
    worker_cycle(
        TrainingRequests(path),
        OrchestrationStore(scheduler_path),
        root=tmp_path / "runs",
        config=S6Config.load(config_path),
    )
    child_checkpoints = client.get(f"/api/training/{continuation.json['run_id']}/checkpoints")
    assert child_checkpoints.status_code == 200
    assert child_checkpoints.json[0]["unit"] == 2
    worker_cycle(
        TrainingRequests(path),
        OrchestrationStore(scheduler_path),
        root=tmp_path / "runs",
        config=S6Config.load(config_path),
    )
    diagnostic = client.get(f"/api/training/{continuation.json['run_id']}/evaluation")
    assert diagnostic.status_code == 200
    assert diagnostic.json["unit"] == 2
    checkpoint = (
        tmp_path / "runs" / result.json["run_id"] / "recovery" / "units" / "unit-1" / "model.zip"
    )
    checkpoint.write_bytes(b"altered")
    assert client.get(f"/api/training/{result.json['run_id']}/checkpoints").status_code == 503


@pytest.mark.parametrize(
    "reason",
    ["parent runtime differs from the current runtime", "parent runtime provenance invalid"],
)
def test_training_explains_parent_runtime_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests

    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json

    def reject(*args: object, **kwargs: object) -> object:
        raise RequestConflict(reason)

    monkeypatch.setattr(TrainingRequests, "submit", reject)
    response = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 1},
        headers={"Idempotency-Key": "key"},
    )
    assert response.status_code == 409
    assert response.json["code"] == "checkpoint_provenance"
    assert "checkpoint" in response.json["error"].lower()


def test_training_status_shows_pending_budget_reconciliation(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.standalone.training_requests import TrainingRequests

    database, scheduler_path = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    app = create_app(
        database=database,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=scheduler_path,
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 2},
        headers={"Idempotency-Key": "key"},
    ).json["run_id"]
    requests, scheduler = TrainingRequests(database), OrchestrationStore(scheduler_path)
    requests.dispatch_one(scheduler)
    job = scheduler.claim_next(training_only=True)
    assert job is not None
    scheduler.technical_failure(job, "RECONCILIATION_PENDING", reconciliation_required=True)
    assert client.get(f"/api/training/{run}").json["reconciliation_pending"] is True
    assert client.get("/api/training").json[0]["reconciliation_pending"] is True
    assert client.get("/api/training-budget").json["reserved_units"] == 2
