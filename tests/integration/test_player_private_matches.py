import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account
from dinorl_engine.standalone.jobs import JobStore
from dinorl_engine.standalone.training_requests import TrainingRequests
from dinorl_engine.standalone.training_worker import worker_cycle


def test_starter_checkpoint_can_be_tested_before_first_training_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.standalone.private_matches import process_one

    path, scheduler_path, root = (
        tmp_path / "web.sqlite3",
        tmp_path / "scheduler.sqlite3",
        tmp_path / "runs",
    )
    config_path = Path("configs/rl/s6.yaml")
    config = S6Config.load(config_path)
    app = create_app(
        database=path,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=root,
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 1},
        headers={"Idempotency-Key": "train"},
    ).json["run_id"]
    requests, scheduler = TrainingRequests(path), OrchestrationStore(scheduler_path)
    requests.dispatch_one(scheduler)
    checkpoints = client.get(f"/api/training/{run}/checkpoints")
    starter = checkpoints.json[0]
    assert starter["unit"] == 0 and starter["sha256"] == config.starter_weights_sha256
    response = client.post(
        "/api/private-matches",
        json={
            "run_id": run,
            "unit": 0,
            "sha256": starter["sha256"],
            "opponent": "random-legal-v1",
            "seed": 20,
        },
        headers={"Idempotency-Key": "match"},
    )
    assert response.status_code == 202
    calls = []
    monkeypatch.setattr(
        "dinorl_engine.standalone.private_matches.play_starter_checkpoint",
        lambda *args, **kwargs: (
            calls.append(1) or ({"winner": None, "reason": "round_limit"}, {"events": []})
        ),
    )
    assert process_one(requests, scheduler, root=root, config=config) == response.json["id"]
    assert calls == [1]
    assert scheduler.status_for_run(run)["validated_units"] == 0


def test_starter_adapter_requests_a_stochastic_private_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinorl_engine.standalone.private_matches import play_starter_checkpoint

    calls = []

    class FakeEnvironment:
        def close(self) -> None:
            calls.append("closed")

    def fake_model(config: object, *, seed: int, pool: object) -> tuple[object, ...]:
        calls.append(("starter", seed))
        return None, FakeEnvironment(), object()

    def fake_game(model: object, specification: object, **kwargs: object) -> object:
        calls.append(("game", specification, kwargs))
        return SimpleNamespace(
            replay={"events": []},
            outcomes=SimpleNamespace(wins=1, losses=0),
            record={"terminal_reason": "ko"},
        )

    monkeypatch.setattr("dinorl_engine.rl.s6._starter_model", fake_model)
    monkeypatch.setattr("dinorl_engine.rl.evaluation.match.run_evaluation_game", fake_game)
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    result, replay = play_starter_checkpoint(
        config, opponent="random-legal-v1", seed=25, training_seed=20, player_config=None
    )
    assert result == {"winner": "A", "reason": "ko"} and replay == {"events": []}
    assert calls[0] == ("starter", 20)
    assert calls[1][2]["deterministic"] is False
    assert calls[1][2]["checkpoint_sha256"] == config.starter_weights_sha256
    assert calls[2] == "closed"


def test_real_private_adapter_loads_model_and_requests_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.core.constants import Actor
    from dinorl_engine.standalone.private_matches import play_checkpoint

    calls = []

    class FakeEnv:
        def __init__(self, *, seed: int) -> None:
            calls.append(("environment", seed))

        def close(self) -> None:
            calls.append("closed")

    def fake_load(path: Path, environment: object) -> object:
        calls.append(("load", path))
        return object()

    def fake_game(model: object, spec: object, **kwargs: object) -> object:
        calls.append(("game", spec, kwargs))
        return SimpleNamespace(
            replay={"events": []},
            outcomes=SimpleNamespace(wins=0, losses=1),
            record={"terminal_reason": "ko"},
        )

    monkeypatch.setattr("dinorl_engine.rl.env.single_agent.DinoRLSingleAgentEnv", FakeEnv)
    monkeypatch.setattr("dinorl_engine.rl.training.unit.load_maskable_ppo", fake_load)
    monkeypatch.setattr("dinorl_engine.rl.evaluation.match.run_evaluation_game", fake_game)
    result, replay = play_checkpoint(
        tmp_path / "model.zip",
        opponent="prudent-v1",
        seed=12,
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
        training_seed=20,
    )
    assert result == {"winner": "B", "reason": "ko"}
    assert replay == {"events": []}
    assert calls[2][1].learner_actor is Actor.A
    assert calls[2][2]["diagnostic_replay"] is True
    assert calls[2][2]["deterministic"] is False
    assert calls[-1] == "closed"


@pytest.mark.parametrize("custom", [False, True])
def test_private_match_uses_owned_checkpoint_and_survives_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom: bool
) -> None:
    path, sched, root = tmp_path / "web.sqlite3", tmp_path / "rl.sqlite3", tmp_path / "runs"
    config_path = Path("configs/rl/s6.yaml")
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=config_path,
        training_scheduler=sched,
        training_root=root,
    )
    for name in ("alice", "bob"):
        create_account(path, name, "mot-de-passe-solide")
    alice = app.test_client()
    token = alice.post(
        "/login", json={"username": "alice", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    headers = {"X-CSRF-Token": token, "Idempotency-Key": "train"}
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers=headers).json
    run = alice.post(
        f"/api/agents/{agent['id']}/training", json={"seed": 20, "units": 1}, headers=headers
    ).json["run_id"]
    if custom:
        from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
        from dinorl_engine.rl.training.config import PPOConfig
        from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

        settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7))
        with sqlite3.connect(path) as connection:
            connection.execute(
                "UPDATE player_training_requests SET player_config_json=?,player_config_sha256=? "
                "WHERE run_id=?",
                (json.dumps(settings.to_mapping()), settings.sha256, run),
            )

    def fake_train(self: PPORecoveryBridge, unit: int, **kwargs: object) -> None:
        def write(directory: Path) -> tuple[str, ...]:
            (directory / "model.zip").write_bytes(b"trusted")
            (directory / "ppo_state.npz").write_bytes(b"trusted")
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id="unit-1",
            sequence=1,
            state={
                "format": "dinorl-ppo-unit-recovery-v1",
                "run_id": self.run_id,
                "metadata": self.metadata,
                "metrics": {
                    "learner_transitions": 2048,
                    "engine_actions": 2500,
                    "epochs": 4,
                    "optimizer_steps": 32,
                    "diagnostics": {"entropy_loss": -0.4},
                },
            },
            write_files=write,
        )

    monkeypatch.setattr(PPORecoveryBridge, "train_one", fake_train)
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.process_checkpoint_evaluation",
        lambda *args, **kwargs: None,
    )
    requests, scheduler, config = (
        TrainingRequests(path),
        OrchestrationStore(sched),
        S6Config.load(config_path),
    )
    worker_cycle(requests, scheduler, root=root, config=config)
    checkpoint = alice.get(f"/api/training/{run}/checkpoints").json[0]
    assert checkpoint["training_metrics"]["learner_transitions"] == 2048
    assert checkpoint["training_metrics"]["diagnostics"]["entropy_loss"] == -0.4
    marks_url = f"/api/training/{run}/checkpoints/{checkpoint['unit']}/marks"
    assert (
        alice.post(marks_url, json={"pinned": True, "best": True}, headers=headers).status_code
        == 200
    )
    marked = alice.get(f"/api/training/{run}/checkpoints").json[0]
    assert marked["pinned"] is True and marked["best"] is True
    assert (
        alice.post(
            f"/api/training/{run}/checkpoints/0/marks",
            json={"pinned": False, "best": True},
            headers=headers,
        ).status_code
        == 200
    )
    checkpoints = alice.get(f"/api/training/{run}/checkpoints").json
    assert checkpoints[0]["pinned"] is True and checkpoints[0]["best"] is False
    assert checkpoints[1]["unit"] == 0 and checkpoints[1]["best"] is True
    payload = {
        "run_id": run,
        "unit": checkpoint["unit"],
        "sha256": checkpoint["sha256"],
        "opponent": "aggressive-v1",
        "seed": 123,
    }
    headers["Idempotency-Key"] = "match"
    response = alice.post("/api/private-matches", json=payload, headers=headers)
    assert response.status_code == 202
    match_id = response.json["id"]
    assert alice.post("/api/private-matches", json=payload, headers=headers).json["id"] == match_id
    bob = app.test_client()
    bob_token = bob.post(
        "/login", json={"username": "bob", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    assert (
        bob.post(
            marks_url, json={"pinned": False, "best": False}, headers={"X-CSRF-Token": bob_token}
        ).status_code
        == 409
    )
    assert (
        alice.post(marks_url, json={"pinned": False, "best": False}, headers=headers).status_code
        == 200
    )
    unmarked = alice.get(f"/api/training/{run}/checkpoints").json[0]
    assert unmarked["pinned"] is False and unmarked["best"] is False
    assert (
        bob.post(
            "/api/private-matches",
            json=payload,
            headers={"X-CSRF-Token": bob_token, "Idempotency-Key": "b"},
        ).status_code
        == 409
    )
    assert bob.get(f"/api/private-matches/{match_id}").status_code == 404
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE jobs SET created_at=datetime('now','-1 day') WHERE id=?", (match_id,)
        )
    assert JobStore(path).recover_stale(minutes=10) == 0
    assert alice.get(f"/api/private-matches/{match_id}").json["status"] == "pending"

    calls = []

    def fake_match(*args: object, **kwargs: object) -> tuple[dict[str, object], dict[str, object]]:
        calls.append(1)
        return {"winner": "A", "reason": "points"}, {"events": [{"type": "match_started"}]}

    monkeypatch.setattr("dinorl_engine.standalone.private_matches.play_checkpoint", fake_match)
    from dinorl_engine.standalone.private_matches import PrivateMatchFailed, process_one

    assert worker_cycle(requests, scheduler, root=root, config=config)["private_match"] == match_id
    assert process_one(requests, scheduler, root=root, config=config) is None
    assert calls == [1]
    assert alice.get(f"/api/private-matches/{match_id}").json["status"] == "completed"
    assert alice.get(f"/api/matches/{match_id}").json["result"]["winner"] == "A"
    assert bob.get(f"/api/matches/{match_id}").status_code == 404
    headers["Idempotency-Key"] = "tamper"
    second = alice.post("/api/private-matches", json=payload, headers=headers).json["id"]
    (root / run / "recovery" / "units" / "unit-1" / "model.zip").write_bytes(b"altered")
    with pytest.raises(PrivateMatchFailed):
        process_one(requests, scheduler, root=root, config=config)
    assert calls == [1]
    assert alice.get(f"/api/private-matches/{second}").json["status"] == "failed"
