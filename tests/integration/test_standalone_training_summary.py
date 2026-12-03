import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.standalone.training_summary import best_unit


def diagnostic(unit, bot_wins, random_wins):
    outcomes = {
        "aggressive-v1": (bot_wins, 4),
        "prudent-v1": (bot_wins, 4),
        "opportunist-v1": (bot_wins, 4),
        "random-legal-v1": (random_wins, 400),
    }
    scores = {name: wins / count for name, (wins, count) in outcomes.items()}
    return {
        "unit": unit,
        "status": "completed",
        "checkpoint_sha256": "a" * 64,
        "evaluation": {
            "suite": "deterministic",
            "games": 412,
            "scores": scores,
            "opponents": {
                name: {
                    "wins": wins,
                    "draws": 0,
                    "losses": count - wins,
                    "games": count,
                    "score": scores[name],
                }
                for name, (wins, count) in outcomes.items()
            },
        },
    }


@pytest.mark.parametrize(
    ("reports", "base", "last", "expected"),
    [
        ([], 0, 5, None),
        ([diagnostic(0, 4, 400)], 0, 5, None),
        ([diagnostic(5, 3, 399), diagnostic(6, 4, 0)], 0, 6, 6),
        ([diagnostic(5, 3, 399), diagnostic(6, 3, 398)], 0, 6, 5),
        ([diagnostic(5, 3, 399), diagnostic(6, 3, 399)], 0, 6, 6),
        ([diagnostic(5, 4, 399), diagnostic(6, 3, 399)], 5, 6, 6),
        ([diagnostic(5, 3, 399), diagnostic(6, 4, 399)], 0, 5, 5),
    ],
)
def test_best_unit(reports, base, last, expected):
    assert best_unit(reports, base=base, last=last) == expected


def test_standalone_freezes_self_play_at_submission(tmp_path: Path) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.standalone import create_app

    client = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    ).test_client()
    assert 'value="self-play"' in client.get("/").text
    agent = client.post("/api/agents", json={"name": "Agent self-play"}).json["id"]
    endpoint = f"/api/agents/{agent}/training"
    payload = {
        "seed": 20,
        "units": 2,
        "pool_selection": "self-play",
        "player_config": {
            "reward_source": REFERENCE_REWARD_SOURCE,
            "ppo": PPOConfig().to_mapping(),
        },
    }
    headers = {"Idempotency-Key": "self-play-run"}
    accepted = client.post(endpoint, json=payload, headers=headers)
    assert accepted.status_code == 202
    assert client.post(endpoint, json=payload, headers=headers).json == accepted.json
    assert (
        client.post(
            endpoint, json=payload | {"pool_selection": "official"}, headers=headers
        ).status_code
        == 409
    )
    detail = client.get(f"/api/training/{accepted.json['run_id']}").json
    assert detail["effective_config"]["self_play"] is True
    assert "opponent_pool" not in detail["effective_config"]


def test_agent_catalog_and_intermediate_resume(tmp_path, monkeypatch):
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.accounts import create_account
    from dinorl_engine.standalone.training_requests import TrainingRequests
    from dinorl_engine.standalone.training_worker import worker_cycle

    database = tmp_path / "web.sqlite3"
    scheduler_path = tmp_path / "scheduler.sqlite3"
    config_path = Path("configs/rl/s6.yaml")
    root = tmp_path / "runs"
    app = create_app(
        database=database,
        beta=True,
        secret_key="s" * 64,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=root,
    )
    for username in ("alice", "bob"):
        create_account(database, username, "test-password-local")
    alice, bob = app.test_client(), app.test_client()
    alice_csrf = alice.post(
        "/login", json={"username": "alice", "password": "test-password-local"}
    ).json["csrf"]
    bob_csrf = bob.post("/login", json={"username": "bob", "password": "test-password-local"}).json[
        "csrf"
    ]
    headers = {"X-CSRF-Token": alice_csrf}
    agent, other = (
        alice.post("/api/agents", json={"name": name}, headers=headers).json["id"]
        for name in ("Raptor", "Autre")
    )

    def fake_train(self, unit, **kwargs):
        def write(directory):
            (directory / "model.zip").write_bytes(b"browser fixture")
            (directory / "ppo_state.npz").write_bytes(b"browser fixture")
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
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker._evaluate_checkpoint",
        lambda *args, **kwargs: diagnostic(0, 3, 380)["evaluation"],
    )
    requests = TrainingRequests(database)
    scheduler = OrchestrationStore(scheduler_path)
    config = S6Config.load(config_path)

    def settle(run_id):
        for _ in range(12):
            worker_cycle(requests, scheduler, root=root, config=config)
            detail = alice.get(f"/api/training/{run_id}").json
            if detail["status"] == "completed":
                return detail
        pytest.fail(f"Run {run_id} did not complete")

    def submit(agent_id, key, payload, client=alice, token=alice_csrf):
        return client.post(
            f"/api/agents/{agent_id}/training",
            json=payload,
            headers={"Idempotency-Key": key, "X-CSRF-Token": token},
        )

    base = submit(agent, "base", {"seed": 21, "units": 3})
    assert base.status_code == 202
    run_id = base.json["run_id"]
    assert alice.get("/api/training").json[0]["can_cancel"] is True
    detail = settle(run_id)
    assert detail["best_unit"] == detail["last_unit"] == 3
    assert detail["last_evaluation"]["status"] == "completed"
    assert detail["effective_config"]["ppo"]["gamma"] == 0.99
    assert detail["effective_config"]["reward_source"] == config.reward_dsl
    with sqlite3.connect(database) as db:
        db.executemany(
            "INSERT INTO player_snapshot_requests "
            "(snapshot_id,owner,request_key,run_id,unit,evaluation_sha256,created_at,status) "
            "VALUES (?,'alice',?,?,?,?,'2026-01-01T00:00:00Z',?)",
            [
                ("previous", "one", run_id, 2, "c" * 64, "completed"),
                ("new", "two", run_id, 3, "d" * 64, "pending"),
            ],
        )
    listed = {row["id"]: row["published_unit"] for row in alice.get("/api/agents").json}
    # Legacy rows are only published to PvP after their artifacts are verified.
    assert listed == {agent: None, other: None}
    with sqlite3.connect(database) as db:
        db.execute("UPDATE player_snapshot_requests SET status='failed' WHERE snapshot_id='new'")
    catalog = f"/api/agents/{agent}/checkpoints"
    (group,) = alice.get(catalog).json
    assert bob.get(catalog).status_code == 404
    assert group["seed"] == 21
    assert [item["unit"] for item in group["checkpoints"]] == [1, 2, 3]
    assert [
        item["unit"] for item in alice.get(f"/api/training/{run_id}/checkpoints?all=1").json
    ] == [1, 2, 3, 0]
    parent = {
        "seed": 21,
        "units": 1,
        "parent_run_id": run_id,
        "parent_unit": 1,
        "parent_sha256": group["checkpoints"][0]["sha256"],
    }
    assert submit(other, "wrong-agent", parent).status_code == 409
    assert submit(agent, "wrong-owner", parent, bob, bob_csrf).status_code == 409
    assert submit(agent, "wrong-hash", parent | {"parent_sha256": "b" * 64}).status_code == 409

    original_settings = {key: detail["effective_config"][key] for key in ("reward_source", "ppo")}
    for key, settings in (
        ("continue", original_settings),
        (
            "branch",
            PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.8)).to_mapping(),
        ),
    ):
        response = submit(agent, key, parent | {"player_config": settings})
        assert response.status_code == 202, response.json
        child = settle(response.json["run_id"])
        assert child["start_unit"] == 1
        assert child["last_unit"] == 2
        assert child["effective_config"] == detail["effective_config"] | settings
    groups = alice.get(catalog).json
    assert len({group["run_id"] for group in groups}) == 3
    assert all(any(cp["unit"] == 2 for cp in group["checkpoints"]) for group in groups)
    match = alice.post(
        "/api/private-matches",
        headers=headers | {"Idempotency-Key": "private-intermediate"},
        json={
            "run_id": run_id,
            "unit": 1,
            "sha256": parent["parent_sha256"],
            "opponent": "aggressive-v1",
            "seed": 20,
        },
    )
    assert match.status_code == 202
    self_play = submit(
        agent,
        "self-play-branch",
        parent | {"player_config": original_settings, "pool_selection": "self-play"},
    )
    assert self_play.status_code == 202
    self_play_run = self_play.json["run_id"]
    assert settle(self_play_run)["effective_config"]["self_play"] is True
    self_play_checkpoint = next(
        group["checkpoints"][0]
        for group in alice.get(catalog).json
        if group["run_id"] == self_play_run
    )
    inherited = submit(
        agent,
        "inherit-self-play",
        parent
        | {
            "parent_run_id": self_play_run,
            "parent_unit": self_play_checkpoint["unit"],
            "parent_sha256": self_play_checkpoint["sha256"],
            "player_config": original_settings,
            "pool_selection": "parent",
        },
    )
    assert inherited.status_code == 202
    assert settle(inherited.json["run_id"])["effective_config"]["self_play"] is True
