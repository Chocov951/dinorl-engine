"""Published snapshots can be tested privately without invoking any real matches."""

import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.private_matches import process_one, submit_published
from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests


def test_legacy_private_match_table_migrates_without_changing_history(tmp_path: Path) -> None:
    from dinorl_engine.standalone.private_matches import initialize

    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE private_matches (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
            "request_key TEXT NOT NULL, run_id TEXT NOT NULL, unit INTEGER NOT NULL, "
            "checkpoint_sha256 TEXT NOT NULL, opponent TEXT NOT NULL, seed INTEGER NOT NULL, "
            "UNIQUE(owner,request_key))"
        )
        db.execute(
            "INSERT INTO private_matches VALUES ('m','alice','key','run-a',5,?,'bot',20)",
            ("a" * 64,),
        )
    initialize(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id,owner,unit,snapshot_id FROM private_matches").fetchone() == (
            "m",
            "alice",
            5,
            None,
        )


def test_published_snapshot_private_match_is_owned_and_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, scheduler_path, root = (
        tmp_path / "web.sqlite3",
        tmp_path / "sched.sqlite3",
        tmp_path / "runs",
    )
    config_path = Path("configs/rl/s6.yaml")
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
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "train"},
    ).json["run_id"]
    snapshot_id = "snapshot-" + "a" * 32
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO player_publication_evaluations "
            "(run_id,unit,owner,checkpoint_sha256,candidate_json,status,report_json) "
            "VALUES (?,5,'local',?,'{}','completed','{}')",
            (run, "b" * 64),
        )
        db.execute(
            "INSERT INTO player_snapshot_requests "
            "(snapshot_id,owner,request_key,run_id,unit,evaluation_sha256,created_at,status) "
            "VALUES (?,'local','key',?,5,?,'2026-01-01T00:00:00Z','completed')",
            (snapshot_id, run, "c" * 64),
        )
    requests, scheduler = TrainingRequests(path), OrchestrationStore(scheduler_path)
    with pytest.raises(RequestConflict):
        submit_published(
            requests,
            owner="other",
            key="bad",
            snapshot_id=snapshot_id,
            opponent="random-legal-v1",
            seed=20,
        )
    response = client.post(
        "/api/published-private-matches",
        json={"snapshot_id": snapshot_id, "opponent": "random-legal-v1", "seed": 20},
        headers={"Idempotency-Key": "match"},
    )
    assert response.status_code == 202
    match_id = response.json["id"]
    assert (
        submit_published(
            requests,
            owner="local",
            key="match",
            snapshot_id=snapshot_id,
            opponent="random-legal-v1",
            seed=20,
        )
        == match_id
    )
    calls = []
    monkeypatch.setattr(
        "dinorl_engine.standalone.private_matches.play_published_snapshot",
        lambda *args, **kwargs: (
            calls.append(kwargs) or ({"winner": None, "reason": "round_limit"}, {"events": []})
        ),
    )
    assert (
        process_one(requests, scheduler, root=root, config=S6Config.load(config_path)) == match_id
    )
    assert calls[0]["snapshot_id"] == snapshot_id
    replay = client.get(f"/api/matches/{match_id}").json
    assert replay["participants"]["A"]["name"] == agent["name"]
    assert replay["participants"]["B"] == {"name": "random-legal-v1"}
    assert client.get("/api/private-matches").json[0]["snapshot_id"] == snapshot_id
