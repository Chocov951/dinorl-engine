"""PvBot pairing and persistence with doubles; no real games are run."""

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from dinorl_engine.core.constants import Actor
from dinorl_engine.standalone.official_matches import play_official_pair


def test_pvbot_uses_two_paired_initiatives_and_independent_player_streams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class Environment:
        def close(self) -> None:
            calls.append("closed")

    monkeypatch.setattr(
        "dinorl_engine.standalone.official_matches.load_owned_snapshot",
        lambda *args, **kwargs: (
            Environment(),
            object(),
            {"files": {"weights.safetensors": "b" * 64}},
            {"config_sha256": "c" * 64},
        ),
    )

    def fake_game(model: object, specification: object, **kwargs: object) -> object:
        calls.append((specification, kwargs))
        return SimpleNamespace(
            replay={
                "events": [],
                "first_actor": specification.first_actor.name,
                "seed": 123,
                "map_id": "arena_mvp_v1",
            },
            outcomes=SimpleNamespace(wins=1, draws=0, losses=0),
            record={"terminal_reason": "ko"},
        )

    monkeypatch.setattr("dinorl_engine.rl.evaluation.match.run_evaluation_game", fake_game)
    progress = []
    rounds = play_official_pair(
        tmp_path,
        snapshot_id="snapshot-" + "a" * 32,
        owner="alice",
        run_id="run-" + "b" * 32,
        unit=5,
        evaluation_sha256="d" * 64,
        checkpoint_sha256="e" * 64,
        opponent="prudent-v1",
        seed=20,
        training_seed=20,
        progress=lambda done, total: progress.append((done, total)),
    )
    first, second = calls[0], calls[1]
    assert first[0].pair_id == second[0].pair_id and first[0].seed == second[0].seed
    assert (first[0].first_actor, second[0].first_actor) == (Actor.A, Actor.B)
    assert first[0].learner_actor is second[0].learner_actor is Actor.A
    assert (
        first[1]["deterministic"] is False
        and first[1]["learner_policy_id"] == "snapshot-" + "a" * 32
    )
    assert len(rounds) == 2 and calls[-1] == "closed"
    assert progress == [(1, 2), (2, 2)]
    assert rounds[0][1]["seed"] == rounds[1][1]["seed"]

    def divergent_game(model: object, specification: object, **kwargs: object) -> object:
        return SimpleNamespace(
            replay={
                "events": [],
                "first_actor": specification.first_actor.name,
                "seed": 1 if specification.first_actor is Actor.A else 2,
                "map_id": "arena_mvp_v1",
            },
            outcomes=SimpleNamespace(wins=1, draws=0, losses=0),
            record={"terminal_reason": "ko"},
        )

    monkeypatch.setattr("dinorl_engine.rl.evaluation.match.run_evaluation_game", divergent_game)
    with pytest.raises(RuntimeError):
        play_official_pair(
            tmp_path,
            snapshot_id="snapshot-" + "a" * 32,
            owner="alice",
            run_id="run-" + "b" * 32,
            unit=5,
            evaluation_sha256="d" * 64,
            checkpoint_sha256="e" * 64,
            opponent="prudent-v1",
            seed=20,
            training_seed=20,
        )


def test_official_confrontation_is_owned_atomic_and_charged_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.accounts import create_account
    from dinorl_engine.standalone.official_matches import process_official_match
    from dinorl_engine.standalone.training_requests import TrainingRequests

    path, sched, root = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3", tmp_path / "runs"
    config_path = Path("configs/rl/s6.yaml")
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=config_path,
        training_scheduler=sched,
        training_root=root,
    )
    for username in ("alice", "bob"):
        create_account(path, username, "mot-de-passe-solide")
    alice, bob = app.test_client(), app.test_client()
    alice_token = alice.post(
        "/login", json={"username": "alice", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    bob_token = bob.post(
        "/login", json={"username": "bob", "password": "mot-de-passe-solide"}
    ).json["csrf"]
    headers = {"X-CSRF-Token": alice_token, "Idempotency-Key": "train"}
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers=headers).json
    run = alice.post(
        f"/api/agents/{agent['id']}/training", json={"seed": 20, "units": 5}, headers=headers
    ).json["run_id"]
    snapshot_id = "snapshot-" + "a" * 32
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO player_publication_evaluations "
            "(run_id,unit,owner,checkpoint_sha256,candidate_json,status,report_json) "
            "VALUES (?,5,'alice',?,'{}','completed','{}')",
            (run, "b" * 64),
        )
        db.execute(
            "INSERT INTO player_snapshot_requests "
            "(snapshot_id,owner,request_key,run_id,unit,evaluation_sha256,created_at,status) "
            "VALUES (?,'alice','key',?,5,?,'2026-01-01T00:00:00Z','completed')",
            (snapshot_id, run, "c" * 64),
        )
    payload = {"snapshot_id": snapshot_id, "opponent": "prudent-v1", "seed": 20}
    assert (
        bob.post(
            "/api/official-confrontations",
            json=payload,
            headers={"X-CSRF-Token": bob_token, "Idempotency-Key": "bad"},
        ).status_code
        == 409
    )
    headers["Idempotency-Key"] = "match"
    response = alice.post("/api/official-confrontations", json=payload, headers=headers)
    assert response.status_code == 202
    match_id = response.json["id"]
    assert (
        alice.post(
            "/api/published-private-matches",
            json=payload,
            headers={"X-CSRF-Token": alice_token, "Idempotency-Key": "private"},
        ).status_code
        == 409
    )
    with sqlite3.connect(path) as db:
        db.execute("UPDATE jobs SET created_at=datetime('now','-1 day') WHERE id=?", (match_id,))
    from dinorl_engine.standalone.jobs import JobStore

    assert JobStore(path).recover_stale(minutes=10) == 0
    assert (
        alice.post("/api/official-confrontations", json=payload, headers=headers).json["id"]
        == match_id
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.official_matches.play_official_pair",
        lambda *args, **kwargs: (_ for _ in ()).throw(SystemExit("interrupted between rounds")),
    )
    with pytest.raises(SystemExit):
        process_official_match(
            TrainingRequests(path),
            OrchestrationStore(sched),
            root=root,
            config=S6Config.load(config_path),
        )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status FROM jobs WHERE id=?", (match_id,)).fetchone() == (
            "pending",
        )
        assert db.execute("SELECT COUNT(*) FROM official_rounds").fetchone() == (0,)
    monkeypatch.setattr(
        "dinorl_engine.standalone.official_matches.play_official_pair",
        lambda *args, **kwargs: [
            ({"winner": "A", "reason": "ko", "first_actor": "A"}, {"events": []}),
            ({"winner": None, "reason": "points", "first_actor": "B"}, {"events": []}),
        ],
    )
    assert (
        process_official_match(
            TrainingRequests(path),
            OrchestrationStore(sched),
            root=root,
            config=S6Config.load(config_path),
        )
        == match_id
    )
    item = alice.get("/api/official-confrontations").json[0]
    assert item["score"] == 1.5 and item["opponent_score"] == 0.5
    assert item["wins"] == 1 and item["draws"] == 1 and item["losses"] == 0
    assert len(item["rounds"]) == 2
    for round_index, round_id in enumerate(item["rounds"]):
        observed = alice.get(f"/api/matches/{round_id}")
        assert observed.status_code == 200
        assert observed.json["result"]["first_actor"] == ("A" if round_index == 0 else "B")
        assert observed.json["participants"] == {
            "A": {"name": "Raptor", "player": "alice", "unit": 5},
            "B": {"name": payload["opponent"]},
        }
        assert bob.get(f"/api/matches/{round_id}").status_code == 404
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs WHERE status='completed'").fetchone()[0] == 1
    headers["Idempotency-Key"] = "failure-test"
    failed_id = alice.post("/api/official-confrontations", json=payload, headers=headers).json["id"]
    monkeypatch.setattr(
        "dinorl_engine.standalone.official_matches.play_official_pair",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("temporary failure")),
    )
    for attempt in range(1, 4):
        assert (
            process_official_match(
                TrainingRequests(path),
                OrchestrationStore(sched),
                root=root,
                config=S6Config.load(config_path),
            )
            == failed_id
        )
        with sqlite3.connect(path) as db:
            state = db.execute(
                "SELECT j.status,c.attempts FROM jobs j "
                "JOIN official_confrontations c ON c.id=j.id WHERE j.id=?",
                (failed_id,),
            ).fetchone()
        assert state == ("failed" if attempt == 3 else "pending", attempt)
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT COUNT(*) FROM official_rounds WHERE confrontation_id=?", (failed_id,)
        ).fetchone() == (0,)
        db.executemany(
            "UPDATE matches SET created_at=datetime('now','-10 days') WHERE id=?",
            [(round_id,) for round_id in item["rounds"]],
        )
    from dinorl_engine.standalone.retention import purge_replays

    assert purge_replays(path, days=7, batch_size=10, dry_run=False)["purged"] == 2
    for round_id in item["rounds"]:
        purged = alice.get(f"/api/matches/{round_id}")
        assert purged.json["replay"] is None and purged.json["result"] is not None
    assert alice.get("/api/official-confrontations").json[1]["score"] == 1.5


def test_missing_snapshot_marks_confrontation_failed_instead_of_blocking_queue(
    tmp_path: Path,
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.official_matches import process_official_match
    from dinorl_engine.standalone.training_requests import TrainingRequests

    path, sched = tmp_path / "web.sqlite3", tmp_path / "scheduler.sqlite3"
    create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=sched,
        training_root=tmp_path / "runs",
    )
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO jobs(id,owner,status) VALUES ('match','alice','pending')")
        db.execute(
            "INSERT INTO official_confrontations "
            "(id,owner,request_key,snapshot_id,opponent,seed) "
            "VALUES ('match','alice','key',?,'prudent-v1',20)",
            ("snapshot-" + "a" * 32,),
        )
    assert (
        process_official_match(
            TrainingRequests(path),
            OrchestrationStore(sched),
            root=tmp_path / "runs",
            config=S6Config.load(Path("configs/rl/s6.yaml")),
        )
        == "match"
    )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status FROM jobs WHERE id='match'").fetchone() == ("failed",)


def test_worker_prioritizes_official_confrontations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import TrainingRequests
    from dinorl_engine.standalone.training_worker import worker_cycle

    monkeypatch.setattr(
        "dinorl_engine.standalone.official_matches.process_official_match",
        lambda *args, **kwargs: "official",
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.private_matches.process_one",
        lambda *args, **kwargs: pytest.fail("official match has priority"),
    )
    result = worker_cycle(
        TrainingRequests(tmp_path / "web.sqlite3"),
        OrchestrationStore(tmp_path / "scheduler.sqlite3"),
        root=tmp_path / "runs",
        config=S6Config.load(Path("configs/rl/s6.yaml")),
    )
    assert result["official_confrontation"] == "official"
