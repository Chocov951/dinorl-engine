import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge
from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.rl.training.unit import create_maskable_ppo
from dinorl_engine.standalone import create_app, pvp_matches
from dinorl_engine.standalone.accounts import create_account
from dinorl_engine.standalone.jobs import JobStore
from dinorl_engine.standalone.retention import purge_replays
from dinorl_engine.standalone.training_requests import TrainingRequests
from dinorl_engine.standalone.training_worker import worker_cycle


def test_pvp_catalog_only_exposes_completed_versions(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    app = create_app(
        database=db,
        beta=True,
        secret_key="a" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    for user in ("alice", "bob", "charlie"):
        create_account(db, user, "mot-de-passe-de-recette")
    client = app.test_client()
    assert client.get("/api/pvp/players").status_code == 401
    response = client.post(
        "/login", json={"username": "alice", "password": "mot-de-passe-de-recette"}
    )
    assert response.status_code == 200
    assert client.get("/api/pvp/players").json == {
        "own": [],
        "players": [{"username": name, "publications": []} for name in ("bob", "charlie")],
    }
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE accounts SET active=0 WHERE username='bob'")
    assert client.get("/api/pvp/players").json["players"] == [
        {"username": "charlie", "publications": []}
    ]


def test_publish_without_diagnostic_and_play_public_pair(tmp_path, monkeypatch):
    database = tmp_path / "web.sqlite3"
    scheduler_path = tmp_path / "scheduler.sqlite3"
    root = tmp_path / "runs"
    config_path = Path("configs/rl/s6.yaml")
    app = create_app(
        database=database,
        beta=True,
        secret_key="s" * 64,
        training_config=config_path,
        training_scheduler=scheduler_path,
        training_root=root,
    )
    scheduler = OrchestrationStore(scheduler_path)
    requests = TrainingRequests(database)
    config = S6Config.load(config_path)
    clients = {}
    headers = {}
    for user in ("alice", "bob", "charlie"):
        create_account(database, user, "mot-de-passe-de-recette")
        clients[user] = app.test_client()
        login = clients[user].post(
            "/login", json={"username": user, "password": "mot-de-passe-de-recette"}
        )
        headers[user] = {"X-CSRF-Token": login.json["csrf"]}

    environment = DinoRLSingleAgentEnv(seed=20)
    policy = create_maskable_ppo(environment, seed=20, architecture=LocalMLPV2Architecture.COMPACT)

    def fake_train(self, unit, **kwargs):
        def write(directory):
            policy.save(directory / "model.zip")
            (directory / "ppo_state.npz").write_bytes(b"fixture")
            return "model.zip", "ppo_state.npz"

        self.recovery.commit_json_state(
            unit_id=f"unit-{unit}",
            sequence=unit,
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
        "dinorl_engine.standalone.training_worker.finalize_one", lambda *args, **kwargs: None
    )

    def tick():
        return worker_cycle(requests, scheduler, root=root, config=config)

    def provision(user, units):
        client = clients[user]
        agent = client.post(
            "/api/agents", json={"name": f"Raptor {user}"}, headers=headers[user]
        ).json["id"]
        endpoint = f"/api/agents/{agent}/publications"
        assert client.get(endpoint).json["checkpoints"] == []
        assert (
            client.post(
                endpoint,
                json={"run_id": "run-" + "c" * 32, "unit": 0, "sha256": "c" * 64},
                headers=headers[user],
            ).status_code
            == 409
        )
        response = client.post(
            f"/api/agents/{agent}/training",
            json={"seed": 20, "units": units},
            headers=headers[user] | {"Idempotency-Key": "train"},
        )
        assert response.status_code == 202
        for _ in range(10):
            tick()
            catalog = client.get(endpoint).json
            if len(catalog["checkpoints"]) == units:
                break
        else:
            pytest.fail("validated checkpoint unavailable")
        assert catalog["default"]["unit"] == units
        assert catalog["default"]["ranked"] is False
        assert clients["charlie"].get(endpoint).status_code == 404
        identities = []
        for item in catalog["checkpoints"]:
            payload = {key: item[key] for key in ("run_id", "unit", "sha256")}
            assert (
                client.post(
                    endpoint, json=payload | {"sha256": "a" * 64}, headers=headers[user]
                ).status_code
                == 409
            )
            path = (
                root / item["run_id"] / "recovery" / "units" / f"unit-{item['unit']}" / "model.zip"
            )
            original = path.read_bytes()
            path.write_bytes(b"altered")
            assert client.post(endpoint, json=payload, headers=headers[user]).status_code == 409
            path.write_bytes(original)
            queued = client.post(endpoint, json=payload, headers=headers[user])
            assert queued.status_code == 202
            identity = queued.json["id"]
            assert client.post(endpoint, json=payload, headers=headers[user]).json["id"] == identity
            assert tick()["pvp"] == identity
            assert client.post(endpoint, json=payload, headers=headers[user]).status_code == 200
            identities.append(identity)
        return agent, identities

    try:
        alice_agent, alice_versions = provision("alice", 2)
        _, bob_versions = provision("bob", 1)
    finally:
        environment.close()
    alice, bob, charlie = (clients[user] for user in ("alice", "bob", "charlie"))
    assert {version["id"] for version in alice.get("/api/pvp/players").json["own"]} == set(
        alice_versions
    )
    url = "/api/pvp/confrontations"
    a, b = alice_versions[1], bob_versions[0]
    query = {"a": a, "b": b}
    auth = headers["alice"] | {"Idempotency-Key": "play"}
    assert alice.post(url, json={"a": b, "b": a}, headers=auth).status_code == 409
    assert alice.post(url, json=query).status_code == 403
    queued = alice.post(url, json=query, headers=auth)
    assert queued.status_code == 202
    duel_id = queued.json["id"]
    assert alice.post(url, json=query, headers=auth).json["id"] == duel_id
    assert alice.post(url, json=query | {"a": alice_versions[0]}, headers=auth).status_code == 409
    assert bob.get(url).json["active"][0]["id"] == duel_id
    assert charlie.get(url).json == {"active": [], "completed": []}
    assert (
        alice.post(
            f"/api/agents/{alice_agent}/name", json={"name": "Renamed"}, headers=headers["alice"]
        ).status_code
        == 200
    )
    with sqlite3.connect(database) as db:
        db.execute("UPDATE jobs SET created_at='2000-01-01' WHERE id=?", (duel_id,))
        db.execute(
            "INSERT INTO jobs(id,owner,status) VALUES ('private-fixture','alice','completed')"
        )
    assert JobStore(database).recover_stale() == 0
    real_play_pair = pvp_matches.play_pair
    with monkeypatch.context() as interrupted:

        def stop_in_return(root, a, b, seed, progress):
            def after_leg(done, total):
                if done == 1:
                    raise OSError("interruption de recette")

            return real_play_pair(root, a, b, seed, after_leg)

        interrupted.setattr(pvp_matches, "play_pair", stop_in_return)
        assert tick()["pvp"] == duel_id
        assert charlie.get(url).json["completed"] == []
        assert bob.get(url).json["active"][0]["status"] == "pending"
        with sqlite3.connect(database) as db:
            assert db.execute("SELECT COUNT(*) FROM pvp_rounds").fetchone()[0] == 0
    assert tick()["pvp"] == duel_id
    (duel,) = charlie.get(url).json["completed"]
    assert duel["id"] == duel_id
    assert duel["score_a"] + duel["score_b"] == 2
    assert duel["participants"]["A"]["name"] == "Raptor alice"
    for client in (alice, bob):
        assert [row["id"] for row in client.get("/api/matches").json] == [duel_id]
    assert charlie.get("/api/matches").json == []
    assert charlie.get("/api/matches/private-fixture").status_code == 404
    legs = [charlie.get(f"/api/matches/{leg['id']}").json for leg in duel["rounds"]]
    assert [leg["replay"]["first_actor"] for leg in legs] == ["A", "B"]
    assert [leg["replay"]["seed"] for leg in legs] == [duel["seed"], duel["seed"]]
    assert all(leg["participants"] == duel["participants"] for leg in legs)
    with sqlite3.connect(database) as db:
        first, second = db.execute(
            "SELECT side_a_json,side_b_json FROM pvp_confrontations WHERE id=?", (duel_id,)
        ).fetchone()
    reproduced = real_play_pair(root, json.loads(first), json.loads(second), duel["seed"])
    assert [json.loads(payload) for _, payload in reproduced] == [leg["replay"] for leg in legs]
    assert app.test_client().get(f"/api/matches/{legs[0]['id']}").status_code == 401
    with sqlite3.connect(database) as db:
        db.execute("UPDATE matches SET created_at='2000-01-01'")
    assert purge_replays(database, days=7, batch_size=10, dry_run=False)["purged"] == 2
    (after_purge,) = charlie.get(url).json["completed"]
    assert not any(leg["available"] for leg in after_purge["rounds"])
    assert after_purge["score_a"] == duel["score_a"]
    backup_database = tmp_path / "restored.sqlite3"
    backup_scheduler = tmp_path / "restored-scheduler.sqlite3"
    backup_root = tmp_path / "restored-runs"
    for source, destination in ((database, backup_database), (scheduler_path, backup_scheduler)):
        with sqlite3.connect(source) as source_db, sqlite3.connect(destination) as backup_db:
            source_db.backup(backup_db)
            assert backup_db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    shutil.copytree(root, backup_root)
    restored = create_app(
        database=backup_database,
        beta=True,
        secret_key="r" * 64,
        training_config=config_path,
        training_scheduler=backup_scheduler,
        training_root=backup_root,
    ).test_client()
    assert (
        restored.post(
            "/login", json={"username": "charlie", "password": "mot-de-passe-de-recette"}
        ).status_code
        == 200
    )
    assert restored.get(url).json["completed"] == [after_purge]
    restored_rounds = real_play_pair(
        backup_root, json.loads(first), json.loads(second), duel["seed"]
    )
    assert restored_rounds == reproduced
    with sqlite3.connect(database) as db:
        db.executemany(
            "INSERT INTO jobs(id,owner,status,completed_day) "
            "VALUES (?,'alice','completed',date('now'))",
            [(f"quota-{index}",) for index in range(19)],
        )
    assert (
        alice.post(url, json=query, headers=auth | {"Idempotency-Key": "quota"}).status_code == 409
    )
    assert alice.post(url, json=query, headers=auth).json["id"] == duel_id
