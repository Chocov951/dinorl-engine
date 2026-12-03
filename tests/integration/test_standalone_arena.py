import hashlib
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app, pvp_matches
from dinorl_engine.standalone.accounts import create_account
from dinorl_engine.standalone.jobs import JobStore
from dinorl_engine.standalone.pvp_publications import contract_digest, weights_path
from dinorl_engine.standalone.retention import purge_replays
from dinorl_engine.standalone.training_requests import TrainingRequests
from dinorl_engine.standalone.training_worker import worker_cycle


@pytest.fixture
def arena_beta(tmp_path):
    database = tmp_path / "web.sqlite3"
    scheduler = tmp_path / "scheduler.sqlite3"
    root = tmp_path / "runs"
    config = Path("configs/rl/s6.yaml")
    app = create_app(
        database=database,
        beta=True,
        secret_key="a" * 64,
        training_config=config,
        training_scheduler=scheduler,
        training_root=root,
    )
    accounts = {}
    for index, owner in enumerate(("alice", "bob", "charlie")):
        create_account(database, owner, "mot-de-passe-de-recette")
        client = app.test_client()
        token = client.post(
            "/login", json={"username": owner, "password": "mot-de-passe-de-recette"}
        ).json["csrf"]
        headers = {"X-CSRF-Token": token}
        assert client.post("/api/agents", json={"name": owner}, headers=headers).status_code == 201
        identity = "snapshot-" + str(index) * 32
        accounts[owner] = client, headers, identity
    with sqlite3.connect(database) as db:
        for owner, (_, _, identity) in accounts.items():
            if owner == "charlie":
                continue
            artifact = weights_path(root, identity)
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"fixture")
            db.execute(
                "INSERT INTO pvp_publications "
                "(id,owner,agent_id,run_id,unit,checkpoint_sha256,status,"
                "weights_sha256,contract_sha256) "
                "SELECT ?,owner,id,'run-test',1,?,'published',?,? FROM player_agents WHERE owner=?",
                (
                    identity,
                    "a" * 64,
                    hashlib.sha256(b"fixture").hexdigest(),
                    contract_digest(),
                    owner,
                ),
            )
    return app, database, scheduler, root, config, accounts


def test_arena_crown_ownership_and_empty_state(arena_beta):
    app, _, _, _, _, accounts = arena_beta
    alice, auth, publication = accounts["alice"]
    bob, _, other = accounts["bob"]
    assert app.test_client().get("/api/arena").status_code == 401
    assert alice.get("/api/arena").json["master"] is None
    assert (
        alice.post("/api/arena/claim", headers=auth, json={"publication": other}).status_code == 409
    )
    assert (
        alice.post("/api/arena/claim", headers=auth, json={"publication": publication}).status_code
        == 201
    )
    master = bob.get("/api/arena").json["master"]
    assert master["participant"]["player"] == "alice"
    assert master["defenses"] == master["wins"] == master["draws"] == 0


def test_concurrent_claim_and_inactive_master(arena_beta):
    _, db_path, _, root, _, accounts = arena_beta
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = [
            pool.submit(
                client.post, "/api/arena/claim", headers=auth, json={"publication": version}
            )
            for client, auth, version in (accounts["alice"], accounts["bob"])
        ]
    assert sorted(result.result().status_code for result in responses) == [201, 409]
    client, _, _ = accounts["charlie"]
    master = client.get("/api/arena").json["master"]["participant"]["player"]
    other = "bob" if master == "alice" else "alice"
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE accounts SET active=0 WHERE username=?", (master,))
    assert client.get("/api/arena").json["master"] is None
    opponent, headers, version = accounts[other]
    artifact = weights_path(root, version)
    artifact.write_bytes(b"altered")
    assert (
        opponent.post(
            "/api/arena/claim", headers=headers, json={"publication": version}
        ).status_code
        == 409
    )
    artifact.write_bytes(b"fixture")
    assert (
        opponent.post(
            "/api/arena/claim", headers=headers, json={"publication": version}
        ).status_code
        == 201
    )
    with sqlite3.connect(db_path) as db:
        assert db.execute(
            "SELECT COUNT(*) FROM arena_reigns WHERE ended_at IS NULL"
        ).fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM arena_reigns").fetchone() == (2,)


def test_defenses_and_transfer_use_frozen_pairs_atomically(arena_beta, monkeypatch, tmp_path):
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.s6_config import S6Config

    app, db_path, scheduler_path, root, config_path, accounts = arena_beta
    alice, alice_auth, crown = accounts["alice"]
    bob, bob_auth, challenger = accounts["bob"]
    observer, _, _ = accounts["charlie"]
    reign = alice.post("/api/arena/claim", headers=alice_auth, json={"publication": crown}).json[
        "reign"
    ]
    endpoint = "/api/arena/challenges"
    auth = bob_auth | {"Idempotency-Key": "test-key"}
    assert (
        alice.post(
            endpoint,
            headers=alice_auth | {"Idempotency-Key": "self"},
            json={"publication": crown, "reign": reign},
        ).status_code
        == 409
    )
    for bad in (
        {"publication": crown, "reign": reign},
        {"publication": challenger, "reign": reign + 1},
    ):
        assert bob.post(endpoint, headers=auth, json=bad).status_code == 409
    assert b'href="#arene"' in bob.get("/").data
    assert b'href="#private"' not in bob.get("/").data

    requests = TrainingRequests(db_path)
    scheduler = OrchestrationStore(scheduler_path)
    config = S6Config.load(config_path)
    for index, (winners, scores) in enumerate(
        (
            (["A", "B", None, "A", "B", "B"], (2.5, 3.5)),
            (["A", "B", "draw", "draw", "B", "A"], (3, 3)),
            (["A", "A", None, "A", "B", "B"], (3.5, 2.5)),
        )
    ):
        auth = bob_auth | {"Idempotency-Key": f"challenge-{index}"}
        payload = {"publication": challenger, "reign": reign}
        queued = bob.post(endpoint, headers=auth, json=payload)
        assert queued.status_code == 202
        challenge = queued.json["id"]
        assert bob.post(endpoint, headers=auth, json=payload).json["id"] == challenge
        assert (
            bob.post(
                endpoint, headers=auth | {"Idempotency-Key": "concurrent"}, json=payload
            ).status_code
            == 409
        )
        with sqlite3.connect(db_path) as db:
            (seeds_json,) = db.execute(
                "SELECT seeds_json FROM arena_challenges WHERE id=?", (challenge,)
            ).fetchone()
            db.execute("UPDATE jobs SET created_at='2000-01-01' WHERE id=?", (challenge,))
        assert JobStore(db_path).recover_stale() == 0
        seeds = json.loads(seeds_json)
        assert len(set(seeds)) == 3

        calls = []

        def fake_pair(root, a, b, seed, *, calls=calls, seeds=seeds, winners=winners):
            assert a["id"] == challenger and b["id"] == crown
            calls.append(seed)
            offset = 2 * seeds.index(seed)
            return [
                (
                    {"winner": winners[offset + leg], "first_actor": side},
                    json.dumps({"seed": seed, "first_actor": side}).encode(),
                )
                for leg, side in enumerate(("A", "B"))
            ]

        monkeypatch.setattr(pvp_matches, "play_pair", fake_pair)

        def tick(progress=None):
            return worker_cycle(requests, scheduler, root=root, config=config, progress=progress)

        if index == 0:

            def interrupted(done, total):
                assert total == 6
                if done == 3:
                    raise OSError("Interruption de recette")

            assert tick(interrupted)["arena"] == challenge
            assert observer.get("/api/arena").json["completed"] == []
            assert bob.get("/api/arena").json["master"]["defenses"] == 0
            with sqlite3.connect(db_path) as db:
                assert db.execute("SELECT COUNT(*) FROM arena_rounds").fetchone() == (0,)
            assert calls == seeds[:2]
            calls.clear()
        assert tick()["arena"] == challenge
        assert calls == seeds
        state = observer.get("/api/arena").json
        outcome = state["completed"][0]
        assert outcome["id"] == challenge
        assert (outcome["score_a"], outcome["score_b"]) == scores
        assert outcome["transferred"] == (index == 2)
        assert [leg["seed"] for leg in outcome["rounds"]] == [
            seed for seed in seeds for _ in (1, 2)
        ]
        assert [leg["leg"] for leg in outcome["rounds"]] == [1, 2] * 3
        assert len({leg["id"] for leg in outcome["rounds"]}) == 6
        master = state["master"]
        assert master["participant"]["player"] == ("bob" if index == 2 else "alice")
        assert (master["defenses"], master["wins"], master["draws"]) == [
            (1, 1, 0),
            (2, 1, 1),
            (0, 0, 0),
        ][index]
    assert observer.get("/api/matches").json == []
    assert len(alice.get("/api/matches").json) == len(bob.get("/api/matches").json) == 3
    round_url = "/api/matches/" + outcome["rounds"][0]["id"]
    assert app.test_client().get(round_url).status_code == 401
    assert observer.get(round_url).json["participants"] == outcome["participants"]
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO jobs(id,owner,status) VALUES ('private-fixture','alice','completed')"
        )
        db.execute("UPDATE matches SET created_at='2000-01-01'")
    assert observer.get("/api/matches/private-fixture").status_code == 404
    assert purge_replays(db_path, days=7, batch_size=25, dry_run=False)["purged"] == 18
    assert observer.get(round_url).json["replay"] is None

    restored_db = tmp_path / "restored.sqlite3"
    with sqlite3.connect(db_path) as source, sqlite3.connect(restored_db) as destination:
        source.backup(destination)
        assert destination.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    restored_runs = tmp_path / "restored-runs"
    shutil.copytree(root, restored_runs)
    restored = create_app(
        database=restored_db,
        beta=True,
        secret_key="r" * 64,
        training_config=config_path,
        training_scheduler=tmp_path / "restored-scheduler.sqlite3",
        training_root=restored_runs,
    ).test_client()
    assert (
        restored.post(
            "/login", json={"username": "charlie", "password": "mot-de-passe-de-recette"}
        ).status_code
        == 200
    )
    assert restored.get("/api/arena").json == observer.get("/api/arena").json
