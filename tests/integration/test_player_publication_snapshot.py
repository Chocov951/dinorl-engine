"""Automatic player snapshots with synthetic evidence and real safe export."""

import json
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from dinorl_engine.rl.artifacts.snapshots import load_published_policy
from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.evaluation.player_publication import (
    deterministic_candidate,
)
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.rl.training.unit import create_maskable_ppo
from dinorl_engine.standalone.publication import (
    PublicationConflict,
    process_publication_evaluation,
    process_snapshot_request,
    request_publication_evaluation,
)
from dinorl_engine.standalone.training_requests import TrainingRequests


def suite(kind: str, random_games: int, bot_games: int) -> dict[str, object]:
    counts = {
        "random-legal-v1": random_games,
        "aggressive-v1": bot_games,
        "prudent-v1": bot_games,
        "opportunist-v1": bot_games,
    }
    return {
        "suite": kind,
        "games": sum(counts.values()),
        "scores": {name: 1.0 for name in counts},
        "opponents": {
            name: {"wins": count, "draws": 0, "losses": 0, "games": count, "score": 1.0}
            for name, count in counts.items()
        },
    }


def test_snapshot_lineage_reads_owned_frozen_parent(tmp_path: Path) -> None:
    from dinorl_engine.standalone.publication import _checkpoint_lineage

    requests = TrainingRequests(tmp_path / "web.sqlite3")
    with sqlite3.connect(requests.path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    run = str(
        requests.submit(
            owner="alice", agent_id="agent", seed=20, units=1, key="key", config_sha256="a" * 64
        )["run_id"]
    )
    assert _checkpoint_lineage(requests, owner="alice", run_id=run) == {
        "parent_checkpoint_id": None,
        "parent_checkpoint_sha256": None,
    }
    parent = "run-" + "b" * 32
    with sqlite3.connect(requests.path) as db:
        db.execute(
            "UPDATE player_training_requests SET parent_run_id=?,parent_unit=5,"
            "parent_sha256=? WHERE run_id=?",
            (parent, "c" * 64, run),
        )
    assert _checkpoint_lineage(requests, owner="alice", run_id=run) == {
        "parent_checkpoint_id": parent + "-unit-5",
        "parent_checkpoint_sha256": "c" * 64,
    }
    with pytest.raises(PublicationConflict):
        _checkpoint_lineage(requests, owner="bob", run_id=run)


def test_automatic_snapshot_is_safe_owner_bound_and_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication._checkpoint_lineage",
        lambda *a, **k: {"parent_checkpoint_id": None, "parent_checkpoint_sha256": None},
    )
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication._bound_config_hash", lambda *a, **k: config.sha256
    )
    run_id = "run-" + "a" * 32
    records = [
        {
            "unit": unit,
            "status": "completed",
            "checkpoint_sha256": digest * 64,
            "evaluation": suite("deterministic", 400, 4),
        }
        for unit, digest in ((0, "a"), (5, "b"))
    ]
    candidate = deterministic_candidate(records, base=0, reserved=5, unit=5)
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.publication_candidate",
        lambda **kwargs: (
            candidate
            if kwargs["owner"] == "alice"
            else (_ for _ in ()).throw(PublicationConflict("owner"))
        ),
    )
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance

    runtime = capture_runtime_provenance()
    monkeypatch.setattr(
        requests,
        "runtime_provenance",
        lambda *args, **kwargs: {**runtime, "lineage_verified": True},
    )
    common = dict(requests=requests, scheduler=scheduler, root=tmp_path / "runs", config=config)
    request_publication_evaluation(owner="alice", run_id=run_id, unit=5, **common)
    assert (
        process_publication_evaluation(
            **common, evaluate=lambda path, seed, count: suite("publication", count * 2, count * 2)
        )
        == run_id
    )
    with sqlite3.connect(requests.path) as db:
        ((snapshot_id, status),) = db.execute(
            "SELECT snapshot_id,status FROM player_snapshot_requests WHERE owner='alice'"
        ).fetchall()
        assert status == "pending"
        (original,) = db.execute(
            "SELECT report_json FROM player_publication_evaluations"
        ).fetchone()
        altered = dict(json.loads(original), evaluation_seed=config.evaluation_seed + 1)
        db.execute(
            "UPDATE player_publication_evaluations SET report_json=?", (json.dumps(altered),)
        )

    assert (
        process_snapshot_request(
            **common,
            load_policy=lambda *args: pytest.fail("tampered evaluation must not load a policy"),
        )
        == snapshot_id
    )
    with sqlite3.connect(requests.path) as db:
        assert db.execute("SELECT status,attempts FROM player_snapshot_requests").fetchone() == (
            "pending",
            1,
        )
        db.execute("UPDATE player_publication_evaluations SET report_json=?", (original,))
    env = DinoRLSingleAgentEnv(seed=20)
    model = create_maskable_ppo(env, seed=20, architecture=LocalMLPV2Architecture.COMPACT)
    try:
        from dinorl_engine.rl.artifacts import snapshots

        original_update = snapshots._update_registry
        calls = []

        def interrupt_after_commit(*args: object, **kwargs: object) -> None:
            calls.append(1)
            if len(calls) == 2:
                raise SystemExit("simulated interruption after snapshot commit")
            original_update(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(snapshots, "_update_registry", interrupt_after_commit)
        with pytest.raises(SystemExit):
            process_snapshot_request(**common, load_policy=lambda path, seed: (env, model))
        assert (tmp_path / "runs" / "snapshots" / snapshot_id / "weights.safetensors").is_file()
        monkeypatch.setattr(snapshots, "_update_registry", original_update)
        assert (
            process_snapshot_request(**common, load_policy=lambda path, seed: (env, model))
            == snapshot_id
        )
        directory = tmp_path / "runs" / "snapshots" / snapshot_id
        loaded_env, loaded = load_published_policy(directory, seed=20)
        try:
            assert loaded is not None
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            assert manifest["owner_id"] == "alice"
            assert manifest["source_checkpoint_id"] == f"{run_id}-unit-5"
            assert manifest["schema_version"] == "2.0.0"
            assert manifest["source_parent_checkpoint_id"] is None
        finally:
            loaded_env.close()
        restored = tmp_path / "restored" / "snapshots"
        shutil.copytree(directory.parent, restored)
        restored_env, restored_model = load_published_policy(restored / snapshot_id, seed=20)
        try:
            assert restored_model is not None
        finally:
            restored_env.close()
        from dinorl_engine.standalone.private_matches import play_published_snapshot

        calls = []
        monkeypatch.setattr(
            "dinorl_engine.rl.evaluation.match.run_evaluation_game",
            lambda *args, **kwargs: (
                calls.append(kwargs)
                or SimpleNamespace(
                    replay={"events": []},
                    outcomes=SimpleNamespace(wins=1, losses=0),
                    record={"terminal_reason": "ko"},
                )
            ),
        )
        arguments = dict(
            snapshot_id=snapshot_id,
            owner="alice",
            run_id=run_id,
            unit=5,
            evaluation_sha256=manifest["files"]["evaluation.json"],
            checkpoint_sha256="b" * 64,
            opponent="random-legal-v1",
            seed=20,
            training_seed=20,
        )
        result, _ = play_published_snapshot(tmp_path / "runs", **arguments)
        assert result["winner"] == "A" and calls[0]["deterministic"] is False
        with pytest.raises(ValueError):
            play_published_snapshot(tmp_path / "runs", **(arguments | {"owner": "bob"}))
        from dinorl_engine.standalone.official_matches import play_official_pair

        def fake_official_game(model: object, specification: object, **kwargs: object) -> object:
            return SimpleNamespace(
                replay={
                    "events": [],
                    "first_actor": specification.first_actor.name,
                    "seed": 42,
                    "map_id": "arena_mvp_v1",
                },
                outcomes=SimpleNamespace(wins=1, draws=0, losses=0),
                record={"terminal_reason": "ko"},
            )

        monkeypatch.setattr(
            "dinorl_engine.rl.evaluation.match.run_evaluation_game", fake_official_game
        )
        official = play_official_pair(tmp_path / "runs", **(arguments | {"opponent": "prudent-v1"}))
        assert [result["first_actor"] for result, _ in official] == ["A", "B"]
    finally:
        env.close()
    with sqlite3.connect(requests.path) as db:
        assert db.execute("SELECT status FROM player_snapshot_requests").fetchone() == (
            "completed",
        )
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
        db.execute(
            "INSERT INTO player_training_requests "
            "(run_id,owner,agent_id,seed,units,request_key,budget_day,status) "
            "VALUES (?,'alice','agent',20,5,'legacy','2026-01-01','dispatched')",
            (run_id,),
        )
    from dinorl_engine.standalone.pvp_publications import Publications, initialize

    initialize(requests.path)
    publications = Publications(requests, scheduler, tmp_path / "runs", config)
    assert publications.import_legacy() == snapshot_id
    assert publications.import_legacy() is None
    with sqlite3.connect(requests.path) as db:
        assert db.execute("SELECT id,owner,unit,status FROM pvp_publications").fetchone() == (
            snapshot_id,
            "alice",
            5,
            "published",
        )
