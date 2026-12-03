"""Runtime provenance must change when engine, training or reward code changes."""

from pathlib import Path

from dinorl_engine.rl.training.provenance import capture_runtime_provenance, provenance_sha256


def test_player_configuration_identity_survives_storage_relocation(tmp_path: Path) -> None:
    from dataclasses import replace

    from dinorl_engine.rl.orchestration.player_ppo import player_config_sha256
    from dinorl_engine.rl.s6_config import S6Config

    original = S6Config.load(Path("configs/rl/s6.yaml"))
    moved = replace(
        original,
        starter_directory=tmp_path / "starter",
        beta_validation_pool=tmp_path / "pool.json",
        output_directory=tmp_path / "output",
    )
    assert original.sha256 != moved.sha256
    assert player_config_sha256(original) == player_config_sha256(moved)
    assert player_config_sha256(original) != player_config_sha256(
        replace(moved, starter_weights_sha256="0" * 64)
    )


def test_runtime_provenance_covers_worker_and_evaluation_dispatch() -> None:
    runtime = capture_runtime_provenance()
    files = runtime["files"]
    assert isinstance(files, dict)
    for path in (
        "src/dinorl_engine/standalone/training_requests.py",
        "src/dinorl_engine/standalone/training_worker.py",
        "src/dinorl_engine/standalone/checkpoint_evaluations.py",
        "src/dinorl_engine/standalone/publication.py",
        "src/dinorl_engine/rl/orchestration/player_worker.py",
        "src/dinorl_engine/rl/orchestration/ledger.py",
    ):
        assert path in files


def test_runtime_provenance_is_deterministic_and_binds_source_files(tmp_path: Path) -> None:
    package = tmp_path / "src" / "dinorl_engine"
    for relative in (
        "core/engine.py",
        "controllers/scripted.py",
        "match/replay.py",
        "rl/env/observation.py",
        "rl/rewards/runtime.py",
        "rl/training/unit.py",
        "rl/policies/local_mlp_v2.py",
        "rl/evaluation/match.py",
        "rl/orchestration/player_ppo.py",
        "rl/orchestration/player_worker.py",
        "rl/orchestration/ledger.py",
        "rl/orchestration/database.py",
        "rl/orchestration/worker.py",
        "standalone/training_requests.py",
        "standalone/training_worker.py",
        "standalone/checkpoint_evaluations.py",
        "standalone/publication.py",
        "rl/s6.py",
        "rl/s6_config.py",
        "rl/versions.py",
        "rl/contracts.py",
        "rl/s5c/a3.py",
        "rl/s5c/evidence.py",
    ):
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    map_path = tmp_path / "fixtures" / "maps" / "arena_mvp_v1.json"
    map_path.parent.mkdir(parents=True)
    map_path.write_text("{}", encoding="utf-8")
    first = capture_runtime_provenance(repository=tmp_path)
    assert capture_runtime_provenance(repository=tmp_path) == first
    before = provenance_sha256(first)
    (package / "rl" / "rewards" / "runtime.py").write_text("changed", encoding="utf-8")
    assert provenance_sha256(capture_runtime_provenance(repository=tmp_path)) != before
    updated = capture_runtime_provenance(repository=tmp_path)
    (package / "standalone" / "training_worker.py").write_text("changed", encoding="utf-8")
    assert provenance_sha256(capture_runtime_provenance(repository=tmp_path)) != provenance_sha256(
        updated
    )


def test_new_training_freezes_runtime_and_rejects_changed_runtime(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    import sqlite3

    import pytest

    from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    requests = TrainingRequests(path)
    run = str(
        requests.submit(
            owner="alice", agent_id="agent", seed=20, units=1, key="key", config_sha256="a" * 64
        )["run_id"]
    )
    recorded = requests.runtime_provenance(run, verify_current=True)
    assert recorded is not None and recorded["format"] == "player-runtime-provenance-v2"
    monkeypatch.setattr(
        "dinorl_engine.rl.training.provenance.capture_runtime_provenance",
        lambda: {"format": "changed"},
    )
    with pytest.raises(RequestConflict, match="runtime"):
        requests.runtime_provenance(run, verify_current=True)


def test_checkpoint_runtime_matches_request_and_legacy_is_readable(tmp_path: Path) -> None:
    import sqlite3

    from dinorl_engine.standalone.training_requests import TrainingRequests

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    requests = TrainingRequests(path)
    run = str(
        requests.submit(
            owner="alice", agent_id="agent", seed=20, units=1, key="key", config_sha256="a" * 64
        )["run_id"]
    )
    frozen = requests.runtime_provenance(run)
    assert frozen is not None
    runtime = {key: value for key, value in frozen.items() if key != "lineage_verified"}
    assert requests.checkpoint_runtime_matches(run, {})
    assert requests.checkpoint_runtime_matches(run, {"runtime_provenance": runtime})
    assert not requests.checkpoint_runtime_matches(run, {"runtime_provenance": {}})
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    settings = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig()).to_mapping()
    assert requests.checkpoint_runtime_matches(run, {"player_training_config": settings})
    settings["reward_source"] = "tampered"
    assert not requests.checkpoint_runtime_matches(run, {"player_training_config": settings})


def test_runtime_change_during_unit_prevents_checkpoint_and_debit(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    import pytest

    from dinorl_engine.rl.training.provenance import PlayerRuntimeMismatch
    from dinorl_engine.rl.training.runner import AtomicPPOUnitRunner

    runner = object.__new__(AtomicPPOUnitRunner)
    runner._model = object()
    runner._environment = object()
    runner._recovery_metadata = None
    monkeypatch.setattr(
        "dinorl_engine.rl.training.runner.train_one_unit", lambda *a, **k: SimpleNamespace()
    )

    def changed() -> None:
        raise PlayerRuntimeMismatch("runtime changed during unit")

    with pytest.raises(PlayerRuntimeMismatch):
        runner.run_unit(unit_id="unit-1", sequence=1, pre_commit=changed)


def test_committed_unit_contains_frozen_runtime(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from dinorl_engine.rl.training.runner import AtomicPPOUnitRunner

    captured = {}
    runner = object.__new__(AtomicPPOUnitRunner)
    runner._model = object()
    runner._environment = object()
    runner._run_id = "run-test"
    runner._configuration = SimpleNamespace(
        backend=SimpleNamespace(value="dummy"), n_envs=2, seed=20
    )
    runner._recovery_metadata = None
    runner._store = SimpleNamespace(commit_json_state=lambda **kw: captured.update(kw) or object())
    runner._ledger = SimpleNamespace(debit_validated_unit=lambda **kw: True)
    monkeypatch.setattr(
        "dinorl_engine.rl.training.runner.train_one_unit",
        lambda *a, **k: SimpleNamespace(metrics=object()),
    )
    monkeypatch.setattr("dinorl_engine.rl.training.runner._metrics_mapping", lambda _: {})
    monkeypatch.setattr(
        "dinorl_engine.rl.training.runner.export_vector_recovery_state", lambda _: []
    )
    monkeypatch.setattr("dinorl_engine.rl.training.runner.capture_process_rng_state", lambda: {})
    provenance = {"format": "player-runtime-provenance-v2", "files": {"engine.py": "a" * 64}}
    settings = {"reward_source": "program", "ppo": {"gamma": 0.9}}
    runner.run_unit(
        unit_id="unit-1", sequence=1, recovery_provenance=provenance, recovery_settings=settings
    )
    assert captured["state"]["runtime_provenance"] == provenance
    assert captured["state"]["player_training_config"] == settings


def test_branch_rejects_tampered_parent_runtime(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    requests = TrainingRequests(path)
    parent = requests.submit(
        owner="alice", agent_id="agent", seed=20, units=1, key="parent", config_sha256="a" * 64
    )["run_id"]
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE player_training_requests SET settled_units=1, "
            "runtime_provenance_json='{}' WHERE run_id=?",
            (parent,),
        )
    with pytest.raises(RequestConflict, match="runtime"):
        requests.submit(
            owner="alice",
            agent_id="agent",
            seed=20,
            units=1,
            key="child",
            config_sha256="a" * 64,
            parent_run_id=str(parent),
            parent_unit=1,
            parent_sha256="b" * 64,
        )


def test_legacy_provenance_remains_readable_but_branch_does_not_invent_full_lineage(
    tmp_path: Path,
) -> None:
    import json
    import sqlite3

    from dinorl_engine.standalone.training_requests import TrainingRequests

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY,owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent','alice')")
    requests = TrainingRequests(path)
    parent = requests.submit(
        owner="alice", agent_id="agent", seed=20, units=1, key="parent", config_sha256="a" * 64
    )["run_id"]
    old = capture_runtime_provenance(legacy_v1=True)
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE player_training_requests SET settled_units=1, runtime_provenance_json=?, "
            "runtime_provenance_sha256=?, runtime_lineage_verified=1 WHERE run_id=?",
            (json.dumps(old), provenance_sha256(old), parent),
        )
    assert requests.runtime_provenance(str(parent), verify_current=True) == {
        **old,
        "lineage_verified": True,
    }
    child = requests.submit(
        owner="alice",
        agent_id="agent",
        seed=20,
        units=1,
        key="child",
        config_sha256="a" * 64,
        parent_run_id=str(parent),
        parent_unit=1,
        parent_sha256="b" * 64,
    )["run_id"]
    lineage = requests.runtime_provenance(str(child), verify_current=True)
    assert lineage is not None and lineage["lineage_verified"] is False
