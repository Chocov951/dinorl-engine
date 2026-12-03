"""Publication evaluation queue uses doubles and never executes matches."""

import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.publication import (
    PublicationConflict,
    process_publication_evaluation,
    request_publication_evaluation,
)
from dinorl_engine.standalone.training_requests import TrainingRequests


def scores() -> dict[str, float]:
    return {
        name: 1.0 for name in ("random-legal-v1", "aggressive-v1", "prudent-v1", "opportunist-v1")
    }


def report(confrontations: int) -> dict[str, object]:
    games = confrontations * 2
    return {
        "suite": "publication",
        "games": games * 4,
        "scores": scores(),
        "opponents": {
            name: {"games": games, "wins": games, "draws": 0, "losses": 0, "score": 1.0}
            for name in scores()
        },
    }


def test_queued_evaluation_reuses_candidate_and_persists_immutable_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication._bound_config_hash", lambda *a, **k: config.sha256
    )
    run_id = "run-" + "a" * 32
    evidence = {
        "status": "candidate",
        "current_unit": 5,
        "previous_unit": 0,
        "checkpoint_sha256": "b" * 64,
        "previous_checkpoint_sha256": "c" * 64,
        "current_scores": scores(),
        "previous_scores": scores(),
    }
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.publication_candidate",
        lambda **kwargs: (
            evidence
            if kwargs["owner"] == "alice"
            else (_ for _ in ()).throw(PublicationConflict("owner"))
        ),
    )
    common = dict(requests=requests, scheduler=scheduler, root=tmp_path / "runs", config=config)
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance

    runtime = capture_runtime_provenance()
    monkeypatch.setattr(
        requests,
        "runtime_provenance",
        lambda *args, **kwargs: {**runtime, "lineage_verified": True},
    )
    request_publication_evaluation(owner="alice", run_id=run_id, unit=5, **common)
    request_publication_evaluation(owner="alice", run_id=run_id, unit=5, **common)
    with pytest.raises(PublicationConflict):
        request_publication_evaluation(owner="alice", run_id=run_id, unit=10, **common)
    with pytest.raises(PublicationConflict):
        request_publication_evaluation(owner="bob", run_id=run_id, unit=5, **common)
    calls = []
    assert (
        process_publication_evaluation(
            **common,
            evaluate=lambda path, seed, count: calls.append((path, seed, count)) or report(count),
        )
        == run_id
    )
    assert len(calls) == 1 and calls[0][2] == 200
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT status, report_json FROM player_publication_evaluations"
        ).fetchone()
    assert row[0] == "completed" and '"eligible"' in row[1]
    assert (
        process_publication_evaluation(**common, evaluate=lambda *args: pytest.fail("duplicate"))
        is None
    )
    with sqlite3.connect(requests.path) as db:
        assert db.execute(
            "SELECT owner,run_id,unit,status FROM player_snapshot_requests"
        ).fetchall() == [("alice", run_id, 5, "pending")]


def test_worker_prioritizes_a_queued_publication_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinorl_engine.standalone.training_worker import worker_cycle

    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    monkeypatch.setattr(
        "dinorl_engine.standalone.private_matches.process_one", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.process_publication_evaluation",
        lambda **kwargs: "run-test",
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.training_worker.run_pending_training",
        lambda *a, **k: pytest.fail("training must wait"),
    )
    result = worker_cycle(requests, scheduler, root=tmp_path / "runs", config=config)
    assert result["publication_evaluation"] == "run-test"


def test_evaluation_failure_is_retried_three_times_without_false_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run_id = "run-" + "a" * 32
    evidence = {
        "status": "candidate",
        "checkpoint_sha256": "b" * 64,
        "current_scores": scores(),
        "previous_scores": scores(),
    }
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.publication_candidate", lambda **kwargs: evidence
    )
    common = dict(requests=requests, scheduler=scheduler, root=tmp_path / "runs", config=config)
    request_publication_evaluation(owner="alice", run_id=run_id, unit=5, **common)
    for _ in range(3):
        process_publication_evaluation(**common, evaluate=lambda *args: {"scores": scores()})
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT status,attempts,report_json FROM player_publication_evaluations"
        ).fetchone()
        assert db.execute("SELECT COUNT(*) FROM player_snapshot_requests").fetchone()[0] == 0
    assert row == ("failed", 3, None)
    assert (
        process_publication_evaluation(**common, evaluate=lambda *args: pytest.fail("no retry"))
        is None
    )


def test_worker_processes_snapshot_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinorl_engine.standalone.training_worker import worker_cycle

    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    monkeypatch.setattr(
        "dinorl_engine.standalone.private_matches.process_one", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.process_snapshot_request",
        lambda **kwargs: "snapshot-test",
    )
    result = worker_cycle(requests, scheduler, root=tmp_path / "runs", config=config)
    assert result["snapshot"] == "snapshot-test"


def test_near_threshold_triggers_full_seed_stable_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = TrainingRequests(tmp_path / "web.sqlite3")
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication._bound_config_hash", lambda *a, **k: config.sha256
    )
    run_id = "run-" + "a" * 32
    evidence = {
        "status": "candidate",
        "checkpoint_sha256": "b" * 64,
        "current_scores": scores(),
        "previous_scores": scores(),
    }
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.publication_candidate", lambda **kwargs: evidence
    )
    common = dict(requests=requests, scheduler=scheduler, root=tmp_path / "runs", config=config)
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance

    runtime = capture_runtime_provenance()
    monkeypatch.setattr(
        requests,
        "runtime_provenance",
        lambda *args, **kwargs: {**runtime, "lineage_verified": True},
    )
    request_publication_evaluation(owner="alice", run_id=run_id, unit=5, **common)
    calls = []

    def evaluate(path: Path, seed: int, count: int) -> dict[str, object]:
        calls.append((seed, count))
        result = report(count)
        if count == 200:
            result["scores"]["random-legal-v1"] = 0.86  # type: ignore[index]
            result["opponents"]["random-legal-v1"].update(  # type: ignore[index,union-attr]
                wins=344, losses=56, score=0.86
            )
        return result

    process_publication_evaluation(**common, evaluate=evaluate)
    assert calls == [(config.evaluation_seed, 200), (config.evaluation_seed, 400)]
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT status, report_json FROM player_publication_evaluations"
        ).fetchone()
    assert row[0] == "completed" and '"eligible"' in row[1]
