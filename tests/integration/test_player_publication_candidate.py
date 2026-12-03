"""Owner and checkpoint provenance for publication, with no real games or PPO."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.checkpoint_evaluations import (
    begin_checkpoint_evaluation,
    finish_checkpoint_evaluation,
)
from dinorl_engine.standalone.publication import (
    PublicationConflict,
    publication_candidate,
    request_publication_evaluation,
)
from dinorl_engine.standalone.training_requests import TrainingRequests


def report(random_wins: int = 400) -> dict[str, object]:
    opponents = {}
    for name, games in (
        ("random-legal-v1", 400),
        ("aggressive-v1", 4),
        ("prudent-v1", 4),
        ("opportunist-v1", 4),
    ):
        wins = random_wins if name == "random-legal-v1" else games
        opponents[name] = {
            "wins": wins,
            "draws": 0,
            "losses": games - wins,
            "games": games,
            "score": wins / games,
        }
    return {
        "suite": "deterministic",
        "games": 412,
        "opponents": opponents,
        "scores": {name: result["score"] for name, result in opponents.items()},
    }


def test_candidate_binds_both_reports_to_owned_billed_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    path = tmp_path / "web.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        db.execute("INSERT INTO player_agents VALUES ('agent', 'alice')")
    requests = TrainingRequests(path)
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    run = requests.submit(
        owner="alice", agent_id="agent", seed=20, units=10, key="one", config_sha256=config.sha256
    )["run_id"]
    requests.dispatch_one(scheduler)
    monkeypatch.setattr(
        scheduler,
        "status",
        lambda job: {
            "owner_id": "alice",
            "run_id": run,
            "validated_units": 5,
            "reserved_units": 10,
        },
    )

    class FakeBridge:
        def __init__(self, directory: Path, **kwargs: object) -> None:
            self.metadata = kwargs["metadata"]
            self.units_path = directory / "recovery" / "units"
            self.recovery = self
            self.ledger = self

        def _read_record(self, path: Path) -> object:
            return SimpleNamespace(
                sequence=5,
                state={"run_id": run, "metadata": self.metadata},
                files={"model.zip": "b" * 64},
                directory=path,
            )

        def has_debit(self, **kwargs: object) -> bool:
            return True

    monkeypatch.setattr("dinorl_engine.standalone.publication.PPORecoveryBridge", FakeBridge)
    args = dict(
        requests=requests,
        scheduler=scheduler,
        root=tmp_path / "runs",
        config=config,
        run_id=str(run),
        unit=5,
    )
    assert publication_candidate(owner="alice", **args)["status"] == "not_evaluated"
    for unit, digest in ((0, config.starter_weights_sha256), (5, "b" * 64)):
        begin_checkpoint_evaluation(path, run_id=str(run), unit=unit, checkpoint_sha256=digest)
        finish_checkpoint_evaluation(
            path,
            run_id=str(run),
            unit=unit,
            checkpoint_sha256=digest,
            evaluation=report(random_wins=359 if unit == 5 else 360),
        )
        if unit == 0:
            assert publication_candidate(owner="alice", **args)["status"] == "not_evaluated"
    assert publication_candidate(owner="alice", **args)["status"] == "not_eligible"
    with pytest.raises(PublicationConflict, match="no consecutive passing diagnostics"):
        request_publication_evaluation(owner="alice", **args)
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE player_checkpoint_evaluations SET report_json=? WHERE run_id=? AND unit=5",
            (json.dumps(report(random_wins=360)), run),
        )
    candidate = publication_candidate(owner="alice", **args)
    assert candidate["status"] == "candidate" and candidate["checkpoint_sha256"] == "b" * 64
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance

    captured = capture_runtime_provenance()
    monkeypatch.setattr(
        "dinorl_engine.rl.training.provenance.capture_runtime_provenance",
        lambda: {"format": "changed"},
    )
    with pytest.raises(PublicationConflict, match="runtime"):
        publication_candidate(owner="alice", **args)
    monkeypatch.setattr(
        "dinorl_engine.rl.training.provenance.capture_runtime_provenance", lambda: captured
    )
    with pytest.raises(PublicationConflict):
        publication_candidate(owner="bob", **args)
    monkeypatch.setattr(FakeBridge, "has_debit", lambda self, **kwargs: False)
    with pytest.raises(PublicationConflict):
        publication_candidate(owner="alice", **args)
