"""RL-L9 worker boundary and restart contracts."""

from __future__ import annotations

from pathlib import Path

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.worker import SingleWorker
from dinorl_engine.rl.rewards.decision_controller import DecisionBotError


def test_worker_debits_only_a_completed_unit_and_requeues_after_os_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")
    job = store.submit_training(owner_id="a", run_id="r", budget_units=2, key="k")
    worker = SingleWorker(store)

    assert worker.run_once(lambda _: "unit-1") == job
    assert store.status(job)["validated_units"] == 1
    assert worker.run_once(lambda _: (_ for _ in ()).throw(OSError("temporary"))) == job
    assert store.status(job)["validated_units"] == 1


def test_programmed_bot_failure_keeps_prior_debits_and_releases_next_unit(tmp_path: Path) -> None:
    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    worker = SingleWorker(store)
    assert worker.run_once(lambda _: "unit-1", training_only=True) == job
    version_id = "botv-" + "a" * 32

    def broken(_: str) -> str:
        raise DecisionBotError(version_id, "REWARD_RUNTIME_DIVISION")

    assert worker.run_once(broken, training_only=True) == job
    status = store.status(job)
    assert status["status"] == "failed"
    assert status["validated_units"] == status["released_units"] == 1
    assert status["failure_code"] == f"DECISION_RUNTIME_BOT:{version_id}:REWARD_RUNTIME_DIVISION"
