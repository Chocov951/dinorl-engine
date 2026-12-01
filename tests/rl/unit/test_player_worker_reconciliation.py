from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.player_worker import ReconciliationError, next_unit


def test_invalid_reward_fails_once_and_releases_untrained_budget(tmp_path: Path) -> None:
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit
    from dinorl_engine.rl.rewards.runtime import RewardRuntimeError

    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = scheduler.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="key")

    def fail(job_id: str, unit: int) -> None:
        raise RewardRuntimeError("REWARD_RUNTIME_DIVISION", "division by zero")

    assert (
        run_player_unit(
            scheduler,
            recovery_sequence=lambda _: 0,
            train=fail,
            reconcile=lambda *_: pytest.fail("must not debit"),
        )
        == job
    )
    status = scheduler.status(job)
    assert status["status"] == "failed"
    assert status["validated_units"] == 0
    assert status["released_units"] == 2
    assert status["failure_code"] == "REWARD_RUNTIME_DIVISION"


def test_recovers_committed_but_unreported_unit() -> None:
    assert next_unit(validated=2, recovered=3, reserved=5) == ("reconcile", 3)
    assert next_unit(validated=3, recovered=3, reserved=5) == ("train", 4)
    assert next_unit(validated=5, recovered=5, reserved=5) == ("complete", 5)


def test_continuation_counts_only_units_after_the_parent_checkpoint() -> None:
    from dinorl_engine.rl.orchestration.player_worker import continuation_sequence

    assert continuation_sequence(parent_unit=25, recovered_unit=25) == 0
    assert continuation_sequence(parent_unit=25, recovered_unit=28) == 3
    with pytest.raises(ReconciliationError):
        continuation_sequence(parent_unit=25, recovered_unit=24)
    with pytest.raises(ReconciliationError):
        continuation_sequence(parent_unit=True, recovered_unit=25)


@pytest.mark.parametrize(
    "validated,recovered,reserved", [(2, 1, 5), (1, 3, 5), (3, 4, 3), (-1, 0, 5), (0, 0, 0)]
)
def test_refuses_inconsistent_recovery(validated: int, recovered: int, reserved: int) -> None:
    with pytest.raises(ReconciliationError):
        next_unit(validated=validated, recovered=recovered, reserved=reserved)


def test_reconciles_committed_unit_without_running_training(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    calls: list[int] = []
    reconciled: list[int] = []
    result = run_player_unit(
        store,
        recovery_sequence=lambda _: 1,
        train=lambda _, unit: calls.append(unit),
        reconcile=lambda _, unit: reconciled.append(unit),
    )
    assert result == job
    assert calls == []
    assert reconciled == [1]
    assert store.status(job)["validated_units"] == 1


def test_last_attempt_reconciles_unit_committed_before_io_failure(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    for _ in range(2):
        assert store.claim_next() == job
        store.technical_failure(job, "IO_ERROR")
    recovered = 0
    reconciled = []

    def commit_then_fail(_job: str, unit: int) -> None:
        nonlocal recovered
        recovered = unit
        raise OSError("after checkpoint publication")

    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: recovered,
            train=commit_then_fail,
            reconcile=lambda _, unit: reconciled.append(unit),
        )
        == job
    )
    assert reconciled == [1]
    assert store.status(job)["validated_units"] == 1
    assert store.status(job)["status"] == "queued"


def test_ledger_failure_after_last_attempt_keeps_budget_until_reconciled(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    for _ in range(2):
        assert store.claim_next() == job
        store.technical_failure(job, "IO_ERROR")

    def unavailable(*_args: object) -> None:
        raise OSError("ledger unavailable")

    assert (
        run_player_unit(
            store, recovery_sequence=lambda _: 1, train=unavailable, reconcile=unavailable
        )
        == job
    )
    status = store.status(job)
    assert status["status"] == "queued"
    assert status["reconciliation_pending"] == 1
    assert status["validated_units"] == 0 and status["released_units"] == 0
    store.cancel(job)
    assert store.status(job)["status"] == "queued"
    assert store.status(job)["released_units"] == 0
    billed = []
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 1,
            train=unavailable,
            reconcile=lambda _, unit: billed.append(unit),
        )
        == job
    )
    assert billed == [1]
    status = store.status(job)
    assert status["status"] in {"cancelled", "failed"}
    assert status["validated_units"] == 1 and status["released_units"] == 1


def test_persistent_reconciliation_retries_do_not_retrain_or_refund(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    path = tmp_path / "scheduler.sqlite3"
    store = OrchestrationStore(path)
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")

    def unavailable(*_args: object) -> None:
        raise OSError("ledger unavailable")

    for _ in range(4):
        store = OrchestrationStore(path)
        assert (
            run_player_unit(
                store,
                recovery_sequence=lambda _: 1,
                train=lambda *_: pytest.fail("must not train"),
                reconcile=unavailable,
            )
            == job
        )
        state = store.status(job)
        assert state["status"] == "queued" and state["reconciliation_pending"] == 1
        assert state["released_units"] == 0
    billed = []
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 1,
            train=lambda *_: pytest.fail("must not train"),
            reconcile=lambda _, unit: billed.append(unit),
        )
        == job
    )
    state = store.status(job)
    assert billed == [1] and state["status"] == "failed"
    assert state["validated_units"] == 1 and state["released_units"] == 1


def test_unknown_commit_status_keeps_reservation_until_recovery_can_be_inspected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    for _ in range(2):
        assert store.claim_next() == job
        store.technical_failure(job, "IO_ERROR")
    calls = 0

    def sequence(_job: str) -> int:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("recovery temporarily inaccessible")
        return 0

    def fail(*_args: object) -> None:
        raise OSError("commit outcome unknown")

    assert run_player_unit(store, recovery_sequence=sequence, train=fail, reconcile=fail) == job
    state = store.status(job)
    assert state["status"] == "queued" and state["reconciliation_pending"] == 1
    assert state["released_units"] == 0
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 0,
            train=lambda *_: pytest.fail("must not train"),
            reconcile=fail,
        )
        == job
    )
    state = store.status(job)
    assert state["status"] == "failed" and state["released_units"] == 2


def test_cancel_after_worker_crash_waits_for_checkpoint_reconciliation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker, run_player_unit

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    assert store.claim_next() == job
    with exclusive_worker(store):
        assert store.status(job)["reconciliation_pending"] == 1
    store.cancel(job)
    assert store.status(job)["released_units"] == 0
    billed = []
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 1,
            train=lambda *_: pytest.fail("must not train"),
            reconcile=lambda _, unit: billed.append(unit),
        )
        == job
    )
    state = store.status(job)
    assert billed == [1] and state["status"] == "cancelled"
    assert state["validated_units"] == 1 and state["released_units"] == 1


def test_does_not_validate_an_uncommitted_unit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    with pytest.raises(ReconciliationError):
        run_player_unit(
            store,
            recovery_sequence=lambda _: 0,
            train=lambda _job, _unit: None,
            reconcile=lambda _job, _unit: None,
        )
    assert store.status(job)["validated_units"] == 0


def test_failed_ledger_reconciliation_does_not_validate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")

    def fail(_job: str, _unit: int) -> None:
        raise ValueError("ledger failure")

    with pytest.raises(ValueError, match="ledger failure"):
        run_player_unit(store, recovery_sequence=lambda _: 1, train=lambda *_: None, reconcile=fail)
    assert store.status(job)["validated_units"] == 0


def test_training_worker_does_not_claim_interactive_jobs(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import JobPriority, OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    interactive = store.submit_job(
        owner_id="alice", run_id=None, priority=JobPriority.P0, kind="interactive", key="i"
    )
    store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 0,
            train=lambda _job, _unit: None,
            reconcile=lambda _job, _unit: None,
        )
        is None
    )
    assert store.status(interactive)["status"] == "queued"


def test_interrupted_cancel_is_honored_without_training_another_unit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    assert store.claim_next() == job
    store.cancel(job)
    calls: list[int] = []
    assert (
        run_player_unit(
            store,
            recovery_sequence=lambda _: 0,
            train=lambda _, unit: calls.append(unit),
            reconcile=lambda *_: None,
        )
        == job
    )
    assert calls == []
    assert store.status(job)["status"] == "cancelled"
    assert store.status(job)["released_units"] == 2


def test_interrupted_cancel_preserves_already_committed_unit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_worker import run_player_unit

    store = OrchestrationStore(tmp_path / "orchestration.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    assert store.claim_next() == job
    store.cancel(job)
    reconciled: list[int] = []
    run_player_unit(
        store,
        recovery_sequence=lambda _: 1,
        train=lambda *_: pytest.fail("must not train"),
        reconcile=lambda _, unit: reconciled.append(unit),
    )
    assert reconciled == [1]
    assert store.status(job)["status"] == "cancelled"
    assert store.status(job)["validated_units"] == 1
    assert store.status(job)["released_units"] == 1
