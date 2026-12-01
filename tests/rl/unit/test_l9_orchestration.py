"""Red-first contracts for the RL-L9 SQLite scheduler."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from dinorl_engine.rl.orchestration.database import JobPriority, JobStatus, OrchestrationStore


class Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 9, 25, tzinfo=UTC)

    def now(self) -> datetime:
        return self.value


def test_l9_enables_wal_and_idempotently_reserves_a_run(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")

    first = store.submit_training(owner_id="alice", run_id="run-a", budget_units=7, key="key-a")
    second = store.submit_training(owner_id="alice", run_id="run-a", budget_units=7, key="key-a")

    assert store.journal_mode == "wal"
    assert (tmp_path / "l9.sqlite3").is_file()
    assert first == second
    assert store.status(first)["reserved_units"] == 7


def test_l9_serves_interactive_work_then_rotates_training_owners(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")
    first = store.submit_training(owner_id="alice", run_id="run-a", budget_units=10, key="a")
    second = store.submit_training(owner_id="bob", run_id="run-b", budget_units=10, key="b")
    interactive = store.submit_job(
        owner_id="alice", run_id=None, priority=JobPriority.P0, kind="interactive", key="p0"
    )

    assert store.claim_next() == interactive
    store.transition(interactive, JobStatus.COMPLETED, "done")
    assert store.claim_next() == first
    store.complete_unit(first, "unit-1")
    assert store.claim_next() == second


def test_l9_cancellation_releases_unspent_budget_and_heartbeat_is_rate_limited(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock()
    store = OrchestrationStore(tmp_path / "l9.sqlite3", now=clock.now)
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=3, key="a")
    assert store.claim_next() == job
    assert store.heartbeat(job, phase="collecting") is True
    assert store.heartbeat(job, phase="collecting") is False
    clock.value += timedelta(seconds=30)
    assert store.heartbeat(job, phase="optimizing") is True

    store.complete_unit(job, "unit-1")
    store.cancel(job)

    status = store.status(job)
    assert status["status"] == "cancelled"
    assert status["validated_units"] == 1
    assert status["released_units"] == 2


def test_l9_running_cancellation_waits_for_the_current_unit_boundary(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    assert store.claim_next() == job
    store.cancel(job)
    assert store.status(job)["status"] == "running"
    store.complete_unit(job, "unit-1")
    assert store.status(job)["status"] == "cancelled"
    assert store.status(job)["released_units"] == 1


def test_worker_emits_activity_before_running_a_training_unit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.worker import SingleWorker

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=1, key="a")

    def execute(job_id: str) -> str:
        state = store.status(job_id)
        assert state["heartbeat_at"] is not None
        assert state["phase"] == "training"
        return "unit-1"

    assert SingleWorker(store).run_once(execute, training_only=True) == job


def test_worker_refreshes_activity_during_a_long_unit(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from threading import Event

    from dinorl_engine.rl.orchestration import worker as worker_module

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=1, key="a")
    refreshed = Event()
    original = store.heartbeat
    calls = []

    def record(job_id: str, *, phase: str) -> bool:
        calls.append(phase)
        if len(calls) >= 2:
            refreshed.set()
        return original(job_id, phase=phase)

    monkeypatch.setattr(store, "heartbeat", record)
    monkeypatch.setattr(worker_module, "_ACTIVITY_INTERVAL_SECONDS", 0.01)

    def execute(job_id: str) -> str:
        assert refreshed.wait(5)
        return "unit-1"

    assert worker_module.SingleWorker(store).run_once(execute, training_only=True) == job
    assert calls[:2] == ["training", "training"]


def test_transient_activity_write_failure_does_not_discard_unit(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.worker import SingleWorker

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=1, key="a")
    monkeypatch.setattr(
        store,
        "heartbeat",
        lambda *args, **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("busy")),
    )
    assert SingleWorker(store).run_once(lambda _: "unit-1", training_only=True) == job
    assert store.status(job)["validated_units"] == 1


def test_l9_retries_only_transient_jobs_three_times_and_caches_evaluations(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=3, key="a")
    assert store.claim_next() == job

    assert store.technical_failure(job, "temporary") is JobStatus.QUEUED
    assert store.claim_next() == job
    assert store.technical_failure(job, "temporary") is JobStatus.QUEUED
    assert store.claim_next() == job
    assert store.technical_failure(job, "temporary") is JobStatus.FAILED
    assert store.status(job)["released_units"] == 3
    assert store.status(job)["failure_code"] == "TECHNICAL_FAILURE"
    assert store.cache_evaluation("suite-key", '{"result":"pass"}') is True
    assert store.cache_evaluation("suite-key", '{"result":"pass"}') is False
    assert store.cached_evaluation("suite-key") == '{"result":"pass"}'


def test_worker_retries_transient_sqlite_locks_without_recording_paths(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.worker import SingleWorker

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=1, key="a")

    def busy(_: str) -> str:
        error = sqlite3.OperationalError("database is locked: confidential-path")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    assert SingleWorker(store).run_once(busy, training_only=True) == job
    assert store.status(job)["status"] == "queued"
    with sqlite3.connect(store.database_path) as db:
        details = " ".join(row[0] for row in db.execute("SELECT event FROM job_events"))
    assert "confidential-path" not in details
    assert "DATABASE_BUSY" in details


def test_worker_does_not_store_os_error_details(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.worker import SingleWorker

    store = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=1, key="a")

    def unavailable(_: str) -> str:
        raise OSError("private-path-or-secret")

    assert SingleWorker(store).run_once(unavailable, training_only=True) == job
    with sqlite3.connect(store.database_path) as db:
        details = " ".join(row[0] for row in db.execute("SELECT event FROM job_events"))
    assert "private-path-or-secret" not in details
    assert "IO_ERROR" in details


def test_l9_retention_never_selects_pinned_artifacts(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = OrchestrationStore(tmp_path / "l9.sqlite3")
    job = store.submit_job(
        owner_id="alice", run_id=None, priority=JobPriority.P1, kind="evaluation", key="e"
    )
    digest = "0" * 64
    store.register_artifact(job_id=job, path="old.json", sha256=digest, size=1)
    store.register_artifact(job_id=job, path="pinned.json", sha256=digest, size=1, pinned=True)

    assert [item["path"] for item in store.purge_unpinned_artifacts(job_id=job)] == ["old.json"]


def test_l9_concurrent_reservations_share_one_idempotent_job(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "l9.sqlite3"

    def submit() -> str:
        return OrchestrationStore(path).submit_training(
            owner_id="alice", run_id="run-a", budget_units=4, key="same-key"
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = list(executor.map(lambda _: submit(), range(4)))

    assert len(set(jobs)) == 1


def test_l9_conflicting_idempotency_key_does_not_create_orphan_run(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from dinorl_engine.rl.orchestration.database import OrchestrationError

    path = tmp_path / "l9.sqlite3"
    store = OrchestrationStore(path)
    store.submit_training(owner_id="alice", run_id="run-a", budget_units=4, key="same")
    with pytest.raises(OrchestrationError):
        store.submit_training(owner_id="alice", run_id="run-b", budget_units=4, key="same")
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs WHERE run_id='run-b'").fetchone() == (
            0,
        )


def test_wal_initialization_retries_only_transient_lock() -> None:
    from dinorl_engine.rl.orchestration.database import _enable_wal

    class Connection:
        calls = 0

        def execute(self, sql: str) -> object:
            self.calls += 1
            if self.calls == 1:
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]
                raise error
            return self

        def fetchone(self) -> tuple[str]:
            return ("wal",)

    connection = Connection()
    _enable_wal(connection, timeout_seconds=1, sleep=lambda _: None)  # type: ignore[arg-type]
    assert connection.calls == 2


def test_wal_initialization_does_not_hide_other_errors() -> None:
    from dinorl_engine.rl.orchestration.database import _enable_wal

    class Connection:
        def execute(self, sql: str) -> object:
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        _enable_wal(Connection(), timeout_seconds=1, sleep=lambda _: None)  # type: ignore[arg-type]


def test_wal_initialization_fails_when_lock_timeout_expires() -> None:
    from dinorl_engine.rl.orchestration.database import _enable_wal

    class Connection:
        def execute(self, sql: str) -> object:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]
            raise error

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        _enable_wal(Connection(), timeout_seconds=0, sleep=lambda _: None)  # type: ignore[arg-type]


def test_concurrent_initialization_migrates_existing_database_once(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "migration.sqlite3"
    OrchestrationStore(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE jobs DROP COLUMN cancel_requested")
        connection.execute("PRAGMA user_version=1")
    with ThreadPoolExecutor(max_workers=4) as executor:
        modes = list(executor.map(lambda _: OrchestrationStore(path).journal_mode, range(4)))
    assert modes == ["wal"] * 4
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (3,)
        columns = [row[1] for row in connection.execute("PRAGMA table_info(jobs)")]
        assert columns.count("cancel_requested") == 1


def test_v2_scheduler_migration_preserves_existing_reservations(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "scheduler.sqlite3"
    original = OrchestrationStore(path)
    job = original.submit_training(owner_id="alice", run_id="run-a", budget_units=3, key="a")
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE jobs DROP COLUMN reconciliation_pending")
        db.execute("PRAGMA user_version=2")
    migrated = OrchestrationStore(path)
    state = migrated.status(job)
    assert state["status"] == "queued" and state["reconciliation_pending"] == 0
    assert state["reserved_units"] == 3 and state["released_units"] == 0
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
