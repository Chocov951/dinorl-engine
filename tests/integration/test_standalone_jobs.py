import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from dinorl_engine.standalone.jobs import JobConflict, JobStore


def test_quota_uses_completion_date_in_configured_timezone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Clock(datetime):
        current = datetime(2026, 1, 1, 22, 59, tzinfo=UTC)

        @classmethod
        def now(cls, tz=None):
            return cls.current if tz is None else cls.current.astimezone(tz)

    monkeypatch.setattr("dinorl_engine.standalone.jobs.datetime", Clock)
    store = JobStore(tmp_path / "jobs.sqlite3", daily_limit=1)
    store.timezone = timezone(timedelta(hours=1))
    store.reserve("alice", "overnight")
    Clock.current = datetime(2026, 1, 1, 23, 1, tzinfo=UTC)
    store.complete("overnight")
    with pytest.raises(JobConflict):
        store.reserve("alice", "same-day")
    Clock.current = datetime(2026, 1, 2, 23, 1, tzinfo=UTC)
    store.reserve("alice", "next-day")


def test_reservation_is_exclusive_and_failure_releases_it(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.reserve("alice", "one")
    with pytest.raises(JobConflict):
        store.reserve("alice", "two")
    store.fail("one")
    store.reserve("alice", "two")


def test_completed_quota_and_interrupted_recovery(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    store = JobStore(path, daily_limit=1)
    store.reserve("alice", "one")
    store.complete("one")
    with pytest.raises(JobConflict):
        store.reserve("alice", "two")
    store.reserve("bob", "three")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE jobs SET created_at = '2000-01-01 00:00:00' WHERE id = 'three'")
    assert store.recover_stale(minutes=10) == 1
    store.reserve("bob", "four")
