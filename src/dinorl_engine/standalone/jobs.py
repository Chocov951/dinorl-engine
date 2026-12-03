"""Transactional reservations for future authenticated standalone evaluations."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo


class JobConflict(RuntimeError):
    """The account has an active evaluation or has exhausted its daily quota."""


class JobStore:
    def __init__(self, path: Path, *, daily_limit: int = 20, timezone: str = "UTC") -> None:
        if daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        self.path = path
        self.daily_limit = daily_limit
        self.timezone = UTC if timezone == "UTC" else ZoneInfo(timezone)
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
                "status TEXT NOT NULL CHECK(status IN ('pending','completed','failed')), "
                "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, completed_day TEXT)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS one_pending_per_owner "
                "ON jobs(owner) WHERE status='pending'"
            )

    def reserve(self, owner: str, job_id: str) -> None:
        if not owner or not job_id:
            raise ValueError("owner and job_id are required")
        day = datetime.now(UTC).astimezone(self.timezone).date().isoformat()
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            completed = connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE owner=? AND status='completed' "
                "AND completed_day=?",
                (owner, day),
            ).fetchone()[0]
            if completed >= self.daily_limit:
                raise JobConflict("daily quota exhausted")
            try:
                connection.execute(
                    "INSERT INTO jobs(id, owner, status) VALUES (?, ?, 'pending')", (job_id, owner)
                )
            except sqlite3.IntegrityError as error:
                raise JobConflict("pending evaluation or duplicate job") from error

    def complete(self, job_id: str) -> None:
        day = datetime.now(UTC).astimezone(self.timezone).date().isoformat()
        with sqlite3.connect(self.path) as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='completed', completed_day=? "
                "WHERE id=? AND status='pending'",
                (day, job_id),
            )
            if cursor.rowcount != 1:
                raise JobConflict("job is not pending")

    def fail(self, job_id: str) -> None:
        with sqlite3.connect(self.path) as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='failed' WHERE id=? AND status='pending'", (job_id,)
            )
            if cursor.rowcount != 1:
                raise JobConflict("job is not pending")

    def recover_stale(self, *, minutes: int = 10) -> int:
        if minutes < 1:
            raise ValueError("minutes must be positive")
        with sqlite3.connect(self.path) as connection:
            private_table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='private_matches'"
            ).fetchone()
            exclusion = " AND id NOT IN (SELECT id FROM private_matches)" if private_table else ""
            official_table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='official_confrontations'"
            ).fetchone()
            if official_table:
                exclusion += " AND id NOT IN (SELECT id FROM official_confrontations)"
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pvp_confrontations'"
            ).fetchone():
                exclusion += " AND id NOT IN (SELECT id FROM pvp_confrontations)"
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='arena_challenges'"
            ).fetchone():
                exclusion += " AND id NOT IN (SELECT id FROM arena_challenges)"
            cursor = connection.execute(
                "UPDATE jobs SET status='failed' WHERE status='pending' "
                "AND created_at < datetime('now', ?)" + exclusion,
                (f"-{minutes} minutes",),
            )
            return cursor.rowcount


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Recover abandoned standalone jobs")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("database does not exist")
    print(f"Demandes récupérées : {JobStore(args.database).recover_stale(minutes=args.minutes)}")


if __name__ == "__main__":
    main()
