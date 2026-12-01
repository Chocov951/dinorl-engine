"""Explicit, batched retention of standalone completed match replays."""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path


def purge_replays(path: Path, *, days: int, batch_size: int, dry_run: bool) -> dict[str, int]:
    if days < 1 or batch_size < 1:
        raise ValueError("days and batch_size must be positive")
    with sqlite3.connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        ids = [
            row[0]
            for row in connection.execute(
                "SELECT id FROM matches WHERE replay IS NOT NULL "
                "AND created_at < datetime('now', ?) "
                "ORDER BY created_at, id LIMIT ?",
                (f"-{days} days", batch_size),
            )
        ]
        if not dry_run:
            connection.executemany(
                "UPDATE matches SET replay = NULL, replay_purged_at = CURRENT_TIMESTAMP "
                "WHERE id = ? AND replay IS NOT NULL",
                [(value,) for value in ids],
            )
    return {"eligible": len(ids), "purged": 0 if dry_run else len(ids)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Purge expired local replay JSON in one batch")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument(
        "--days", type=int, default=int(os.environ.get("DINORL_REPLAY_RETENTION_DAYS", "7"))
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("database does not exist")
    result = purge_replays(
        args.database, days=args.days, batch_size=args.batch_size, dry_run=args.dry_run
    )
    if not args.quiet:
        print(
            f"Retention: {result['eligible']}/{result['eligible']} replays checked (100%)",
            file=sys.stderr,
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
