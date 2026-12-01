"""Revoke restored login sessions before reopening a beta database."""

import argparse
import sqlite3
from pathlib import Path


def revoke_restored_sessions(path: Path) -> int:
    """Revoke sessions transactionally in an existing standalone database."""
    if not path.is_file():
        raise ValueError("database does not exist")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True) as db:
        db.execute("BEGIN IMMEDIATE")
        accounts = {row[1] for row in db.execute("PRAGMA table_info(accounts)")}
        sessions = {row[1] for row in db.execute("PRAGMA table_info(sessions)")}
        if not {"username", "password_hash", "active"}.issubset(accounts) or not {
            "token_hash",
            "username",
            "created_at",
        }.issubset(sessions):
            raise ValueError("database is not a standalone accounts database")
        return db.execute("DELETE FROM sessions").rowcount


def main() -> None:
    parser = argparse.ArgumentParser(description="Revoke sessions after restoring a beta database")
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = revoke_restored_sessions(args.database)
    except (ValueError, sqlite3.Error) as error:
        parser.exit(2, f"Révocation impossible : {error}\n")
    print(f"Sessions révoquées : {count}")


if __name__ == "__main__":
    main()
