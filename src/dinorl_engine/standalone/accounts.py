"""Account provisioning for a private standalone deployment."""

import getpass
import re
import sqlite3
from pathlib import Path

from werkzeug.security import generate_password_hash


def initialize_accounts(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS accounts (username TEXT PRIMARY KEY, "
            "password_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS login_attempts (address TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, "
            "username TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )


def create_account(path: Path, username: str, password: str) -> None:
    if not re.fullmatch(r"[a-z0-9_-]{3,32}", username) or len(password) < 12:
        raise ValueError("username or password is invalid")
    initialize_accounts(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO accounts(username, password_hash) VALUES (?, ?)",
            (username, generate_password_hash(password)),
        )


def reset_password(path: Path, username: str, password: str) -> None:
    """Replace one account credential and revoke all its sessions atomically."""
    if not re.fullmatch(r"[a-z0-9_-]{3,32}", username) or len(password) < 12:
        raise ValueError("username or password is invalid")
    if not path.is_file():
        raise ValueError("database does not exist")
    digest = generate_password_hash(password)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True) as connection:
        connection.execute("BEGIN IMMEDIATE")
        updated = connection.execute(
            "UPDATE accounts SET password_hash=? WHERE username=?", (digest, username)
        )
        if updated.rowcount != 1:
            raise ValueError("account does not exist")
        connection.execute("DELETE FROM sessions WHERE username=?", (username,))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Provision a private beta account")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--reset-password", action="store_true")
    args = parser.parse_args()
    password = getpass.getpass("Mot de passe : ")
    if password != getpass.getpass("Confirmation : "):
        parser.error("passwords differ")
    if args.reset_password:
        reset_password(args.database, args.username, password)
        print("Mot de passe remplacé ; sessions révoquées.")
    else:
        create_account(args.database, args.username, password)
        print("Compte créé.")


if __name__ == "__main__":
    main()
