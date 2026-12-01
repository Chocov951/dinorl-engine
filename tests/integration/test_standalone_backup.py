import sqlite3
from pathlib import Path

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account


def test_restore_session_revocation_refuses_missing_database(tmp_path: Path) -> None:
    import pytest

    from dinorl_engine.standalone.restore_sessions import revoke_restored_sessions

    path = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError, match="database"):
        revoke_restored_sessions(path)
    assert not path.exists()


def test_restore_session_revocation_refuses_unrelated_database(tmp_path: Path) -> None:
    import pytest

    from dinorl_engine.standalone.restore_sessions import revoke_restored_sessions

    path = tmp_path / "other.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE sessions (token_hash TEXT)")
        db.execute("INSERT INTO sessions VALUES ('keep')")
    with pytest.raises(ValueError, match="standalone"):
        revoke_restored_sessions(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT token_hash FROM sessions").fetchall() == [("keep",)]


def test_restore_session_command_operates_on_explicit_copy(tmp_path: Path) -> None:
    import subprocess
    import sys

    path = tmp_path / "restored.sqlite3"
    app = create_app(database=path, beta=True, secret_key="x" * 64)
    create_account(path, "alice", "un-mot-de-passe-solide")
    client = app.test_client()
    client.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide"})
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dinorl_engine.standalone.restore_sessions",
            "--database",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    assert b"1" in result.stdout
    assert client.get("/api/session").status_code == 401


def test_restore_revokes_copied_sessions_without_affecting_source(tmp_path: Path) -> None:
    from dinorl_engine.standalone.restore_sessions import revoke_restored_sessions

    source, restored = tmp_path / "source.sqlite3", tmp_path / "restored.sqlite3"
    app = create_app(database=source, beta=True, secret_key="x" * 64)
    for name in ("alice", "bob"):
        create_account(source, name, "un-mot-de-passe-solide")
    first, second = app.test_client(), app.test_client()
    first.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide"})
    second.post("/login", json={"username": "bob", "password": "un-mot-de-passe-solide"})
    first_cookie, second_cookie = first.get_cookie("session"), second.get_cookie("session")
    assert first_cookie is not None and second_cookie is not None
    with sqlite3.connect(source) as live, sqlite3.connect(restored) as backup:
        live.backup(backup)
        assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert revoke_restored_sessions(restored) == 2
    assert revoke_restored_sessions(restored) == 0
    restored_app = create_app(database=restored, beta=True, secret_key="x" * 64)
    copied_first, copied_second = restored_app.test_client(), restored_app.test_client()
    copied_first.set_cookie("session", first_cookie.value)
    copied_second.set_cookie("session", second_cookie.value)
    assert copied_first.get("/api/session").status_code == 401
    assert copied_second.get("/api/session").status_code == 401
    assert first.get("/api/session").status_code == 200
    assert second.get("/api/session").status_code == 200
    assert (
        copied_first.post(
            "/login", json={"username": "alice", "password": "un-mot-de-passe-solide"}
        ).status_code
        == 200
    )
    assert (
        copied_second.post(
            "/login", json={"username": "bob", "password": "un-mot-de-passe-solide"}
        ).status_code
        == 200
    )


def test_sqlite_backup_restores_account_match_and_replay(tmp_path: Path) -> None:
    source = tmp_path / "live.sqlite3"
    restored = tmp_path / "restored.sqlite3"
    app = create_app(database=source, beta=True, secret_key="x" * 64)
    create_account(source, "alice", "un-mot-de-passe-solide-1")
    client = app.test_client()
    login = client.post(
        "/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"}
    )
    match = client.post(
        "/api/matches",
        json={"a": "aggressive-v1", "b": "prudent-v1", "seed": 42},
        headers={"X-CSRF-Token": login.json["csrf"]},
    ).json
    with sqlite3.connect(source) as live, sqlite3.connect(restored) as backup:
        live.backup(backup)
        assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    restored_app = create_app(database=restored, beta=True, secret_key="y" * 64)
    restored_client = restored_app.test_client()
    assert (
        restored_client.post(
            "/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"}
        ).status_code
        == 200
    )
    loaded = restored_client.get(f"/api/matches/{match['id']}").json
    assert loaded["result"] == match["result"]
    assert loaded["replay"] == match["replay"]
