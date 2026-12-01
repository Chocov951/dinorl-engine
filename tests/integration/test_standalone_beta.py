import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account


def test_busy_database_returns_a_clear_temporary_unavailable_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )

    def busy(*args: object, **kwargs: object) -> object:
        raise sqlite3.OperationalError("sensitive internal database path")

    monkeypatch.setattr("dinorl_engine.standalone.training_requests.TrainingRequests.budget", busy)
    response = app.test_client().get("/api/training-budget")
    assert response.status_code == 503
    assert "temporairement" in response.json["error"].lower()
    assert "sensitive" not in response.get_data(as_text=True)


def test_password_reset_revokes_sessions_and_preserves_other_accounts(tmp_path: Path) -> None:
    from dinorl_engine.standalone.accounts import reset_password

    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="a" * 64)
    create_account(path, "alice", "ancien-mot-de-passe")
    create_account(path, "bob", "mot-de-passe-bob")
    alice, bob = app.test_client(), app.test_client()
    alice.post("/login", json={"username": "alice", "password": "ancien-mot-de-passe"})
    bob.post("/login", json={"username": "bob", "password": "mot-de-passe-bob"})
    reset_password(path, "alice", "nouveau-mot-de-passe")
    assert alice.get("/api/session").status_code == 401
    assert bob.get("/api/session").status_code == 200
    assert (
        alice.post(
            "/login", json={"username": "alice", "password": "ancien-mot-de-passe"}
        ).status_code
        == 401
    )
    assert (
        alice.post(
            "/login", json={"username": "alice", "password": "nouveau-mot-de-passe"}
        ).status_code
        == 200
    )


def test_reset_during_login_cannot_issue_a_stale_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from werkzeug.security import check_password_hash

    from dinorl_engine.standalone.accounts import reset_password

    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="a" * 64)
    create_account(path, "alice", "ancien-mot-de-passe")

    def reset_before_verification(digest: str, value: str) -> bool:
        reset_password(path, "alice", "nouveau-mot-de-passe")
        return check_password_hash(digest, value)

    monkeypatch.setattr("dinorl_engine.standalone.check_password_hash", reset_before_verification)
    client = app.test_client()
    assert (
        client.post(
            "/login", json={"username": "alice", "password": "ancien-mot-de-passe"}
        ).status_code
        == 401
    )
    assert client.get("/api/session").status_code == 401


def test_password_reset_rejects_missing_database_without_creating_it(tmp_path: Path) -> None:
    from dinorl_engine.standalone.accounts import reset_password

    path = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError, match="database"):
        reset_password(path, "alice", "nouveau-mot-de-passe")
    assert not path.exists()


def test_beta_requires_authentication_csrf_and_isolates_matches(tmp_path: Path) -> None:
    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="a" * 64)
    create_account(path, "alice", "un-mot-de-passe-solide-1")
    create_account(path, "bob", "un-mot-de-passe-solide-2")
    alice = app.test_client()
    assert alice.get("/api/matches").status_code == 401
    assert (
        alice.post(
            "/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"}
        ).status_code
        == 200
    )
    assert (
        alice.post("/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1"}).status_code
        == 403
    )
    with alice.session_transaction() as session:
        token = session["csrf"]
    match = alice.post(
        "/api/matches",
        json={"a": "aggressive-v1", "b": "prudent-v1"},
        headers={"X-CSRF-Token": token},
    )
    assert match.status_code == 200
    bob = app.test_client()
    assert (
        bob.post(
            "/login", json={"username": "bob", "password": "un-mot-de-passe-solide-2"}
        ).status_code
        == 200
    )
    assert bob.get("/api/matches").json == []
    assert bob.get(f"/api/matches/{match.json['id']}").status_code == 404
    assert alice.post("/logout").status_code == 403
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE accounts SET active=0 WHERE username='alice'")
    assert alice.get("/api/matches").status_code == 401


def test_beta_refuses_missing_session_secret(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError):
        create_app(database=tmp_path / "beta.sqlite3", beta=True)


def test_invalid_non_ascii_csrf_is_rejected_without_server_error(tmp_path: Path) -> None:
    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="a" * 64)
    create_account(path, "alice", "un-mot-de-passe-solide-1")
    client = app.test_client()
    client.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"})
    assert client.post("/logout", headers={"X-CSRF-Token": "é"}).status_code == 403


def test_logout_revokes_a_copied_session_cookie(tmp_path: Path) -> None:
    path = tmp_path / "beta.sqlite3"
    app = create_app(database=path, beta=True, secret_key="a" * 64)
    create_account(path, "alice", "un-mot-de-passe-solide-1")
    client = app.test_client()
    client.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"})
    cookie = client.get_cookie("session")
    with client.session_transaction() as session:
        token = session["csrf"]
    assert cookie is not None
    assert client.post("/logout", headers={"X-CSRF-Token": token}).status_code == 200
    copied = app.test_client()
    copied.set_cookie("session", cookie.value)
    assert copied.get("/api/matches").status_code == 401
