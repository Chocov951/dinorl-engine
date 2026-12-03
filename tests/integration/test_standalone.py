import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app


def test_standalone_opens_one_workspace_at_a_time(tmp_path: Path) -> None:
    app = create_app(database=tmp_path / "web.sqlite3")
    page = app.test_client().get("/").get_data(as_text=True)
    assert 'aria-label="Navigation principale"' in page
    keys = ["agents", "publications", "private", "history"]
    assert [page.index(f'data-view="{key}"') for key in keys] == sorted(
        page.index(f'data-view="{key}"') for key in keys
    )
    assert 'id="view-agents"' in page
    for key in keys[1:]:
        assert f'id="view-{key}" hidden' in page


def test_standalone_explains_game_and_training_to_new_players(tmp_path: Path) -> None:
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    page = app.test_client().get("/").get_data(as_text=True)
    assert "Règles rapides" in page
    assert "30 manches" in page
    assert "3 points de carcasse" in page
    assert "2 048 transitions" in page
    assert "ne garantit pas la publication" in page


def test_standalone_replay_has_a_dedicated_dialog(tmp_path: Path) -> None:
    page = (
        create_app(database=tmp_path / "web.sqlite3").test_client().get("/").get_data(as_text=True)
    )
    assert '<dialog id="viewer" aria-labelledby="replay-title">' in page
    assert 'id="close-replay"' in page


def test_standalone_renders_and_runs_scripted_match(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "matches.sqlite3").test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"bot-reference-agressif" in page.data
    assert b"aggressive-v1" not in page.data
    response = client.post(
        "/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1", "seed": 20}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["replay"]["events"][0]["type"] == "match_started"
    assert data["result"]["reason"]
    assert data["participants"] == {"A": {"name": "Agressif"}, "B": {"name": "Prudent"}}


def test_standalone_rejects_invalid_inputs(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "matches.sqlite3").test_client()
    assert (
        client.post("/api/matches", json={"a": "bad", "b": "prudent-v1", "seed": 1}).status_code
        == 400
    )
    assert (
        client.post(
            "/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1", "seed": -1}
        ).status_code
        == 400
    )


def test_standalone_accepts_an_unspecified_seed_and_returns_it_for_replay(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "matches.sqlite3").test_client()
    response = client.post("/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1"})
    assert response.status_code == 200
    seed = response.get_json()["replay"]["seed"]
    assert type(seed) is int and 0 <= seed < 2**63


def test_standalone_rejects_non_string_controller_values(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "matches.sqlite3").test_client()
    response = client.post("/api/matches", json={"a": [], "b": "prudent-v1", "seed": 20})
    assert response.status_code == 400


def test_completed_match_is_available_after_restart(tmp_path: Path) -> None:
    database = tmp_path / "matches.sqlite3"
    client = create_app(database=database).test_client()
    created = client.post(
        "/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1", "seed": 42}
    ).get_json()
    assert created["id"]
    restarted = create_app(database=database).test_client()
    history = restarted.get("/api/matches").get_json()
    assert history[0]["id"] == created["id"]
    loaded = restarted.get(f"/api/matches/{created['id']}").get_json()
    assert loaded["replay"] == created["replay"]
    assert loaded["result"] == created["result"]
    assert loaded["participants"] == created["participants"]


def test_unknown_match_returns_404(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "matches.sqlite3").test_client()
    assert client.get("/api/matches/not-a-match").status_code == 404


def test_legacy_replay_with_no_controller_does_not_invent_participants(tmp_path: Path) -> None:
    database = tmp_path / "matches.sqlite3"
    client = create_app(database=database).test_client()
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO matches(id, result, replay) VALUES ('old', '{}', '{}')")
    assert client.get("/api/matches/old").json["participants"] == {}


def test_match_reserves_and_completes_a_job_atomically(tmp_path: Path) -> None:
    database = tmp_path / "matches.sqlite3"
    client = create_app(database=database).test_client()
    response = client.post(
        "/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1", "seed": 42}
    )
    assert response.status_code == 200
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT status FROM jobs WHERE id=?", (response.json["id"],)
        ).fetchone() == ("completed",)


def test_failed_simulation_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "matches.sqlite3"
    client = create_app(database=database).test_client()

    def fail(**kwargs: object) -> None:
        raise RuntimeError("failed")

    monkeypatch.setattr("dinorl_engine.standalone.run_controller_match", fail)
    assert (
        client.post("/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1"}).status_code
        == 500
    )
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT status FROM jobs").fetchone() == ("failed",)
