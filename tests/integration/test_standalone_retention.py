import sqlite3
from pathlib import Path

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.retention import purge_replays


def test_dry_run_then_purge_preserves_summary_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "matches.sqlite3"
    client = create_app(database=path).test_client()
    first = client.post(
        "/api/matches", json={"a": "aggressive-v1", "b": "prudent-v1", "seed": 42}
    ).get_json()
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE matches SET created_at = '2000-01-01 00:00:00'")
    assert purge_replays(path, days=7, batch_size=1, dry_run=True)["eligible"] == 1
    assert client.get(f"/api/matches/{first['id']}").get_json()["replay"] is not None
    assert purge_replays(path, days=7, batch_size=1, dry_run=False)["purged"] == 1
    after = client.get(f"/api/matches/{first['id']}").get_json()
    assert after["replay"] is None
    assert after["result"] == first["result"]
    assert after["replay_sha256"] and after["replay_size"] > 0 and after["replay_purged_at"]
    assert purge_replays(path, days=7, batch_size=1, dry_run=False)["purged"] == 0


def test_existing_database_migrates_without_losing_match(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE matches (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
            "result TEXT NOT NULL, replay TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?)",
            ("old", "2000-01-01 00:00:00", '{"winner":"A"}', '{"events": []}'),
        )
    client = create_app(database=path).test_client()
    match = client.get("/api/matches/old").get_json()
    assert match["result"] == {"winner": "A"}
    assert match["replay"] == {"events": []}
    assert match["replay_sha256"] and match["replay_size"] > 0
