"""Publication diagnostics are owner-only, CSRF-protected, and explicitly requested."""

import sqlite3
from html.parser import HTMLParser
from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account


def test_legacy_provenance_explained_when_publication_requested(tmp_path: Path) -> None:
    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    client = app.test_client()
    agent = client.post("/api/agents", json={"name": "Raptor"}).json
    run = client.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={"Idempotency-Key": "training"},
    ).json["run_id"]
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE player_training_requests SET runtime_provenance_json=NULL, "
            "runtime_provenance_sha256=NULL, runtime_lineage_verified=0 WHERE run_id=?",
            (run,),
        )
    response = client.post(f"/api/training/{run}/checkpoints/5/publication-evaluation")
    assert response.status_code == 409
    assert "provenance" in response.json["error"].lower()
    assert "privé" in response.json["error"].lower()
    availability = client.get(f"/api/training/{run}/checkpoints/5/publication-evaluation").json
    assert availability["can_request"] is False
    assert "provenance" in availability["reason"].lower()


def test_learning_rate_form_does_not_exclude_small_valid_values(tmp_path: Path) -> None:
    from dinorl_engine.rl.training.config import PPOConfig

    class Inputs(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.learning_rate: dict[str, str | None] = {}

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            values = dict(attrs)
            if tag == "input" and values.get("name") == "learning_rate":
                self.learning_rate = values

    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    parser = Inputs()
    parser.feed(app.test_client().get("/").get_data(as_text=True))
    assert PPOConfig(learning_rate=1e-8).learning_rate == 1e-8
    assert float(parser.learning_rate["min"] or "0") <= 1e-8


def test_training_submit_has_a_distinct_explicit_button(tmp_path: Path) -> None:
    class Buttons(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.training = False
            self.buttons: list[dict[str, str | None]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            values = dict(attrs)
            if tag == "form" and values.get("id") == "training-form":
                self.training = True
            if self.training and tag == "button":
                self.buttons.append(values)

        def handle_endtag(self, tag: str) -> None:
            if tag == "form" and self.training:
                self.training = False

    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    parser = Buttons()
    parser.feed(app.test_client().get("/").get_data(as_text=True))
    assert [button.get("id") for button in parser.buttons if button.get("type") == "submit"] == [
        "submit-training"
    ]
    assert {button.get("id") for button in parser.buttons} >= {
        "open-guided-reward",
        "open-reward-editor",
    }


def test_reward_dialogs_use_separate_forms(tmp_path: Path) -> None:
    app = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    page = app.test_client().get("/").get_data(as_text=True)
    training = page.split('<form id="training-form">', 1)[1].split("</form>", 1)[0]
    assert 'name="reward_source" hidden' in training
    assert '<dialog id="guided-reward-dialog"' in page
    assert '<dialog id="reward-editor-dialog"' in page
    assert '<form id="guided-reward-form">' in page
    assert '<form id="reward-editor-form">' in page
    assert 'name="win"' not in training
    assert 'id="reward-code"' not in training


def test_publication_evaluation_request_and_status_are_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "web.sqlite3"
    app = create_app(
        database=path,
        beta=True,
        secret_key="s" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    create_account(path, "alice", "mot-de-passe-solide-alice")
    create_account(path, "bob", "mot-de-passe-solide-bob")
    alice, bob = app.test_client(), app.test_client()
    for client, username in ((alice, "alice"), (bob, "bob")):
        assert (
            client.post(
                "/login", json={"username": username, "password": f"mot-de-passe-solide-{username}"}
            ).status_code
            == 200
        )
    with alice.session_transaction() as session:
        csrf = session["csrf"]
    headers = {"X-CSRF-Token": csrf}
    agent = alice.post("/api/agents", json={"name": "Raptor"}, headers=headers).json
    run = alice.post(
        f"/api/agents/{agent['id']}/training",
        json={"seed": 20, "units": 5},
        headers={**headers, "Idempotency-Key": "training"},
    ).json["run_id"]
    endpoint = f"/api/training/{run}/checkpoints/5/publication-evaluation"
    initial = alice.get(endpoint).json
    assert initial["status"] == "not_evaluated"
    assert initial["can_request"] is False
    assert initial["reason"]
    assert alice.post(endpoint).status_code == 403
    assert bob.get(endpoint).status_code == 404
    monkeypatch.setattr(
        "dinorl_engine.standalone.publication.publication_candidate",
        lambda **kwargs: {"status": "candidate", "checkpoint_sha256": "a" * 64},
    )
    assert alice.get(endpoint).json["can_request"] is True
    assert alice.post(endpoint, headers=headers).status_code == 202
    assert alice.get(endpoint).json["status"] == "pending"
    assert alice.get(endpoint).json["can_request"] is False
    assert bob.get(endpoint).status_code == 404
    snapshot_endpoint = f"/api/training/{run}/checkpoints/5/snapshots"
    assert alice.post(snapshot_endpoint, headers=headers).status_code == 404
    snapshot_id = "snapshot-" + "a" * 32
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE player_publication_evaluations SET status='completed',"
            "report_json=? WHERE run_id=? AND unit=5",
            ('{"gate":{"status":"eligible"}}', run),
        )
        db.execute(
            "INSERT INTO player_snapshot_requests "
            "(snapshot_id,owner,request_key,run_id,unit,evaluation_sha256,created_at,status) "
            "VALUES (?,'alice','auto',?,5,?,'2026-01-01T00:00:00Z','pending')",
            (snapshot_id, run, "b" * 64),
        )
    assert alice.get(endpoint).json["snapshot"] == {"id": snapshot_id, "status": "pending"}
    assert alice.get("/api/snapshots").json[0]["status"] == "pending"
    assert bob.get("/api/snapshots").json == []
    with bob.session_transaction() as session:
        bob_csrf = session["csrf"]
    assert (
        bob.post(
            "/api/published-private-matches",
            json={
                "snapshot_id": snapshot_id,
                "opponent": "random-legal-v1",
                "seed": 20,
            },
            headers={"X-CSRF-Token": bob_csrf, "Idempotency-Key": "test"},
        ).status_code
        == 409
    )
