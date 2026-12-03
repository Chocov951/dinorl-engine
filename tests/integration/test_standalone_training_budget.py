import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account
from dinorl_engine.standalone.training_requests import TrainingRequests


def test_ssh_grant_increases_only_the_selected_players_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "web.sqlite3"
    app = create_app(
        database=database,
        beta=True,
        secret_key="s" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    clients = {}
    headers = {}
    for username in ("alice", "bob"):
        create_account(database, username, "test-password-local")
        clients[username] = client = app.test_client()
        login = client.post(
            "/login", json={"username": username, "password": "test-password-local"}
        )
        headers[username] = {"X-CSRF-Token": login.json["csrf"]}
    alice = clients["alice"]
    for index, units in enumerate((100, 25)):
        agent = alice.post(
            "/api/agents", json={"name": f"Raptor {index}"}, headers=headers["alice"]
        ).json["id"]
        endpoint = f"/api/agents/{agent}/training"
        request = {"seed": 20, "units": units}
        auth = headers["alice"] | {"Idempotency-Key": f"train-{index}"}
        response = alice.post(endpoint, json=request, headers=auth)
        if index == 0:
            assert response.status_code == 202
        else:
            assert response.status_code == 409

    command = [
        sys.executable,
        "-m",
        "dinorl_engine.standalone.training_budget",
        "--database",
        str(database),
        "--username",
    ]
    granted = subprocess.run(
        [*command, "alice", "--units", "50"], capture_output=True, check=True, timeout=60
    )
    assert b"150" in granted.stdout
    assert alice.get("/api/training-budget").json["remaining_units"] == 50
    assert clients["bob"].get("/api/training-budget").json["remaining_units"] == 100
    assert alice.post(endpoint, json=request, headers=auth).status_code == 202
    assert alice.get("/api/training-budget").json["remaining_units"] == 25
    unknown = subprocess.run(
        [*command, "unknown", "--units", "50"], capture_output=True, check=False, timeout=60
    )
    assert unknown.returncode != 0
    with pytest.raises(ValueError, match="strictement positif"):
        TrainingRequests(database).grant_units(owner="alice", units=0)
    assert TrainingRequests(database).grant_units(owner="alice", units=5)[1] == 155
    assert alice.get("/api/training-budget").json["remaining_units"] == 30

    class NextDay(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr("dinorl_engine.standalone.training_requests.datetime", NextDay)
    budget = alice.get("/api/training-budget").json
    assert budget["limit_units"] == budget["remaining_units"] == 100
