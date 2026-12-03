import re
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

import pytest

from dinorl_engine.rl.rewards.decision import compile_decision
from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account
from dinorl_engine.standalone.training_bots import TrainingBotRegistry

SOURCE = "fn choose(s: Decision) -> ActionKind { return END_TURN; }"


def test_bot_editor_can_check_a_draft_without_saving_it(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    invalid = client.post(
        "/api/training-bots/validate",
        json={"source": "fn choose(s: Decision) -> ActionKind {\n    return 0;\n}"},
    )
    assert invalid.status_code == 400
    assert (invalid.json["line"], invalid.json["column"]) == (2, 5)
    assert client.post("/api/training-bots/validate", json={"source": SOURCE}).json == {
        "warnings": []
    }
    assert client.get("/api/training-bots").json["bots"] == []


def test_documentation_example_compiles(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    examples = re.findall(
        r'<code class="decision-example">(.*?)</code>', client.get("/").text, re.DOTALL
    )
    assert examples
    for example in examples:
        assert not compile_decision(unescape(example)).warnings


def test_bot_pool_ownership_archival_and_frozen_versions(tmp_path: Path) -> None:
    registry = TrainingBotRegistry(tmp_path / "web.sqlite3")
    bot = registry.create_bot("alice", "My bot", SOURCE)
    with pytest.raises(ValueError):
        registry.create_pool("bob", "Stolen", [bot])
    for members in ([], [bot, bot]):
        with pytest.raises(ValueError):
            registry.create_pool("alice", "Invalid", members)
    pool = registry.create_pool("alice", "Mixed", [bot, "aggressive-v1"])
    frozen = registry.freeze("alice", pool)
    assert registry.list_all("alice")["pools"][0]["members"] == [bot, "bot-reference-agressif"]
    assert frozen["members"][1]["id"] == "bot-reference-agressif"
    registry.edit_bot("alice", bot, SOURCE.replace("END_TURN", "BITE"))
    assert registry.freeze("alice", pool) != frozen
    with pytest.raises(ValueError):
        registry.archive_bot("alice", bot)
    registry.archive_pool("alice", pool)
    registry.archive_bot("alice", bot)
    assert registry.list_all("alice") == {"bots": [], "pools": []}


def test_concurrent_edits_keep_immutable_versions(tmp_path: Path) -> None:
    registry = TrainingBotRegistry(tmp_path / "web.sqlite3")
    bot = registry.create_bot("alice", "Bot", SOURCE)
    with ThreadPoolExecutor(2) as executor:
        versions = list(
            executor.map(
                lambda action: registry.edit_bot("alice", bot, SOURCE.replace("END_TURN", action)),
                ["BITE", "REST"],
            )
        )
    assert versions[0] != versions[1]
    assert registry.version("alice", bot, versions[0])["source"].endswith("BITE; }")
    with pytest.raises(ValueError):
        registry.version("bob", bot, versions[0])


def test_trial_replay_preserves_frozen_identity(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    invalid = client.post(
        "/api/training-bots", json={"name": "Original", "source": SOURCE.replace("END_TURN", "0")}
    )
    assert invalid.status_code == 400
    assert invalid.json["line"] == 1 and invalid.json["column"] > 0
    assert client.get("/api/training-bots").json["bots"] == []
    bot = client.post("/api/training-bots", json={"name": "Original", "source": SOURCE})
    assert bot.status_code == 201
    bot_id = bot.json["id"]
    trial = client.post(
        f"/api/training-bots/{bot_id}/trial",
        json={"seed": 20, "opponent": "aggressive-v1"},
    )
    assert trial.status_code == 201
    client.post(f"/api/training-bots/{bot_id}/rename", json={"name": "Renamed"})
    replay = client.get(f"/api/matches/{trial.json['id']}").json
    assert replay["participants"]["A"]["name"] == "Original"
    assert replay["participants"]["A"]["version_id"] == trial.json["version_id"]
    assert replay["result"]["fallbacks"] == 0


def test_trial_between_programmed_bots_freezes_both_sides_and_stays_private(tmp_path: Path) -> None:
    db = tmp_path / "web.sqlite3"
    app = create_app(database=db, beta=True, secret_key="local-testing-only-value" * 2)
    alice = app.test_client()
    bob = app.test_client()
    for owner, client in [("alice", alice), ("bob", bob)]:
        create_account(db, owner, "a-fixture-password")
        login = client.post("/login", json={"username": owner, "password": "a-fixture-password"})
        client.environ_base["HTTP_X_CSRF_TOKEN"] = login.json["csrf"]

    registry = TrainingBotRegistry(db)
    attacker = registry.create_bot("alice", "First", SOURCE)
    defender = registry.create_bot("alice", "Second", SOURCE.replace("END_TURN", "BITE"))
    foreign = registry.create_bot("bob", "Private", SOURCE)
    endpoint = f"/api/training-bots/{attacker}/trial"
    assert alice.post(endpoint, json={"seed": 20, "opponent": foreign}).status_code == 400
    assert (
        alice.post("/api/training-bot-trials", json={"a": foreign, "b": attacker}).status_code
        == 400
    )

    trial = alice.post(endpoint, json={"seed": 20, "opponent": defender})
    assert trial.status_code == 201
    result = trial.json
    assert result["opponent_name"] == "Second"
    assert result["fallbacks"] == 0 < result["opponent_fallbacks"]
    registry.rename("alice", "bot", defender, "Renamed")
    registry.edit_bot("alice", defender, SOURCE)
    registry.archive_bot("alice", defender)
    assert alice.post(endpoint, json={"seed": 20, "opponent": defender}).status_code == 400

    replay_path = f"/api/matches/{result['id']}"
    assert bob.get(replay_path).status_code == 404
    replay = alice.get(replay_path).json
    assert replay["participants"]["A"]["version_id"] == result["version_id"]
    assert replay["participants"]["B"] == {
        "bot_id": defender,
        "name": "Second",
        "version_id": result["opponent_version_id"],
    }
    assert replay["replay"]["controllers"]["B"]["id"] == result["opponent_version_id"]


def test_trial_against_itself_uses_one_version_and_separate_counters(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    source = (
        "fn choose(s: Decision) -> ActionKind { "
        "if s.initiative == SELF { return BITE; } return END_TURN; }"
    )
    bot = client.post("/api/training-bots", json={"name": "Miroir", "source": source}).json["id"]
    trial = client.post(f"/api/training-bots/{bot}/trial", json={"seed": 20, "opponent": bot})
    assert trial.status_code == 201
    result = trial.json
    assert result["bot_id"] == result["opponent"] == bot
    assert result["version_id"] == result["opponent_version_id"]
    assert min(result["fallbacks"], result["opponent_fallbacks"]) == 0
    assert max(result["fallbacks"], result["opponent_fallbacks"]) > 0
    participants = client.get(f"/api/matches/{result['id']}").json["participants"]
    assert participants["A"] == participants["B"]


def test_recent_combat_can_start_with_reference_bots_and_use_trial_history(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    a, b, _ = client.get("/api/training-bots").json["references"]
    response = client.post("/api/training-bot-trials", json={"a": a["id"], "b": b["id"]})
    assert response.status_code == 201
    result = response.json
    assert result["bot_name"] == a["name"] and result["opponent_name"] == b["name"]
    assert result["version_id"] == a["version_id"]
    assert result["opponent_version_id"] == b["version_id"]
    assert client.get("/api/training-bot-trials").json[0] == result
    recent = client.get("/api/matches").json[0]
    assert recent["id"] == result["id"]
    assert recent["result"]["opponent_version_id"] == result["opponent_version_id"]


def test_official_training_pool_freezes_the_programmed_references(tmp_path: Path) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    database = tmp_path / "web.sqlite3"
    client = create_app(
        database=database,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
    ).test_client()
    references = client.get("/api/training-bots").json["references"]
    assert [bot["name"] for bot in references] == ["Agressif", "Bouffeur", "Prudent"]
    chosen = [references[0]["id"], references[2]["id"]]
    custom = client.post("/api/training-pools", json={"name": "Duo", "members": chosen})
    assert custom.status_code == 201
    frozen = TrainingBotRegistry(database).freeze("local", custom.json["id"])
    assert [member["id"] for member in frozen["members"]] == chosen

    agent = client.post("/api/agents", json={"name": "Agent"}).json["id"]
    body = {
        "seed": 20,
        "units": 1,
        "pool_selection": "official",
        "player_config": PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig()).to_mapping(),
    }
    submission = client.post(
        f"/api/agents/{agent}/training", json=body, headers={"Idempotency-Key": "reference-pool"}
    )
    assert submission.status_code == 202
    detail = client.get(f"/api/training/{submission.json['run_id']}").json
    members = detail["effective_config"]["opponent_pool"]["members"]
    assert [member["id"] for member in members] == [bot["id"] for bot in references]
    for member in members:
        assert compile_decision(member["source"]).sha256 == member["sha256"]

    challenger = client.post("/api/training-bots", json={"name": "Défi", "source": SOURCE})
    trial = client.post(
        f"/api/training-bots/{challenger.json['id']}/trial",
        json={"seed": 20, "opponent": references[1]["id"]},
    )
    assert trial.status_code == 201
    assert trial.json["opponent_name"] == "Bouffeur"
    assert trial.json["opponent_version_id"] == references[1]["version_id"]


def test_frozen_submission_survives_queue_and_idempotent_retry(tmp_path: Path) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    db = tmp_path / "web.sqlite3"
    app = create_app(
        database=db,
        beta=True,
        secret_key="local-testing-only-value" * 2,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    alice = app.test_client()
    bob = app.test_client()
    for owner, client in [("alice", alice), ("bob", bob)]:
        create_account(db, owner, "a-fixture-password")
        login = client.post("/login", json={"username": owner, "password": "a-fixture-password"})
        client.environ_base["HTTP_X_CSRF_TOKEN"] = login.json["csrf"]
    assert (
        alice.post(
            "/api/training-bots",
            headers={"X-CSRF-Token": "invalid"},
            json={"name": "Private", "source": SOURCE},
        ).status_code
        == 403
    )
    bot = alice.post("/api/training-bots", json={"name": "Private", "source": SOURCE}).json["id"]
    assert (
        bob.post("/api/training-pools", json={"name": "Foreign", "members": [bot]}).status_code
        == 400
    )
    pool = alice.post("/api/training-pools", json={"name": "Mixed", "members": [bot]}).json["id"]
    agent = alice.post("/api/agents", json={"name": "Test"}).json["id"]
    body = {
        "seed": 20,
        "units": 1,
        "pool_selection": pool,
        "player_config": PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig()).to_mapping(),
    }
    endpoint = f"/api/agents/{agent}/training"
    headers = {"Idempotency-Key": "frozen-pool"}
    first = alice.post(endpoint, json=body, headers=headers)
    assert first.status_code == 202
    run = first.json["run_id"]
    frozen = alice.get(f"/api/training/{run}").json["effective_config"]["opponent_pool"]
    assert frozen["members"][0]["source"] == SOURCE
    assert (
        alice.post(
            f"/api/training-bots/{bot}/edit", json={"source": SOURCE.replace("END_TURN", "BITE")}
        ).status_code
        == 200
    )
    retry = alice.post(endpoint, json=body, headers=headers)
    assert retry.status_code == 202
    assert retry.json["run_id"] == run
    assert alice.get(f"/api/training/{run}").json["effective_config"]["opponent_pool"] == frozen
    assert bob.get(f"/api/training/{run}").status_code == 404
