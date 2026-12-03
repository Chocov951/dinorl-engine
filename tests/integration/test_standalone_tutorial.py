from pathlib import Path

from dinorl_engine.standalone import create_app
from dinorl_engine.standalone.accounts import create_account


def test_tutorial_is_available_in_the_beta_with_training(tmp_path: Path) -> None:
    database = tmp_path / "web.sqlite3"
    app = create_app(
        database=database,
        beta=True,
        secret_key="a" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
        training_root=tmp_path / "runs",
    )
    create_account(database, "alice", "mot-de-passe-de-recette")
    client = app.test_client()
    assert (
        client.post(
            "/login", json={"username": "alice", "password": "mot-de-passe-de-recette"}
        ).status_code
        == 200
    )
    page = client.get("/").text
    assert page.index('href="#documentation"') < page.index('href="#tutoriel"')
    assert 'id="tutorial-invitation"' in page
    assert 'id="tutorial-start"' in page
    assert 'id="tutorial-skip"' in page
    assert "tutorial.js" in page
    assert 'id="tutorial-coach"' in page
    assert "?welcome=tutorial" in client.get("/static/login.js").text


def test_tutorial_is_unavailable_without_beta_training(tmp_path: Path) -> None:
    page = create_app(database=tmp_path / "web.sqlite3").test_client().get("/").text
    assert 'href="#tutoriel"' not in page
    assert 'id="tutorial-invitation"' not in page
