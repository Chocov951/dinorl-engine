import runpy
from pathlib import Path

import pytest


def test_wsgi_passes_all_player_settings_to_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dinorl_engine.standalone

    monkeypatch.setenv("DINORL_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("DINORL_DATABASE", str(tmp_path / "web.sqlite3"))
    monkeypatch.setenv("DINORL_TIMEZONE", "UTC")
    monkeypatch.setenv("DINORL_TRAINING_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("DINORL_TRAINING_CONFIG", str(tmp_path / "s6.yaml"))
    monkeypatch.setenv("DINORL_TRAINING_SCHEDULER", str(tmp_path / "scheduler.sqlite3"))
    captured = {}

    def fake_create_app(**values: object) -> object:
        captured.update(values)
        return object()

    monkeypatch.setattr(dinorl_engine.standalone, "create_app", fake_create_app)
    runpy.run_path("deploy/standalone_wsgi.py")
    assert captured["beta"] is True
    assert captured["training_root"] == tmp_path / "runs"
    assert captured["training_scheduler"] == tmp_path / "scheduler.sqlite3"
    assert captured["training_config"] == tmp_path / "s6.yaml"


def test_wsgi_rejects_orphan_training_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DINORL_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("DINORL_DATABASE", str(tmp_path / "web.sqlite3"))
    monkeypatch.setenv("DINORL_TIMEZONE", "UTC")
    monkeypatch.setenv("DINORL_TRAINING_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("DINORL_TRAINING_CONFIG", raising=False)
    monkeypatch.delenv("DINORL_TRAINING_SCHEDULER", raising=False)
    with pytest.raises(RuntimeError, match="training"):
        runpy.run_path("deploy/standalone_wsgi.py")


def test_wsgi_requires_training_for_player_beta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINORL_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("DINORL_DATABASE", str(tmp_path / "web.sqlite3"))
    monkeypatch.setenv("DINORL_TIMEZONE", "UTC")
    for name in ("DINORL_TRAINING_ROOT", "DINORL_TRAINING_CONFIG", "DINORL_TRAINING_SCHEDULER"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="training"):
        runpy.run_path("deploy/standalone_wsgi.py")
