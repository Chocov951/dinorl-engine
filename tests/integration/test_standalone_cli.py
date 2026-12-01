"""Local application CLI must allow an isolated database without opening a server."""

import runpy
import sys
from pathlib import Path

import pytest


def test_cli_passes_isolated_database_and_timezone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class FakeApp:
        def run(self, **kwargs: object) -> None:
            calls.append(("run", kwargs))

    def create(**kwargs: object) -> FakeApp:
        calls.append(("create", kwargs))
        return FakeApp()

    monkeypatch.setattr("dinorl_engine.standalone.create_app", create)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dinorl_engine.standalone",
            "--database",
            str(tmp_path / "web.sqlite3"),
            "--timezone",
            "Europe/Paris",
            "--port",
            "5092",
        ],
    )
    runpy.run_module("dinorl_engine.standalone.__main__", run_name="__main__")
    assert calls[0][1]["database"] == tmp_path / "web.sqlite3"
    assert calls[0][1]["timezone"] == "Europe/Paris"
    assert calls[1][1]["host"] == "127.0.0.1" and calls[1][1]["port"] == 5092
