from types import SimpleNamespace

from dinorl_engine.rl.evaluation import suites


def test_evaluation_reports_per_game_progress_without_extra_matches(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[int, int]] = []
    result = SimpleNamespace(outcomes=SimpleNamespace(wins=1, draws=0, losses=0), metrics={})
    monkeypatch.setattr(suites, "run_evaluation_game", lambda *args, **kwargs: result)
    monkeypatch.setattr(suites, "_aggregate_metrics", lambda _: {})
    report = suites._evaluate(
        None,
        suite="test",
        games_by_opponent={"bot": (object(), object())},
        deterministic=True,
        diagnostic_directory=None,
        progress=lambda done, total: calls.append((done, total)),
    )  # type: ignore[arg-type]
    assert calls == [(1, 2), (2, 2)]
    assert report["games"] == 2


def test_publication_suite_passes_progress_callback_to_evaluator(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    marker = lambda done, total: None  # noqa: E731
    calls = []
    monkeypatch.setattr(suites, "_evaluate", lambda *args, **kwargs: calls.append(kwargs) or {})
    suites.evaluate_publication(None, seed=20, confrontations=1, progress=marker)  # type: ignore[arg-type]
    assert calls[0]["progress"] is marker
