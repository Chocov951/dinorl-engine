"""Publication evidence must reflect consecutive complete checkpoint diagnostics."""

import copy

import pytest

from dinorl_engine.rl.evaluation.player_publication import deterministic_candidate


def report() -> dict[str, object]:
    opponents = {}
    for name, games in (
        ("random-legal-v1", 400),
        ("aggressive-v1", 4),
        ("prudent-v1", 4),
        ("opportunist-v1", 4),
    ):
        opponents[name] = {"wins": games, "draws": 0, "losses": 0, "games": games, "score": 1.0}
    return {
        "suite": "deterministic",
        "games": 412,
        "scores": {key: 1.0 for key in opponents},
        "opponents": opponents,
    }


def record(unit: int) -> dict[str, object]:
    return {
        "unit": unit,
        "checkpoint_sha256": ("a" if unit == 0 else "b") * 64,
        "status": "completed",
        "evaluation": report(),
    }


def test_candidate_requires_two_consecutive_scheduled_complete_evaluations() -> None:
    evidence = deterministic_candidate([record(0), record(5)], base=0, reserved=10, unit=5)
    assert evidence["status"] == "candidate"
    assert evidence["current_unit"] == 5
    assert evidence["previous_unit"] == 0
    assert (
        deterministic_candidate([record(0), record(10)], base=0, reserved=10, unit=10)["status"]
        == "not_evaluated"
    )


@pytest.mark.parametrize("mutation", ["wrong_suite", "missing_games", "wrong_score", "failed"])
def test_incomplete_or_inconsistent_diagnostics_are_not_publication_evidence(mutation: str) -> None:
    records = [record(0), record(5)]
    current = records[1]
    evaluation = copy.deepcopy(current["evaluation"])
    assert isinstance(evaluation, dict)
    opponents = evaluation["opponents"]
    assert isinstance(opponents, dict)
    random = opponents["random-legal-v1"]
    assert isinstance(random, dict)
    if mutation == "wrong_suite":
        evaluation["suite"] = "publication"
    elif mutation == "missing_games":
        random["games"] = 200
    elif mutation == "wrong_score":
        random["score"] = 0.5
    else:
        current["status"] = "failed"
    current["evaluation"] = evaluation
    assert (
        deterministic_candidate(records, base=0, reserved=10, unit=5)["status"] == "not_evaluated"
    )


def test_first_checkpoint_and_non_scheduled_units_are_not_candidates() -> None:
    assert (
        deterministic_candidate([record(0)], base=0, reserved=10, unit=0)["status"]
        == "not_evaluated"
    )
    with pytest.raises(ValueError):
        deterministic_candidate([record(0), record(4)], base=0, reserved=10, unit=4)
