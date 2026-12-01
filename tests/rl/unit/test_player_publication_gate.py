"""Individual publication is distinct from the five-seed RL-S6 decision."""

from dinorl_engine.rl.evaluation.player_publication import assess_player_publication


def scores(random: float = 0.95, bot: float = 0.7) -> dict[str, float]:
    return {
        "random-legal-v1": random,
        "aggressive-v1": bot,
        "prudent-v1": bot,
        "opportunist-v1": bot,
    }


def test_checkpoint_requires_two_deterministic_passes_and_stochastic_evidence() -> None:
    assert assess_player_publication(scores(), scores(), None)["status"] == "not_evaluated"
    assert assess_player_publication(scores(0.1), scores(), scores())["status"] == "not_eligible"
    assert assess_player_publication(scores(), scores(), scores())["status"] == "eligible"


def test_extension_is_required_at_historical_boundary() -> None:
    result = assess_player_publication(scores(), scores(), scores(random=0.86))
    assert result["status"] == "extension_required"
    assert (
        assess_player_publication(
            scores(), scores(), scores(random=0.86), extension=scores(random=0.90)
        )["status"]
        == "eligible"
    )


def test_individual_drop_remains_a_player_gate_under_section_14_2() -> None:
    stochastic = scores()
    stochastic["prudent-v1"] = 0.5
    result = assess_player_publication(scores(), scores(), stochastic)
    assert result["status"] == "not_eligible"
    assert "individual_drop" in result["failed_criteria"]
