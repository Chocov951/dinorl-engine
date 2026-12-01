"""Historical individual checkpoint gate, separate from the RL-S6 campaign decision."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import cast

from dinorl_engine.rl.evaluation.gates import deterministic_gate, publication_gate
from dinorl_engine.rl.evaluation.player_schedule import due_checkpoint_units


def _complete_deterministic_scores(record: Mapping[str, object]) -> Mapping[str, object] | None:
    digest, report = record.get("checkpoint_sha256"), record.get("evaluation")
    if (
        record.get("status") != "completed"
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or not isinstance(report, Mapping)
    ):
        return None
    counts = {
        "random-legal-v1": 400,
        "aggressive-v1": 4,
        "prudent-v1": 4,
        "opportunist-v1": 4,
    }
    return complete_evaluation_scores(report, suite="deterministic", counts=counts)


def complete_evaluation_scores(
    report: Mapping[str, object], *, suite: str, counts: Mapping[str, int]
) -> Mapping[str, object] | None:
    """Reject partial or internally inconsistent evaluation output."""
    if report.get("suite") != suite or report.get("games") != sum(counts.values()):
        return None
    opponents, scores = report.get("opponents"), report.get("scores")
    if not isinstance(opponents, Mapping) or not isinstance(scores, Mapping):
        return None
    if set(opponents) != set(counts) or set(scores) != set(counts):
        return None
    for name, total in counts.items():
        value = opponents[name]
        if not isinstance(value, Mapping) or value.get("games") != total:
            return None
        wins, draws, losses = (value.get(key) for key in ("wins", "draws", "losses"))
        if any(type(item) is not int or item < 0 for item in (wins, draws, losses)):
            return None
        wins, draws, losses = cast(int, wins), cast(int, draws), cast(int, losses)
        if wins + draws + losses != total:
            return None
        expected = (wins + 0.5 * draws) / total
        for score in (scores[name], value.get("score")):
            if type(score) not in (int, float) or not math.isclose(
                cast(float, score), expected, rel_tol=0, abs_tol=1e-12
            ):
                return None
    return scores


def deterministic_candidate(
    records: Sequence[Mapping[str, object]], *, base: int, reserved: int, unit: int
) -> dict[str, object]:
    """Select consecutive scheduled full diagnostics; checkpoint provenance is checked by caller."""
    schedule = due_checkpoint_units(
        base=base, validated=unit - base, reserved=reserved, recorded=set()
    )
    if unit not in schedule:
        raise ValueError("checkpoint is not a scheduled evaluation")
    previous_units = [candidate for candidate in schedule if candidate < unit]
    result: dict[str, object] = {"status": "not_evaluated", "current_unit": unit}
    if not previous_units:
        return result
    previous = previous_units[-1]
    result["previous_unit"] = previous
    selected = [
        [record for record in records if record.get("unit") == item] for item in (previous, unit)
    ]
    if any(len(matches) != 1 for matches in selected):
        return result
    first, second = selected[0][0], selected[1][0]
    first_scores, second_scores = (
        _complete_deterministic_scores(first),
        _complete_deterministic_scores(second),
    )
    if first_scores is None or second_scores is None:
        return result
    evidence = assess_player_publication(first_scores, second_scores, None)
    result.update(
        status="candidate" if evidence["status"] == "not_evaluated" else "not_eligible",
        base=base,
        reserved=reserved,
        previous_checkpoint_sha256=first["checkpoint_sha256"],
        checkpoint_sha256=second["checkpoint_sha256"],
        previous_scores=dict(first_scores),
        current_scores=dict(second_scores),
        previous_report=first["evaluation"],
        current_report=second["evaluation"],
        gate=evidence,
    )
    return result


def assess_player_publication(
    first: Mapping[str, object],
    second: Mapping[str, object],
    stochastic: Mapping[str, object] | None,
    *,
    extension: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Evaluate section 14 for one checkpoint; caller verifies the evidence provenance."""
    initial = deterministic_gate(first, previous_passed=False)
    candidate = deterministic_gate(second, previous_passed=bool(initial["thresholds_passed"]))
    result: dict[str, object] = {
        "format": "player-publication-gate-v1",
        "deterministic": [initial, candidate],
        "stochastic": None,
        "extension": None,
        "status": "not_evaluated",
        "failed_criteria": [],
    }
    if not candidate["passed"]:
        result.update(status="not_eligible", failed_criteria=["deterministic_gate"])
        return result
    if stochastic is None:
        if extension is not None:
            raise ValueError("extension requires an initial stochastic evaluation")
        return result
    initial_stochastic = publication_gate(second, stochastic)
    result["stochastic"] = initial_stochastic
    if initial_stochastic["near_boundary"]:
        if extension is None:
            result["status"] = "extension_required"
            return result
        final = publication_gate(second, extension)
        result["extension"] = final
    elif extension is not None:
        raise ValueError("extension is only permitted near a decision boundary")
    else:
        final = initial_stochastic
    failed: list[str] = []
    if cast(float, final["stochastic_random_score"]) < 0.85:
        failed.append("random_score")
    if cast(float, final["main_average_drop"]) > 0.10:
        failed.append("average_drop")
    drops = final["individual_drops"]
    if not isinstance(drops, dict):
        raise ValueError("invalid individual drop results")
    if any(float(drop) > 0.15 for drop in drops.values()):
        failed.append("individual_drop")
    result["failed_criteria"] = failed
    result["status"] = "not_eligible" if failed else "eligible"
    return result
