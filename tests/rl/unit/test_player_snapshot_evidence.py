"""A player snapshot must embed recomputable, complete individual evidence."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from dinorl_engine.rl.artifacts.snapshots import SnapshotError, _validated_evaluation
from dinorl_engine.rl.evaluation.player_publication import (
    assess_player_publication,
    deterministic_candidate,
)


def suite(kind: str, random_games: int, bot_games: int) -> dict[str, object]:
    counts = {
        "random-legal-v1": random_games,
        "aggressive-v1": bot_games,
        "prudent-v1": bot_games,
        "opportunist-v1": bot_games,
    }
    return {
        "suite": kind,
        "games": sum(counts.values()),
        "scores": {k: 1.0 for k in counts},
        "opponents": {
            k: {"wins": v, "draws": 0, "losses": 0, "games": v, "score": 1.0}
            for k, v in counts.items()
        },
    }


def evidence() -> dict[str, object]:
    records = [
        {
            "unit": unit,
            "checkpoint_sha256": digit * 64,
            "status": "completed",
            "evaluation": suite("deterministic", 400, 4),
        }
        for unit, digit in ((0, "a"), (5, "b"))
    ]
    candidate = deterministic_candidate(records, base=0, reserved=5, unit=5)
    stochastic = suite("publication", 400, 400)
    gate = assess_player_publication(
        candidate["previous_scores"], candidate["current_scores"], stochastic["scores"]
    )  # type: ignore[arg-type]
    return {
        "format": "player-publication-evaluation-v1",
        "run_id": "run-" + "a" * 32,
        "unit": 5,
        "owner": "alice",
        "checkpoint_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "evaluation_seed": 20,
        "candidate": candidate,
        "stochastic": stochastic,
        "stochastic_extension": None,
        "gate": gate,
    }


def test_player_snapshot_accepts_recomputed_individual_evidence() -> None:
    result = evidence()
    assert _validated_evaluation(result) == result
    schema_path = Path("schemas/rl/player-publication-evaluation-v1.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(result)) == []


def test_v2_snapshot_evidence_binds_runtime_and_lineage() -> None:
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance, provenance_sha256

    result = evidence()
    runtime = capture_runtime_provenance()
    result.update(
        format="player-publication-evaluation-v3",
        runtime_provenance=runtime,
        runtime_provenance_sha256=provenance_sha256(runtime),
        lineage_verified=True,
    )
    assert _validated_evaluation(result) == result
    schema = json.loads(
        Path("schemas/rl/player-publication-evaluation-v3.schema.json").read_text(encoding="utf-8")
    )
    assert list(Draft202012Validator(schema).iter_errors(result)) == []
    result["runtime_provenance_sha256"] = "0" * 64
    with pytest.raises(SnapshotError):
        _validated_evaluation(result)


def test_existing_v2_snapshot_with_v1_runtime_remains_readable() -> None:
    from dinorl_engine.rl.training.provenance import capture_runtime_provenance, provenance_sha256

    runtime = capture_runtime_provenance(legacy_v1=True)
    result = evidence()
    result.update(
        format="player-publication-evaluation-v2",
        runtime_provenance=runtime,
        runtime_provenance_sha256=provenance_sha256(runtime),
        lineage_verified=True,
    )
    assert _validated_evaluation(result) == result
    schema = json.loads(
        Path("schemas/rl/player-publication-evaluation-v2.schema.json").read_text(encoding="utf-8")
    )
    assert list(Draft202012Validator(schema).iter_errors(result)) == []


@pytest.mark.parametrize("change", ["forged_gate", "incomplete", "checkpoint", "deterministic"])
def test_player_snapshot_rejects_forged_or_incomplete_evidence(change: str) -> None:
    result = copy.deepcopy(evidence())
    if change == "forged_gate":
        result["gate"]["status"] = "not_eligible"  # type: ignore[index]
    elif change == "incomplete":
        result["stochastic"]["games"] = 1  # type: ignore[index]
    elif change == "checkpoint":
        result["checkpoint_sha256"] = "d" * 64
    else:
        result["candidate"]["current_report"]["games"] = 1  # type: ignore[index]
    with pytest.raises(SnapshotError):
        _validated_evaluation(result)
