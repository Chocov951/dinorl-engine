"""Read-only summaries for the player training workspace."""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from dinorl_engine.controllers.scripted import SCRIPTED_CONTROLLER_IDS
from dinorl_engine.rl.evaluation.player_publication import _complete_deterministic_scores
from dinorl_engine.standalone.player_evaluation import REFERENCE_SUITE, reference_scores
from dinorl_engine.standalone.training_bots import training_reference_pool


def ranking_key(record: Mapping[str, object]) -> tuple[int, float, float, int] | None:
    unit = record.get("unit")
    report = record.get("evaluation")
    reference = isinstance(report, Mapping) and report.get("suite") == REFERENCE_SUITE
    if reference and isinstance(report, Mapping):
        digest = record.get("checkpoint_sha256")
        if (
            record.get("status") != "completed"
            or not isinstance(digest, str)
            or re.fullmatch(r"[a-f0-9]{64}", digest) is None
        ):
            return None
        scores = reference_scores(report)
        main_ids = tuple(bot.id for bot in training_reference_pool().members)
    else:
        scores = _complete_deterministic_scores(record)
        main_ids = SCRIPTED_CONTROLLER_IDS
    if type(unit) is not int or scores is None:
        return None
    average = sum(cast(float, scores[bot]) for bot in main_ids) / len(main_ids)
    return int(reference), average, cast(float, scores["random-legal-v1"]), unit


def best_unit(records: Sequence[Mapping[str, object]], *, base: int, last: int) -> int | None:
    ranking = [
        key
        for record in records
        if (key := ranking_key(record)) is not None and base < key[3] <= last
    ]
    return max(ranking)[3] if ranking else None


def checkpoint_catalog_digest(directory: Path, unit: int) -> str | None:
    """Discover candidates without loading weights. Submission verifies the full record."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        digest = manifest["files"]["model.zip"]
        if (
            manifest["unit_id"] == f"unit-{unit}"
            and manifest["sequence"] == unit
            and isinstance(digest, str)
            and re.fullmatch(r"[a-f0-9]{64}", digest)
            and all(
                (directory / name).is_file()
                for name in ("model.zip", "ppo_state.npz", "state.json")
            )
        ):
            return digest
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None
