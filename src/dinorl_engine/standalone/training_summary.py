"""Read-only summaries for the player training workspace."""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from dinorl_engine.controllers.scripted import SCRIPTED_CONTROLLER_IDS
from dinorl_engine.rl.evaluation.player_publication import _complete_deterministic_scores


def ranking_key(record: Mapping[str, object]) -> tuple[float, float, int] | None:
    unit = record.get("unit")
    scores = _complete_deterministic_scores(record)
    if type(unit) is not int or scores is None:
        return None
    average = sum(cast(float, scores[bot]) for bot in SCRIPTED_CONTROLLER_IDS) / len(
        SCRIPTED_CONTROLLER_IDS
    )
    return average, cast(float, scores["random-legal-v1"]), unit


def best_unit(records: Sequence[Mapping[str, object]], *, base: int, last: int) -> int | None:
    ranking = [
        key
        for record in records
        if (key := ranking_key(record)) is not None and base < key[2] <= last
    ]
    return max(ranking)[2] if ranking else None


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
