"""Official paired PvBot confrontations using owned immutable player snapshots."""

import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from dinorl_engine.core.constants import MAP_ID
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.private_matches import load_owned_snapshot
from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests


def initialize(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS official_confrontations ("
            "id TEXT PRIMARY KEY,owner TEXT NOT NULL,request_key TEXT NOT NULL, "
            "snapshot_id TEXT NOT NULL,opponent TEXT NOT NULL,seed INTEGER NOT NULL, "
            "attempts INTEGER NOT NULL DEFAULT 0,result_json TEXT,UNIQUE(owner,request_key))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS official_rounds ("
            "confrontation_id TEXT NOT NULL,round_index INTEGER NOT NULL,"
            "match_id TEXT NOT NULL UNIQUE, "
            "PRIMARY KEY(confrontation_id,round_index))"
        )


def submit_official_match(
    requests: TrainingRequests,
    *,
    owner: str,
    key: str,
    snapshot_id: str,
    opponent: str,
    seed: int,
) -> str:
    from dinorl_engine.standalone.training_bots import current_reference_id, training_reference

    if not isinstance(opponent, str):
        raise ValueError("invalid official opponent")
    opponent = current_reference_id(opponent)
    if (
        not owner
        or not isinstance(key, str)
        or not 0 < len(key) <= 128
        or not isinstance(snapshot_id, str)
        or re.fullmatch(r"snapshot-[0-9a-f]{32}", snapshot_id) is None
        or training_reference(opponent) is None
        or type(seed) is not int
        or not 0 <= seed < 2**31
    ):
        raise ValueError("invalid official confrontation")
    day = datetime.now(UTC).astimezone(requests.timezone).date().isoformat()
    with sqlite3.connect(requests.path) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT id,snapshot_id,opponent,seed FROM official_confrontations "
            "WHERE owner=? AND request_key=?",
            (owner, key),
        ).fetchone()
        if existing is not None:
            if (existing[1], current_reference_id(existing[2]), existing[3]) != (
                snapshot_id,
                opponent,
                seed,
            ):
                raise RequestConflict("idempotency key conflicts")
            return str(existing[0])
        snapshot = db.execute(
            "SELECT 1 FROM player_snapshot_requests "
            "WHERE snapshot_id=? AND owner=? AND status='completed'",
            (snapshot_id, owner),
        ).fetchone()
        if snapshot is None:
            raise RequestConflict("published snapshot unavailable")
        completed = db.execute(
            "SELECT COUNT(*) FROM jobs WHERE owner=? AND status='completed' AND completed_day=?",
            (owner, day),
        ).fetchone()[0]
        if completed >= 20:
            raise RequestConflict("daily quota exhausted")
        match_id = str(uuid.uuid4())
        try:
            db.execute(
                "INSERT INTO jobs(id,owner,status) VALUES (?,?,'pending')", (match_id, owner)
            )
        except sqlite3.IntegrityError as error:
            raise RequestConflict("another match is pending") from error
        db.execute(
            "INSERT INTO official_confrontations (id,owner,request_key,snapshot_id,opponent,seed) "
            "VALUES (?,?,?,?,?,?)",
            (match_id, owner, key, snapshot_id, opponent, seed),
        )
        return match_id


def process_official_match(
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    *,
    root: Path,
    config: S6Config,
    progress: Callable[[int, int], None] | None = None,
) -> str | None:
    """Process one durable official confrontation; never publish a partial pair."""
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker

    if not isinstance(config, S6Config):
        raise ValueError("invalid server configuration")
    initialize(requests.path)
    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as db:
            if (
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'"
                ).fetchone()
                is None
            ):
                return None
            row = db.execute(
                "SELECT c.id,c.owner,c.snapshot_id,c.opponent,c.seed,c.attempts,"
                "s.run_id,s.unit,s.evaluation_sha256,e.checkpoint_sha256,r.seed,s.status "
                "FROM official_confrontations c JOIN jobs j ON j.id=c.id "
                "LEFT JOIN player_snapshot_requests s ON s.snapshot_id=c.snapshot_id "
                "AND s.owner=c.owner "
                "LEFT JOIN player_publication_evaluations e ON e.run_id=s.run_id AND e.unit=s.unit "
                "AND e.owner=s.owner LEFT JOIN player_training_requests r ON r.run_id=s.run_id "
                "AND r.owner=s.owner WHERE j.status='pending' "
                "ORDER BY c.rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        (
            match_id,
            owner,
            snapshot_id,
            opponent,
            seed,
            attempts,
            run_id,
            unit,
            eval_hash,
            cp_hash,
            training_seed,
            snapshot_status,
        ) = row
        try:
            if (
                snapshot_status != "completed"
                or not isinstance(run_id, str)
                or type(unit) is not int
                or not isinstance(eval_hash, str)
                or not isinstance(cp_hash, str)
                or type(training_seed) is not int
            ):
                raise ValueError("snapshot provenance unavailable")
            rounds = play_official_pair(
                root,
                snapshot_id=snapshot_id,
                owner=owner,
                run_id=run_id,
                unit=unit,
                evaluation_sha256=eval_hash,
                checkpoint_sha256=cp_hash,
                opponent=opponent,
                seed=seed,
                training_seed=training_seed,
                progress=progress,
            )
            if (
                len(rounds) != 2
                or any(result.get("winner") not in ("A", "B", None) for result, _ in rounds)
                or [result.get("first_actor") for result, _ in rounds] != ["A", "B"]
            ):
                raise ValueError("invalid official pair")
            wins = sum(result["winner"] == "A" for result, _ in rounds)
            losses = sum(result["winner"] == "B" for result, _ in rounds)
            draws = 2 - wins - losses
            score = wins + 0.5 * draws
            summary = {
                "score": score,
                "opponent_score": 2 - score,
                "wins": wins,
                "draws": draws,
                "losses": losses,
            }
            day = datetime.now(UTC).astimezone(requests.timezone).date().isoformat()
            with sqlite3.connect(requests.path) as db:
                db.execute("BEGIN IMMEDIATE")
                if (
                    db.execute(
                        "UPDATE jobs SET status='completed',completed_day=? "
                        "WHERE id=? AND status='pending'",
                        (day, match_id),
                    ).rowcount
                    != 1
                ):
                    raise RequestConflict("confrontation no longer pending")
                for index, (result, replay) in enumerate(rounds, start=1):
                    content = json.dumps(
                        replay,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    raw = content.encode("utf-8")
                    round_id = str(uuid.uuid4())
                    db.execute(
                        "INSERT INTO matches(id,result,replay,replay_sha256,replay_size) "
                        "VALUES (?,?,?,?,?)",
                        (
                            round_id,
                            json.dumps(result),
                            content,
                            hashlib.sha256(raw).hexdigest(),
                            len(raw),
                        ),
                    )
                    db.execute(
                        "INSERT INTO official_rounds VALUES (?,?,?)", (match_id, index, round_id)
                    )
                db.execute(
                    "UPDATE official_confrontations SET result_json=? WHERE id=?",
                    (json.dumps(summary, sort_keys=True), match_id),
                )
        except Exception as error:
            retry = isinstance(error, OSError) and attempts + 1 < 3
            with sqlite3.connect(requests.path) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE official_confrontations SET attempts=? WHERE id=?",
                    (attempts + 1, match_id),
                )
                if not retry:
                    db.execute(
                        "UPDATE jobs SET status='failed' WHERE id=? AND status='pending'",
                        (match_id,),
                    )
        return str(match_id)


def play_official_pair(
    root: Path,
    *,
    snapshot_id: str,
    owner: str,
    run_id: str,
    unit: int,
    evaluation_sha256: str,
    checkpoint_sha256: str,
    opponent: str,
    seed: int,
    training_seed: int,
    progress: Callable[[int, int], None] | None = None,
) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Play two seeded rounds, keeping positions fixed and swapping only initiative."""
    from sb3_contrib import MaskablePPO

    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.evaluation.match import run_evaluation_game
    from dinorl_engine.rl.evaluation.stochastic import paired_game_specs
    from dinorl_engine.standalone.player_evaluation import reference_controller

    env_value, policy_value, manifest, evaluation = load_owned_snapshot(
        root,
        snapshot_id=snapshot_id,
        owner=owner,
        run_id=run_id,
        unit=unit,
        evaluation_sha256=evaluation_sha256,
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )
    environment = cast(DinoRLSingleAgentEnv, env_value)
    policy = cast(MaskablePPO, policy_value)
    files = cast(dict[str, str], manifest["files"])
    rounds = []
    try:
        for specification in paired_game_specs(seed=seed, opponent_id=opponent, confrontations=1):
            game = run_evaluation_game(
                policy,
                specification,
                deterministic=False,
                diagnostic_replay=True,
                learner_policy_id=snapshot_id,
                checkpoint_id=snapshot_id,
                checkpoint_sha256=files["weights.safetensors"],
                configuration_sha256=cast(str, evaluation["config_sha256"]),
                training_seed=training_seed,
                opponent_controller=reference_controller(specification),
            )
            if (
                game.replay is None
                or game.outcomes.wins + game.outcomes.draws + game.outcomes.losses != 1
                or game.replay.get("first_actor") != specification.first_actor.name
            ):
                raise RuntimeError("official round did not produce a valid replay and outcome")
            winner = "A" if game.outcomes.wins else "B" if game.outcomes.losses else None
            rounds.append(
                (
                    {
                        "winner": winner,
                        "reason": game.record["terminal_reason"],
                        "first_actor": specification.first_actor.name,
                    },
                    dict(game.replay),
                )
            )
            if progress is not None:
                progress(len(rounds), 2)
    finally:
        environment.close()
    if (
        len(rounds) != 2
        or rounds[0][1].get("seed") is None
        or rounds[0][1].get("seed") != rounds[1][1].get("seed")
        or rounds[0][1].get("map_id") != MAP_ID
        or rounds[1][1].get("map_id") != MAP_ID
    ):
        raise RuntimeError("official rounds do not share the same map and seed")
    return rounds
