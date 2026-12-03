"""Durable, owner-bound private checkpoint matches, executed by the worker."""

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from dinorl_engine.controllers.random_legal import RANDOM_LEGAL_CONTROLLER_ID
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.player_evaluation import reference_controller
from dinorl_engine.standalone.training_bots import current_reference_id, training_reference
from dinorl_engine.standalone.training_requests import (
    RequestConflict,
    TrainingRequests,
    load_player_config,
)


class PrivateMatchFailed(RuntimeError):
    """A queued match failed and was marked terminal."""


def initialize(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS private_matches ("
            "id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_key TEXT NOT NULL, "
            "run_id TEXT NOT NULL, unit INTEGER NOT NULL, checkpoint_sha256 TEXT NOT NULL, "
            "opponent TEXT NOT NULL, seed INTEGER NOT NULL, UNIQUE(owner,request_key))"
        )
        columns = {row[1] for row in connection.execute("PRAGMA table_info(private_matches)")}
        if "snapshot_id" not in columns:
            connection.execute("ALTER TABLE private_matches ADD COLUMN snapshot_id TEXT")


def submit(
    requests: TrainingRequests,
    *,
    owner: str,
    key: str,
    run_id: str,
    unit: int,
    sha256: str,
    opponent: str,
    seed: int,
    snapshot_id: str | None = None,
) -> str:
    if not isinstance(opponent, str):
        raise ValueError("invalid private opponent")
    opponent = current_reference_id(opponent)
    if (
        not owner
        or not isinstance(key, str)
        or not 0 < len(key) <= 128
        or not isinstance(run_id, str)
        or re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None
        or type(unit) is not int
        or unit < 0
        or not isinstance(sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
        or (opponent != RANDOM_LEGAL_CONTROLLER_ID and training_reference(opponent) is None)
        or type(seed) is not int
        or not 0 <= seed < 2**31
        or (snapshot_id is not None and re.fullmatch(r"snapshot-[0-9a-f]{32}", snapshot_id) is None)
    ):
        raise ValueError("invalid private match")
    day = datetime.now(UTC).astimezone(requests.timezone).date().isoformat()
    with sqlite3.connect(requests.path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT id,run_id,unit,checkpoint_sha256,opponent,seed,snapshot_id "
            "FROM private_matches "
            "WHERE owner=? AND request_key=?",
            (owner, key),
        ).fetchone()
        if existing:
            previous = (*existing[1:4], current_reference_id(existing[4]), *existing[5:])
            if previous != (run_id, unit, sha256, opponent, seed, snapshot_id):
                raise RequestConflict("idempotency key conflicts")
            return str(existing[0])
        if (
            connection.execute(
                "SELECT 1 FROM player_training_requests WHERE run_id=? AND owner=?", (run_id, owner)
            ).fetchone()
            is None
        ):
            raise RequestConflict("checkpoint unavailable")
        if (
            snapshot_id is not None
            and connection.execute(
                "SELECT 1 FROM player_snapshot_requests s JOIN player_publication_evaluations e "
                "ON e.run_id=s.run_id AND e.unit=s.unit AND e.owner=s.owner "
                "WHERE s.snapshot_id=? AND s.owner=? AND s.run_id=? AND s.unit=? "
                "AND s.status='completed' AND e.checkpoint_sha256=?",
                (snapshot_id, owner, run_id, unit, sha256),
            ).fetchone()
            is None
        ):
            raise RequestConflict("snapshot unavailable")
        count = connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE owner=? AND status='completed' AND completed_day=?",
            (owner, day),
        ).fetchone()[0]
        if count >= 20:
            raise RequestConflict("daily quota exhausted")
        match_id = str(uuid.uuid4())
        try:
            connection.execute(
                "INSERT INTO jobs(id,owner,status) VALUES (?,?,'pending')", (match_id, owner)
            )
        except sqlite3.IntegrityError as error:
            raise RequestConflict("another match is pending") from error
        connection.execute(
            "INSERT INTO private_matches "
            "(id,owner,request_key,run_id,unit,checkpoint_sha256,opponent,seed,snapshot_id) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (match_id, owner, key, run_id, unit, sha256, opponent, seed, snapshot_id),
        )
        return match_id


def submit_published(
    requests: TrainingRequests,
    *,
    owner: str,
    key: str,
    snapshot_id: str,
    opponent: str,
    seed: int,
) -> str:
    if (
        not isinstance(snapshot_id, str)
        or re.fullmatch(r"snapshot-[0-9a-f]{32}", snapshot_id) is None
    ):
        raise ValueError("invalid snapshot identity")
    with sqlite3.connect(requests.path) as connection:
        row = connection.execute(
            "SELECT s.run_id,s.unit,e.checkpoint_sha256 FROM player_snapshot_requests s "
            "JOIN player_publication_evaluations e ON e.run_id=s.run_id AND e.unit=s.unit "
            "AND e.owner=s.owner WHERE s.snapshot_id=? AND s.owner=? AND s.status='completed'",
            (snapshot_id, owner),
        ).fetchone()
    if row is None:
        raise RequestConflict("snapshot unavailable")
    return submit(
        requests,
        owner=owner,
        key=key,
        run_id=row[0],
        unit=row[1],
        sha256=row[2],
        opponent=opponent,
        seed=seed,
        snapshot_id=snapshot_id,
    )


def play_checkpoint(
    path: Path,
    *,
    opponent: str,
    seed: int,
    checkpoint_sha256: str,
    config_sha256: str,
    training_seed: int,
) -> tuple[dict[str, object], dict[str, object]]:
    from dinorl_engine.core.constants import Actor
    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.evaluation.match import run_evaluation_game
    from dinorl_engine.rl.evaluation.protocol import EvaluationGameSpec
    from dinorl_engine.rl.training.unit import load_maskable_ppo

    env = DinoRLSingleAgentEnv(seed=seed)
    try:
        model = load_maskable_ppo(path, env)
        specification = EvaluationGameSpec(seed, opponent, Actor.A, Actor.A)
        game = run_evaluation_game(
            model,
            specification,
            opponent_controller=reference_controller(specification),
            deterministic=False,
            diagnostic_replay=True,
            checkpoint_sha256=checkpoint_sha256,
            configuration_sha256=config_sha256,
            training_seed=training_seed,
        )
    finally:
        env.close()
    if game.replay is None:
        raise RuntimeError("private match did not produce a replay")
    winner = "A" if game.outcomes.wins else "B" if game.outcomes.losses else None
    return {"winner": winner, "reason": game.record["terminal_reason"]}, dict(game.replay)


def play_starter_checkpoint(
    config: S6Config,
    *,
    opponent: str,
    seed: int,
    training_seed: int,
    player_config: object,
    config_sha256: str | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    from dinorl_engine.core.constants import Actor
    from dinorl_engine.rl.evaluation.match import run_evaluation_game
    from dinorl_engine.rl.evaluation.protocol import EvaluationGameSpec
    from dinorl_engine.rl.orchestration.player_ppo import _player_starter_model
    from dinorl_engine.rl.s6 import _starter_model, _UniformScriptedPool
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    pool = _UniformScriptedPool()
    if player_config is None:
        _, environment, model = _starter_model(config, seed=training_seed, pool=pool)
    elif isinstance(player_config, PlayerTrainingConfig):
        _, environment, model = _player_starter_model(
            config, seed=training_seed, pool=pool, player_config=player_config
        )
    else:
        raise ValueError("invalid player configuration")
    try:
        specification = EvaluationGameSpec(seed, opponent, Actor.A, Actor.A)
        game = run_evaluation_game(
            model,
            specification,
            opponent_controller=reference_controller(specification),
            deterministic=False,
            diagnostic_replay=True,
            checkpoint_id="starter-zero-v1",
            checkpoint_sha256=config.starter_weights_sha256,
            configuration_sha256=config.sha256 if config_sha256 is None else config_sha256,
            training_seed=training_seed,
        )
    finally:
        environment.close()
    if game.replay is None:
        raise RuntimeError("private match did not produce a replay")
    winner = "A" if game.outcomes.wins else "B" if game.outcomes.losses else None
    return {"winner": winner, "reason": game.record["terminal_reason"]}, dict(game.replay)


def load_owned_snapshot(
    root: Path,
    *,
    snapshot_id: str,
    owner: str,
    run_id: str,
    unit: int,
    evaluation_sha256: str,
    checkpoint_sha256: str,
    seed: int,
) -> tuple[object, object, dict[str, object], dict[str, object]]:
    """Validate and load only an owned, eligible, registered immutable snapshot."""
    from dinorl_engine.rl.artifacts.snapshots import (
        _read_manifest,
        _validated_evaluation,
        load_published_policy,
    )

    if re.fullmatch(r"snapshot-[0-9a-f]{32}", snapshot_id) is None:
        raise ValueError("invalid snapshot identity")
    directory = root / "snapshots" / snapshot_id
    manifest = _read_manifest(directory)
    files = manifest.get("files")
    if (
        manifest.get("snapshot_id") != snapshot_id
        or manifest.get("owner_id") != owner
        or manifest.get("source_checkpoint_id") != f"{run_id}-unit-{unit}"
        or not isinstance(files, dict)
        or files.get("evaluation.json") != evaluation_sha256
    ):
        raise ValueError("snapshot provenance differs")
    evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if not isinstance(evaluation, dict):
        raise ValueError("invalid snapshot evaluation")
    _validated_evaluation(evaluation)
    if (
        evaluation.get("owner") != owner
        or evaluation.get("run_id") != run_id
        or evaluation.get("unit") != unit
        or evaluation.get("checkpoint_sha256") != checkpoint_sha256
    ):
        raise ValueError("snapshot evaluation provenance differs")
    environment, model = load_published_policy(directory, seed=seed)
    return environment, model, manifest, evaluation


def play_published_snapshot(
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
) -> tuple[dict[str, object], dict[str, object]]:
    """Play one explicitly diagnostic game using a validated published snapshot."""
    from typing import cast

    from sb3_contrib import MaskablePPO

    from dinorl_engine.core.constants import Actor
    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.evaluation.match import run_evaluation_game
    from dinorl_engine.rl.evaluation.protocol import EvaluationGameSpec

    environment_value, model_value, manifest, evaluation = load_owned_snapshot(
        root,
        snapshot_id=snapshot_id,
        owner=owner,
        run_id=run_id,
        unit=unit,
        evaluation_sha256=evaluation_sha256,
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )
    environment = cast(DinoRLSingleAgentEnv, environment_value)
    model = cast(MaskablePPO, model_value)
    files = cast(dict[str, str], manifest["files"])
    try:
        specification = EvaluationGameSpec(seed, opponent, Actor.A, Actor.A)
        game = run_evaluation_game(
            model,
            specification,
            opponent_controller=reference_controller(specification),
            deterministic=False,
            diagnostic_replay=True,
            checkpoint_id=snapshot_id,
            checkpoint_sha256=files["weights.safetensors"],
            configuration_sha256=cast(str, evaluation["config_sha256"]),
            training_seed=training_seed,
        )
    finally:
        environment.close()
    if game.replay is None:
        raise RuntimeError("private match did not produce a replay")
    winner = "A" if game.outcomes.wins else "B" if game.outcomes.losses else None
    return {"winner": winner, "reason": game.record["terminal_reason"]}, dict(game.replay)


def process_one(
    requests: TrainingRequests, scheduler: OrchestrationStore, *, root: Path, config: S6Config
) -> str | None:
    from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker

    initialize(requests.path)
    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as connection:
            row = connection.execute(
                "SELECT p.id,p.owner,p.run_id,p.unit,p.checkpoint_sha256,p.opponent,p.seed,"
                "r.seed,r.units,r.scheduler_job,r.config_sha256,COALESCE(r.parent_unit,0),"
                "r.player_config_json,r.player_config_sha256,p.snapshot_id "
                "FROM private_matches p JOIN jobs j ON j.id=p.id "
                "JOIN player_training_requests r ON r.run_id=p.run_id AND r.owner=p.owner "
                "WHERE j.status='pending' ORDER BY p.rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        (
            match_id,
            owner,
            run_id,
            unit,
            digest,
            opponent,
            seed,
            training_seed,
            units,
            job,
            cfg,
            base,
            player_source,
            player_digest,
            snapshot_id,
        ) = row
        try:
            if re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None:
                raise ValueError("invalid checkpoint provenance")
            if snapshot_id is not None:
                with sqlite3.connect(requests.path) as connection:
                    published = connection.execute(
                        "SELECT evaluation_sha256 FROM player_snapshot_requests "
                        "WHERE snapshot_id=? AND owner=? AND run_id=? AND unit=? "
                        "AND status='completed'",
                        (snapshot_id, owner, run_id, unit),
                    ).fetchone()
                if published is None:
                    raise ValueError("snapshot is unavailable")
                result, replay = play_published_snapshot(
                    root,
                    snapshot_id=snapshot_id,
                    owner=owner,
                    run_id=run_id,
                    unit=unit,
                    evaluation_sha256=published[0],
                    checkpoint_sha256=digest,
                    opponent=opponent,
                    seed=seed,
                    training_seed=training_seed,
                )
            else:
                from dinorl_engine.rl.orchestration.player_ppo import compatible_player_config_hash

                if not compatible_player_config_hash(config, cfg):
                    raise ValueError("invalid checkpoint configuration")
                status = scheduler.status(job)
                if (
                    status.get("owner_id") != owner
                    or status.get("run_id") != run_id
                    or type(status.get("validated_units")) is not int
                    or not (base < unit <= base + status["validated_units"] or base == unit == 0)
                ):
                    raise ValueError("checkpoint is not validated")
                settings = load_player_config(player_source, player_digest)
            if snapshot_id is not None:
                pass
            elif unit == 0:
                weights = config.starter_directory / "weights.safetensors"
                if (
                    digest != config.starter_weights_sha256
                    or hashlib.sha256(weights.read_bytes()).hexdigest() != digest
                ):
                    raise ValueError("starter checkpoint is invalid")
                result, replay = play_starter_checkpoint(
                    config,
                    opponent=opponent,
                    seed=seed,
                    training_seed=training_seed,
                    player_config=settings,
                    config_sha256=cfg,
                )
            else:
                bridge = PPORecoveryBridge(
                    root / run_id,
                    run_id=run_id,
                    units=units,
                    metadata=player_metadata(
                        config, seed=training_seed, player_config=settings, config_sha256=cfg
                    ),
                    base_unit=base,
                )
                record = bridge.recovery._read_record(bridge.units_path / f"unit-{unit}")
                if (
                    record is None
                    or record.sequence != unit
                    or record.state.get("run_id") != run_id
                    or record.state.get("metadata") != bridge.metadata
                    or not requests.checkpoint_runtime_matches(run_id, record.state)
                    or record.files.get("model.zip") != digest
                    or not bridge.ledger.has_debit(run_id=run_id, unit_id=f"unit-{unit}")
                ):
                    raise ValueError("checkpoint is invalid or not billed")
                result, replay = play_checkpoint(
                    record.directory / "model.zip",
                    opponent=opponent,
                    seed=seed,
                    checkpoint_sha256=digest,
                    config_sha256=cfg,
                    training_seed=training_seed,
                )
            replay_json = json.dumps(
                replay, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            data = replay_json.encode("utf-8")
            day = datetime.now(UTC).astimezone(requests.timezone).date().isoformat()
            with sqlite3.connect(requests.path) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if (
                    connection.execute(
                        "UPDATE jobs SET status='completed',completed_day=? "
                        "WHERE id=? AND status='pending'",
                        (day, match_id),
                    ).rowcount
                    != 1
                ):
                    raise RequestConflict("match no longer pending")
                connection.execute(
                    "INSERT INTO matches(id,result,replay,replay_sha256,replay_size) "
                    "VALUES (?,?,?,?,?)",
                    (
                        match_id,
                        json.dumps(result),
                        replay_json,
                        hashlib.sha256(data).hexdigest(),
                        len(data),
                    ),
                )
        except Exception as error:
            with sqlite3.connect(requests.path) as connection:
                connection.execute(
                    "UPDATE jobs SET status='failed' WHERE id=? AND status='pending'", (match_id,)
                )
            raise PrivateMatchFailed(f"private match {match_id} failed") from error
        return str(match_id)
