"""Durable, idempotent diagnostic records for player checkpoints."""

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Callable, Mapping
from pathlib import Path

from dinorl_engine.standalone.player_evaluation import REFERENCE_SUITE, reference_scores

_OPPONENTS = frozenset(("random-legal-v1", "aggressive-v1", "prudent-v1", "opportunist-v1"))


class CheckpointEvaluationConflict(RuntimeError):
    """An evaluation disagrees with a previously recorded checkpoint or result."""


def begin_checkpoint_evaluation(
    path: Path, *, run_id: str, unit: int, checkpoint_sha256: str
) -> str:
    if (
        not run_id
        or type(unit) is not int
        or unit < 0
        or not isinstance(checkpoint_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
    ):
        raise ValueError("invalid checkpoint evaluation identity")
    with sqlite3.connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT checkpoint_sha256,status FROM player_checkpoint_evaluations "
            "WHERE run_id=? AND unit=?",
            (run_id, unit),
        ).fetchone()
        if row is not None:
            if row[0] != checkpoint_sha256:
                raise CheckpointEvaluationConflict("checkpoint hash differs from prior evaluation")
            return str(row[1])
        connection.execute(
            "INSERT INTO player_checkpoint_evaluations "
            "(run_id,unit,checkpoint_sha256,status,report_json) VALUES (?,?,?,'pending',NULL)",
            (run_id, unit, checkpoint_sha256),
        )
        return "pending"


def finish_checkpoint_evaluation(
    path: Path, *, run_id: str, unit: int, checkpoint_sha256: str, evaluation: Mapping[str, object]
) -> None:
    scores = evaluation.get("scores")
    if evaluation.get("suite") == REFERENCE_SUITE:
        if reference_scores(evaluation) is None:
            raise CheckpointEvaluationConflict("incomplete reference diagnostic")
    elif (
        not isinstance(scores, Mapping)
        or set(scores) != _OPPONENTS
        or any(
            type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1
            for score in scores.values()
        )
    ):
        raise CheckpointEvaluationConflict("diagnostic scores are invalid")
    report = json.dumps(
        evaluation, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    with sqlite3.connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT checkpoint_sha256,status,report_json FROM player_checkpoint_evaluations "
            "WHERE run_id=? AND unit=?",
            (run_id, unit),
        ).fetchone()
        if row is None or row[0] != checkpoint_sha256 or row[1] not in {"pending", "completed"}:
            raise CheckpointEvaluationConflict("diagnostic identity is invalid")
        if row[1] == "completed":
            if row[2] != report:
                raise CheckpointEvaluationConflict("completed diagnostic is immutable")
            return
        connection.execute(
            "UPDATE player_checkpoint_evaluations SET status='completed',report_json=?,"
            "failure_code=NULL "
            "WHERE run_id=? AND unit=? AND status='pending'",
            (report, run_id, unit),
        )


def list_checkpoint_evaluations(path: Path, *, run_id: str) -> list[dict[str, object]]:
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT unit,checkpoint_sha256,status,report_json,attempts,failure_code "
            "FROM player_checkpoint_evaluations "
            "WHERE run_id=? ORDER BY unit",
            (run_id,),
        ).fetchall()
    return [
        {
            "unit": unit,
            "checkpoint_sha256": digest,
            "status": status,
            "evaluation": None if report is None else json.loads(report),
            "attempts": attempts,
            "failure_code": failure_code,
        }
        for unit, digest, status, report, attempts, failure_code in rows
    ]


def _record_evaluation_failure(path: Path, *, run_id: str, unit: int, digest: str) -> bool:
    """Record a failed attempt, preserving the checkpoint and its training debit."""
    with sqlite3.connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT checkpoint_sha256,status,attempts FROM player_checkpoint_evaluations "
            "WHERE run_id=? AND unit=?",
            (run_id, unit),
        ).fetchone()
        if (
            row is None
            or row[0] != digest
            or row[1] != "pending"
            or type(row[2]) is not int
            or not 0 <= row[2] < 3
        ):
            raise CheckpointEvaluationConflict("cannot record diagnostic failure")
        attempts = row[2] + 1
        failed = attempts >= 3
        connection.execute(
            "UPDATE player_checkpoint_evaluations SET attempts=?,status=?,failure_code=? "
            "WHERE run_id=? AND unit=?",
            (attempts, "failed" if failed else "pending", "EVALUATION_FAILED", run_id, unit),
        )
        return failed


def process_checkpoint_evaluation(
    requests: object,
    scheduler: object,
    *,
    root: Path,
    config: object,
    evaluate_initial: Callable[..., Mapping[str, object]],
    evaluate_checkpoint: Callable[[Path, int], Mapping[str, object]],
) -> str | None:
    """Run one due diagnostic and persist it independently of billing."""
    from dinorl_engine.rl.evaluation.player_schedule import due_checkpoint_units
    from dinorl_engine.rl.orchestration.database import OrchestrationStore
    from dinorl_engine.rl.orchestration.player_ppo import (
        PPORecoveryBridge,
        compatible_player_config_hash,
        player_metadata,
    )
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.standalone.training_requests import (
        RequestConflict,
        TrainingRequests,
        load_player_config,
    )

    if not isinstance(requests, TrainingRequests) or not isinstance(scheduler, OrchestrationStore):
        raise ValueError("checkpoint evaluation requires trusted stores")
    if not isinstance(config, S6Config):
        raise ValueError("checkpoint evaluation requires the frozen server configuration")
    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as connection:
            rows = connection.execute(
                "SELECT run_id,owner,seed,units,scheduler_job,config_sha256,"
                "COALESCE(parent_unit,0),parent_run_id,parent_sha256,"
                "player_config_json,player_config_sha256,agent_id "
                "FROM player_training_requests WHERE status='dispatched' ORDER BY rowid"
            ).fetchall()
        for (
            run_id,
            owner,
            seed,
            units,
            job,
            digest,
            base,
            parent_id,
            parent_hash,
            source,
            settings_hash,
            agent_id,
        ) in rows:
            if re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None:
                raise CheckpointEvaluationConflict("invalid run identity")
            status = scheduler.status(job)
            if status.get("status") not in {"queued", "evaluating"}:
                continue
            if status.get("reconciliation_pending") == 1:
                continue
            validated = status.get("validated_units")
            if (
                status.get("owner_id") != owner
                or status.get("run_id") != run_id
                or status.get("reserved_units") != units
                or not compatible_player_config_hash(config, digest)
                or type(validated) is not int
            ):
                raise CheckpointEvaluationConflict("scheduler and request provenance differ")
            try:
                requests.runtime_provenance(run_id, verify_current=True)
            except RequestConflict:
                # A committed unit is an accounting obligation even when this runtime
                # cannot safely evaluate or train another unit.
                if status.get("status") == "queued":
                    pending_bridge = PPORecoveryBridge(
                        root / run_id,
                        run_id=run_id,
                        units=units,
                        metadata=player_metadata(
                            config,
                            seed=seed,
                            player_config=load_player_config(source, settings_hash),
                            config_sha256=digest,
                        ),
                        base_unit=base,
                        runtime_validator=lambda state, run_id=run_id: (
                            requests.checkpoint_runtime_matches(run_id, state)
                        ),
                    )
                    if pending_bridge.sequence() > validated:
                        return None
                scheduler.provenance_failure(job)
                return str(run_id)
            settings = load_player_config(source, settings_hash)
            existing = list_checkpoint_evaluations(requests.path, run_id=run_id)
            failed_final = next(
                (
                    item
                    for item in existing
                    if item["unit"] == base + units and item["status"] == "failed"
                ),
                None,
            )
            if status.get("status") == "evaluating" and failed_final is not None:
                bridge = PPORecoveryBridge(
                    root / run_id,
                    run_id=run_id,
                    units=units,
                    metadata=player_metadata(
                        config, seed=seed, player_config=settings, config_sha256=digest
                    ),
                    base_unit=base,
                    runtime_validator=lambda state, run_id=run_id: (
                        requests.checkpoint_runtime_matches(run_id, state)
                    ),
                )
                final = bridge.latest()
                if (
                    validated != units
                    or final is None
                    or final.sequence != base + units
                    or bridge.ledger.debited_units(run_id) != units
                    or final.files.get("model.zip") != failed_final["checkpoint_sha256"]
                ):
                    raise CheckpointEvaluationConflict("failed final checkpoint provenance differs")
                scheduler.evaluation_failure(job)
                return str(run_id)
            recorded = {
                item["unit"]
                for item in existing
                if item["status"] in {"completed", "failed"} and type(item["unit"]) is int
            }
            due = due_checkpoint_units(
                base=base, validated=validated, reserved=units, recorded=recorded
            )
            if not due:
                continue
            unit = due[0]
            path = None
            if unit == 0 and base == 0:
                weights = config.starter_directory / "weights.safetensors"
                if (
                    hashlib.sha256(weights.read_bytes()).hexdigest()
                    != config.starter_weights_sha256
                ):
                    raise CheckpointEvaluationConflict("starter weights are invalid")
                checkpoint_hash = config.starter_weights_sha256
            else:
                source_run = run_id
                source_units = units
                source_base = base
                source_settings = settings
                source_config_hash = digest
                expected_hash = None
                if unit == base:
                    if (
                        not isinstance(parent_id, str)
                        or re.fullmatch(r"run-[0-9a-f]{32}", parent_id) is None
                    ):
                        raise CheckpointEvaluationConflict("parent identity is invalid")
                    with sqlite3.connect(requests.path) as connection:
                        parent = connection.execute(
                            "SELECT seed,units,config_sha256,settled_units,COALESCE(parent_unit,0),"
                            "player_config_json,player_config_sha256 FROM player_training_requests "
                            "WHERE run_id=? AND owner=? AND agent_id=?",
                            (parent_id, owner, agent_id),
                        ).fetchone()
                    if (
                        parent is None
                        or parent[0] != seed
                        or not compatible_player_config_hash(config, parent[2])
                        or parent[3] is None
                        or not parent[4] < unit <= parent[4] + parent[3]
                    ):
                        raise CheckpointEvaluationConflict("parent checkpoint is unavailable")
                    source_run, source_units, source_base = parent_id, parent[1], parent[4]
                    source_settings = load_player_config(parent[5], parent[6])
                    source_config_hash = parent[2]
                    expected_hash = parent_hash
                bridge = PPORecoveryBridge(
                    root / source_run,
                    run_id=source_run,
                    units=source_units,
                    metadata=player_metadata(
                        config,
                        seed=seed,
                        player_config=source_settings,
                        config_sha256=source_config_hash,
                    ),
                    base_unit=source_base,
                )
                record = bridge.recovery._read_record(bridge.units_path / f"unit-{unit}")
                if (
                    record is None
                    or record.sequence != unit
                    or record.state.get("run_id") != source_run
                    or record.state.get("metadata") != bridge.metadata
                    or not requests.checkpoint_runtime_matches(source_run, record.state)
                    or "model.zip" not in record.files
                    or not bridge.ledger.has_debit(run_id=source_run, unit_id=f"unit-{unit}")
                    or (expected_hash is not None and record.files["model.zip"] != expected_hash)
                ):
                    raise CheckpointEvaluationConflict("checkpoint is invalid or not billed")
                checkpoint_hash = record.files["model.zip"]
                path = record.directory / "model.zip"
            begin_checkpoint_evaluation(
                requests.path, run_id=run_id, unit=unit, checkpoint_sha256=checkpoint_hash
            )
            try:
                report = (
                    evaluate_initial(config, seed, settings)
                    if path is None
                    else evaluate_checkpoint(path, config.evaluation_seed)
                )
                finish_checkpoint_evaluation(
                    requests.path,
                    run_id=run_id,
                    unit=unit,
                    checkpoint_sha256=checkpoint_hash,
                    evaluation=report,
                )
            except Exception:
                terminal = _record_evaluation_failure(
                    requests.path, run_id=run_id, unit=unit, digest=checkpoint_hash
                )
                if terminal and status.get("status") == "evaluating" and unit == base + units:
                    scheduler.evaluation_failure(job)
            return str(run_id)
        return None
