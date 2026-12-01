"""Player publication evidence, bound to trusted checkpoint storage."""

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from dinorl_engine.rl.evaluation.player_publication import (
    assess_player_publication,
    complete_evaluation_scores,
    deterministic_candidate,
)
from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.checkpoint_evaluations import list_checkpoint_evaluations
from dinorl_engine.standalone.training_requests import (
    RequestConflict,
    TrainingRequests,
    load_player_config,
)


class PublicationConflict(RuntimeError):
    """The evidence or checkpoint cannot authorize a player publication."""


def _checkpoint_lineage(
    requests: TrainingRequests, *, owner: str, run_id: str
) -> dict[str, object]:
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT parent_run_id,parent_unit,parent_sha256 FROM player_training_requests "
            "WHERE run_id=? AND owner=?",
            (run_id, owner),
        ).fetchone()
    if row is None:
        raise PublicationConflict("checkpoint lineage unavailable")
    parent, unit, digest = row
    if parent is None and unit is None and digest is None:
        return {"parent_checkpoint_id": None, "parent_checkpoint_sha256": None}
    if (
        not isinstance(parent, str)
        or re.fullmatch(r"run-[0-9a-f]{32}", parent) is None
        or type(unit) is not int
        or unit <= 0
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise PublicationConflict("invalid checkpoint lineage")
    return {"parent_checkpoint_id": f"{parent}-unit-{unit}", "parent_checkpoint_sha256": digest}


def _bound_config_hash(
    requests: TrainingRequests, *, owner: str, run_id: str, config: S6Config
) -> str:
    from dinorl_engine.rl.orchestration.player_ppo import compatible_player_config_hash

    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT config_sha256 FROM player_training_requests WHERE run_id=? AND owner=?",
            (run_id, owner),
        ).fetchone()
    if (
        row is None
        or not isinstance(row[0], str)
        or not compatible_player_config_hash(config, row[0])
    ):
        raise PublicationConflict("checkpoint configuration unavailable")
    return row[0]


def publication_candidate(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    owner: str,
    run_id: str,
    unit: int,
) -> dict[str, object]:
    """Check complete consecutive diagnostics against owned, billed, unaltered checkpoints."""
    if re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None or type(unit) is not int:
        raise PublicationConflict("invalid checkpoint identity")
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT seed,units,scheduler_job,config_sha256,COALESCE(parent_unit,0),"
            "parent_run_id,parent_sha256,player_config_json,player_config_sha256,agent_id "
            "FROM player_training_requests WHERE run_id=? AND owner=?",
            (run_id, owner),
        ).fetchone()
    from dinorl_engine.rl.orchestration.player_ppo import compatible_player_config_hash

    if row is None or row[2] is None or not compatible_player_config_hash(config, row[3]):
        raise PublicationConflict("checkpoint unavailable")
    try:
        provenance = requests.runtime_provenance(run_id, verify_current=True)
    except RequestConflict as error:
        raise PublicationConflict("runtime provenance is invalid") from error
    if provenance is None or provenance.get("lineage_verified") is not True:
        raise PublicationConflict("runtime provenance is unavailable for publication")
    seed, units, job, _, base, parent_id, parent_hash, source, settings_hash, agent_id = row
    status = scheduler.status(job)
    validated = status.get("validated_units")
    if (
        status.get("owner_id") != owner
        or status.get("run_id") != run_id
        or status.get("reserved_units") != units
        or type(validated) is not int
        or not base < unit <= base + validated
    ):
        raise PublicationConflict("checkpoint not validated")
    records = list_checkpoint_evaluations(requests.path, run_id=run_id)
    try:
        candidate = deterministic_candidate(records, base=base, reserved=units, unit=unit)
    except ValueError as error:
        raise PublicationConflict("checkpoint is not eligible for evaluation") from error
    if candidate["status"] == "not_evaluated":
        return candidate
    for evaluation_unit, expected_hash in (
        (candidate["previous_unit"], candidate["previous_checkpoint_sha256"]),
        (unit, candidate["checkpoint_sha256"]),
    ):
        if evaluation_unit == 0 and base == 0:
            try:
                digest = hashlib.sha256(
                    (config.starter_directory / "weights.safetensors").read_bytes()
                ).hexdigest()
            except OSError as error:
                raise PublicationConflict("starter checkpoint unavailable") from error
            if digest != config.starter_weights_sha256 or digest != expected_hash:
                raise PublicationConflict("starter checkpoint hash mismatch")
            continue
        source_run, source_units, source_base = run_id, units, base
        source_settings = load_player_config(source, settings_hash)
        source_config_hash = row[3]
        if evaluation_unit == base:
            if (
                not isinstance(parent_id, str)
                or re.fullmatch(r"run-[0-9a-f]{32}", parent_id) is None
            ):
                raise PublicationConflict("invalid parent checkpoint")
            with sqlite3.connect(requests.path) as db:
                parent = db.execute(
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
                or not parent[4] < evaluation_unit <= parent[4] + parent[3]
                or parent_hash != expected_hash
            ):
                raise PublicationConflict("parent checkpoint unavailable")
            source_run, source_units, source_base = parent_id, parent[1], parent[4]
            source_settings = load_player_config(parent[5], parent[6])
            source_config_hash = parent[2]
        bridge = PPORecoveryBridge(
            root / source_run,
            run_id=source_run,
            units=source_units,
            metadata=player_metadata(
                config, seed=seed, player_config=source_settings, config_sha256=source_config_hash
            ),
            base_unit=source_base,
        )
        record = bridge.recovery._read_record(bridge.units_path / f"unit-{evaluation_unit}")
        if (
            record is None
            or record.sequence != evaluation_unit
            or record.state.get("run_id") != source_run
            or record.state.get("metadata") != bridge.metadata
            or not requests.checkpoint_runtime_matches(source_run, record.state)
            or record.files.get("model.zip") != expected_hash
            or not bridge.ledger.has_debit(run_id=source_run, unit_id=f"unit-{evaluation_unit}")
        ):
            raise PublicationConflict("checkpoint provenance mismatch")
    return candidate


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def request_publication_evaluation(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    owner: str,
    run_id: str,
    unit: int,
) -> str:
    """Queue a proven candidate once; a diagnostic alone never authorizes publication."""
    candidate = publication_candidate(
        requests=requests,
        scheduler=scheduler,
        root=root,
        config=config,
        owner=owner,
        run_id=run_id,
        unit=unit,
    )
    if candidate["status"] != "candidate":
        raise PublicationConflict("checkpoint has no consecutive passing diagnostics")
    frozen = _canonical(candidate)
    with sqlite3.connect(requests.path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT owner,checkpoint_sha256,candidate_json,status "
            "FROM player_publication_evaluations WHERE run_id=? AND unit=?",
            (run_id, unit),
        ).fetchone()
        if row is not None:
            if row[:3] != (owner, candidate["checkpoint_sha256"], frozen):
                raise PublicationConflict("publication request provenance changed")
            return str(row[3])
        if (
            db.execute(
                "SELECT 1 FROM player_publication_evaluations WHERE owner=? AND status='pending'",
                (owner,),
            ).fetchone()
            is not None
        ):
            raise PublicationConflict("another publication evaluation is pending")
        db.execute(
            "INSERT INTO player_publication_evaluations "
            "(run_id,unit,owner,checkpoint_sha256,candidate_json,status) "
            "VALUES (?,?,?,?,?,'pending')",
            (run_id, unit, owner, candidate["checkpoint_sha256"], frozen),
        )
    return "pending"


def process_publication_evaluation(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    evaluate: Callable[[Path, int, int], Mapping[str, object]],
) -> str | None:
    """Execute one queued evaluation under the worker lock, retrying failures at most thrice."""
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker
    from dinorl_engine.rl.training.provenance import provenance_sha256

    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as db:
            row = db.execute(
                "SELECT run_id,unit,owner,checkpoint_sha256,candidate_json,attempts "
                "FROM player_publication_evaluations WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        run_id, unit, owner, digest, frozen, attempts = row
        try:
            candidate = publication_candidate(
                requests=requests,
                scheduler=scheduler,
                root=root,
                config=config,
                owner=owner,
                run_id=run_id,
                unit=unit,
            )
            if _canonical(candidate) != frozen or candidate.get("checkpoint_sha256") != digest:
                raise PublicationConflict("publication evidence changed")
            path = root / run_id / "recovery" / "units" / f"unit-{unit}" / "model.zip"
            initial = evaluate(path, config.evaluation_seed, 200)
            counts = {
                name: 400
                for name in ("random-legal-v1", "aggressive-v1", "prudent-v1", "opportunist-v1")
            }
            stochastic = complete_evaluation_scores(initial, suite="publication", counts=counts)
            if stochastic is None:
                raise PublicationConflict("stochastic evaluation is incomplete")
            first = cast(Mapping[str, object], candidate["previous_scores"])
            second = cast(Mapping[str, object], candidate["current_scores"])
            gate = assess_player_publication(first, second, stochastic)
            extension = None
            if gate["status"] == "extension_required":
                extension = evaluate(path, config.evaluation_seed, 400)
                extended_scores = complete_evaluation_scores(
                    extension, suite="publication", counts={name: 800 for name in counts}
                )
                if extended_scores is None:
                    raise PublicationConflict("stochastic extension is incomplete")
                gate = assess_player_publication(
                    first, second, stochastic, extension=extended_scores
                )
            current = publication_candidate(
                requests=requests,
                scheduler=scheduler,
                root=root,
                config=config,
                owner=owner,
                run_id=run_id,
                unit=unit,
            )
            if _canonical(current) != frozen:
                raise PublicationConflict("publication evidence changed during evaluation")
            runtime = requests.runtime_provenance(run_id, verify_current=True)
            if runtime is None or runtime.get("lineage_verified") is not True:
                raise PublicationConflict("runtime provenance is unavailable")
            frozen_runtime = {
                key: value for key, value in runtime.items() if key != "lineage_verified"
            }
            report = _canonical(
                {
                    "format": (
                        "player-publication-evaluation-v2"
                        if frozen_runtime["format"] == "player-runtime-provenance-v1"
                        else "player-publication-evaluation-v3"
                    ),
                    "run_id": run_id,
                    "unit": unit,
                    "owner": owner,
                    "checkpoint_sha256": digest,
                    "config_sha256": _bound_config_hash(
                        requests, owner=owner, run_id=run_id, config=config
                    ),
                    "evaluation_seed": config.evaluation_seed,
                    "candidate": candidate,
                    "stochastic": initial,
                    "stochastic_extension": extension,
                    "gate": gate,
                    "runtime_provenance": frozen_runtime,
                    "runtime_provenance_sha256": provenance_sha256(frozen_runtime),
                    "lineage_verified": True,
                }
            )
            with sqlite3.connect(requests.path) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE player_publication_evaluations SET status='completed',report_json=? "
                    "WHERE run_id=? AND unit=? AND status='pending' AND candidate_json=?",
                    (report, run_id, unit, frozen),
                )
        except Exception:
            with sqlite3.connect(requests.path) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE player_publication_evaluations SET attempts=?,status=? "
                    "WHERE run_id=? AND unit=? AND status='pending'",
                    (attempts + 1, "failed" if attempts + 1 >= 3 else "pending", run_id, unit),
                )
        return str(run_id)


def _verified_player_report(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    owner: str,
    run_id: str,
    unit: int,
) -> tuple[dict[str, object], str]:
    from dinorl_engine.rl.artifacts.snapshots import (
        SnapshotError,
        _canonical_json_bytes,
        _validated_evaluation,
    )

    candidate = publication_candidate(
        requests=requests,
        scheduler=scheduler,
        root=root,
        config=config,
        owner=owner,
        run_id=run_id,
        unit=unit,
    )
    runtime = requests.runtime_provenance(run_id, verify_current=True)
    if runtime is None or runtime.get("lineage_verified") is not True:
        raise PublicationConflict("runtime provenance is unavailable")
    with sqlite3.connect(requests.path) as db:
        row = db.execute(
            "SELECT checkpoint_sha256,candidate_json,status,report_json "
            "FROM player_publication_evaluations WHERE run_id=? AND unit=? AND owner=?",
            (run_id, unit, owner),
        ).fetchone()
    if row is None or row[2] != "completed" or row[1] != _canonical(candidate):
        raise PublicationConflict("publication evaluation unavailable")
    try:
        value = json.loads(row[3])
        if not isinstance(value, dict):
            raise ValueError("evaluation is not an object")
        report = _validated_evaluation(value)
    except (TypeError, ValueError, SnapshotError) as error:
        raise PublicationConflict("publication evaluation is invalid") from error
    if (
        report.get("owner") != owner
        or report.get("format")
        != (
            "player-publication-evaluation-v2"
            if runtime["format"] == "player-runtime-provenance-v1"
            else "player-publication-evaluation-v3"
        )
        or report.get("run_id") != run_id
        or report.get("unit") != unit
        or report.get("config_sha256")
        != _bound_config_hash(requests, owner=owner, run_id=run_id, config=config)
        or report.get("evaluation_seed") != config.evaluation_seed
        or report.get("candidate") != candidate
        or report.get("checkpoint_sha256") != row[0]
        or report.get("runtime_provenance")
        != {key: value for key, value in runtime.items() if key != "lineage_verified"}
    ):
        raise PublicationConflict("publication evidence provenance differs")
    return report, hashlib.sha256(_canonical_json_bytes(report)).hexdigest()


def request_snapshot(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    owner: str,
    run_id: str,
    unit: int,
    key: str,
) -> str:
    """Explicitly queue a new immutable snapshot using an idempotency key."""
    if not isinstance(key, str) or not 0 < len(key) <= 128:
        raise PublicationConflict("invalid request key")
    _, report_hash = _verified_player_report(
        requests=requests,
        scheduler=scheduler,
        root=root,
        config=config,
        owner=owner,
        run_id=run_id,
        unit=unit,
    )
    with sqlite3.connect(requests.path) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT snapshot_id,run_id,unit,evaluation_sha256 FROM player_snapshot_requests "
            "WHERE owner=? AND request_key=?",
            (owner, key),
        ).fetchone()
        if existing is not None:
            if existing[1:] != (run_id, unit, report_hash):
                raise PublicationConflict("snapshot request key differs")
            return str(existing[0])
        if (
            db.execute(
                "SELECT 1 FROM player_snapshot_requests WHERE owner=? AND status='pending'",
                (owner,),
            ).fetchone()
            is not None
        ):
            raise PublicationConflict("another snapshot is pending")
        snapshot_id = "snapshot-" + uuid.uuid4().hex
        created_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        db.execute(
            "INSERT INTO player_snapshot_requests "
            "(snapshot_id,owner,request_key,run_id,unit,evaluation_sha256,created_at,status) "
            "VALUES (?,?,?,?,?,?,?,'pending')",
            (snapshot_id, owner, key, run_id, unit, report_hash, created_at),
        )
    return snapshot_id


def process_snapshot_request(
    *,
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    root: Path,
    config: S6Config,
    load_policy: Callable[[Path, int], tuple[object, object]],
) -> str | None:
    """Export one trusted checkpoint; recover a snapshot committed before registry update."""
    import torch
    from safetensors.torch import load_file
    from sb3_contrib import MaskablePPO

    from dinorl_engine.rl.artifacts.snapshots import (
        _read_manifest,
        _update_registry,
        load_published_policy,
        publish_policy_snapshot,
    )
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker

    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as db:
            row = db.execute(
                "SELECT snapshot_id,owner,run_id,unit,evaluation_sha256,created_at,attempts "
                "FROM player_snapshot_requests WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        snapshot_id, owner, run_id, unit, report_hash, created_at, attempts = row
        try:
            if re.fullmatch(r"snapshot-[0-9a-f]{32}", snapshot_id) is None:
                raise PublicationConflict("invalid snapshot identity")
            report, actual_hash = _verified_player_report(
                requests=requests,
                scheduler=scheduler,
                root=root,
                config=config,
                owner=owner,
                run_id=run_id,
                unit=unit,
            )
            if actual_hash != report_hash:
                raise PublicationConflict("snapshot evaluation changed")
            lineage = _checkpoint_lineage(requests, owner=owner, run_id=run_id)
            source = root / run_id / "recovery" / "units" / f"unit-{unit}" / "model.zip"
            environment, model = load_policy(source, config.evaluation_seed)
            try:
                if not isinstance(model, MaskablePPO):
                    raise PublicationConflict("invalid checkpoint policy")
                snapshots = root / "snapshots"
                snapshots.mkdir(parents=True, exist_ok=True)
                destination = snapshots / snapshot_id
                checkpoint_id = f"{run_id}-unit-{unit}"
                evaluation_id = f"eval-{run_id}-unit-{unit}"
                if not destination.exists():
                    with tempfile.TemporaryDirectory(
                        prefix=".snapshot-", dir=snapshots
                    ) as temporary:
                        staged = Path(temporary) / snapshot_id
                        publish_policy_snapshot(
                            policy=model,
                            destination=staged,
                            snapshot_id=snapshot_id,
                            owner_id=owner,
                            source_checkpoint_id=checkpoint_id,
                            evaluation=report,
                            evaluation_id=evaluation_id,
                            created_at=created_at,
                            checkpoint_lineage=lineage,
                        )
                        os.replace(staged, destination)
                manifest = _read_manifest(destination)
                files = manifest.get("files")
                if (
                    manifest.get("snapshot_id") != snapshot_id
                    or manifest.get("owner_id") != owner
                    or manifest.get("source_checkpoint_id") != checkpoint_id
                    or manifest.get("evaluation_id") != evaluation_id
                    or manifest.get("created_at") != created_at
                    or (
                        manifest.get("schema_version") == "2.0.0"
                        and (
                            manifest.get("source_parent_checkpoint_id")
                            != lineage["parent_checkpoint_id"]
                            or manifest.get("source_parent_checkpoint_sha256")
                            != lineage["parent_checkpoint_sha256"]
                        )
                    )
                    or not isinstance(files, dict)
                    or files.get("evaluation.json") != report_hash
                ):
                    raise PublicationConflict("existing snapshot differs")
                saved_weights = load_file(str(destination / "weights.safetensors"), device="cpu")
                source_weights = model.policy.state_dict()
                if set(saved_weights) != set(source_weights) or any(
                    not torch.equal(saved_weights[name], value.detach().cpu())
                    for name, value in source_weights.items()
                ):
                    raise PublicationConflict("snapshot weights differ from checkpoint")
                _update_registry(
                    destination, (destination / "manifest.json").read_bytes(), manifest
                )
                loaded_environment, _ = load_published_policy(
                    destination, seed=config.evaluation_seed
                )
                loaded_environment.close()
            finally:
                close = getattr(environment, "close", None)
                if callable(close):
                    close()
            with sqlite3.connect(requests.path) as db:
                db.execute(
                    "UPDATE player_snapshot_requests SET status='completed' "
                    "WHERE snapshot_id=? AND status='pending'",
                    (snapshot_id,),
                )
        except Exception:
            with sqlite3.connect(requests.path) as db:
                db.execute(
                    "UPDATE player_snapshot_requests SET attempts=?,status=? "
                    "WHERE snapshot_id=? AND status='pending'",
                    (attempts + 1, "failed" if attempts + 1 >= 3 else "pending", snapshot_id),
                )
        return str(snapshot_id)
