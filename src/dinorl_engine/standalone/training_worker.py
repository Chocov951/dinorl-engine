"""Explicit process entrypoint for player training; never runs inside Flask."""

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.checkpoint_evaluations import process_checkpoint_evaluation
from dinorl_engine.standalone.player_evaluation import REFERENCE_SUITE, reference_scores
from dinorl_engine.standalone.training_requests import (
    TrainingRequests,
    load_player_config,
    run_pending_training,
)


def _valid_report(saved: object, *, checkpoint_hash: str, unit: int) -> bool:
    try:
        if not isinstance(saved, dict):
            return False
        report = saved["evaluation"]
        scores = report["scores"]
        legacy = (
            isinstance(scores, dict)
            and set(scores) == {"random-legal-v1", "aggressive-v1", "prudent-v1", "opportunist-v1"}
            and all(
                type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1
                for score in scores.values()
            )
        )
        return bool(
            set(saved)
            == {
                "format",
                "checkpoint_sha256",
                "unit",
                "publication_eligible",
                "publication_evaluation_status",
                "evaluation",
            }
            and saved.get("format") == "player-final-diagnostic-v1"
            and saved.get("checkpoint_sha256") == checkpoint_hash
            and type(saved.get("unit")) is int
            and saved.get("unit") == unit
            and saved.get("publication_eligible") is None
            and saved.get("publication_evaluation_status") == "not_evaluated"
            and (
                reference_scores(report) is not None
                if report.get("suite") == REFERENCE_SUITE
                else legacy
            )
        )
    except (TypeError, KeyError, AttributeError):
        return False


def _evaluate_checkpoint(
    path: Path, seed: int, *, progress: Callable[[int, int], None] | None = None
) -> dict[str, object]:
    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.training.unit import load_maskable_ppo
    from dinorl_engine.standalone.player_evaluation import evaluate_reference

    environment = DinoRLSingleAgentEnv(seed=seed)
    try:
        return evaluate_reference(
            load_maskable_ppo(path, environment), seed=seed, progress=progress
        )
    finally:
        environment.close()


def _evaluate_initial_checkpoint(
    config: S6Config,
    seed: int,
    player_config: object,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    from dinorl_engine.rl.orchestration.player_ppo import _player_starter_model
    from dinorl_engine.rl.s6 import _starter_model, _UniformScriptedPool
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
    from dinorl_engine.standalone.player_evaluation import evaluate_reference

    pool = _UniformScriptedPool()
    if player_config is None:
        _, environment, model = _starter_model(config, seed=seed, pool=pool)
    elif isinstance(player_config, PlayerTrainingConfig):
        _, environment, model = _player_starter_model(
            config, seed=seed, pool=pool, player_config=player_config
        )
    else:
        raise ValueError("invalid player configuration")
    try:
        return evaluate_reference(model, seed=config.evaluation_seed, progress=progress)
    finally:
        environment.close()


def _evaluate_publication_checkpoint(
    path: Path,
    seed: int,
    confrontations: int,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.evaluation.suites import evaluate_publication
    from dinorl_engine.rl.training.unit import load_maskable_ppo

    environment = DinoRLSingleAgentEnv(seed=seed)
    try:
        return evaluate_publication(
            load_maskable_ppo(path, environment),
            seed=seed,
            confrontations=confrontations,
            progress=progress,
        )
    finally:
        environment.close()


def _load_snapshot_checkpoint(path: Path, seed: int) -> tuple[object, object]:
    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.training.unit import load_maskable_ppo

    environment = DinoRLSingleAgentEnv(seed=seed)
    try:
        model = load_maskable_ppo(path, environment)
    except Exception:
        environment.close()
        raise
    return environment, model


def finalize_one(
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    *,
    root: Path,
    config: S6Config,
    evaluate: Callable[[Path, int], Mapping[str, object]] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> str | None:
    """Persist the final diagnostic before marking the run completed."""
    from dinorl_engine.rl.orchestration.database import JobStatus, OrchestrationError
    from dinorl_engine.rl.orchestration.player_ppo import (
        PPORecoveryBridge,
        compatible_player_config_hash,
        player_metadata,
    )
    from dinorl_engine.rl.orchestration.player_worker import exclusive_worker

    with exclusive_worker(scheduler):
        with sqlite3.connect(requests.path) as connection:
            rows = connection.execute(
                "SELECT run_id,owner,seed,units,scheduler_job,config_sha256,"
                "COALESCE(parent_unit,0),player_config_json,player_config_sha256 "
                "FROM player_training_requests WHERE status='dispatched' ORDER BY rowid"
            ).fetchall()
        for run_id, owner, seed, units, job_id, config_hash, base_unit, source, digest in rows:
            if not isinstance(run_id, str) or re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None:
                raise RuntimeError("invalid run identity")
            state = scheduler.status(job_id)
            if state.get("status") != "evaluating":
                continue
            if (
                state.get("owner_id") != owner
                or state.get("run_id") != run_id
                or state.get("validated_units") != units
                or state.get("reserved_units") != units
                or not compatible_player_config_hash(config, config_hash)
            ):
                raise RuntimeError("final evaluation provenance mismatch")
            bridge = PPORecoveryBridge(
                root / run_id,
                run_id=run_id,
                units=units,
                metadata=player_metadata(
                    config,
                    seed=seed,
                    player_config=load_player_config(source, digest),
                    config_sha256=config_hash,
                ),
                base_unit=base_unit,
                runtime_validator=lambda state, run_id=run_id: requests.checkpoint_runtime_matches(
                    run_id, state
                ),
            )
            record = bridge.latest()
            if (
                record is None
                or record.sequence != base_unit + units
                or bridge.ledger.debited_units(run_id) != units
            ):
                raise RuntimeError("final checkpoint is not verified and billed")
            checkpoint_hash = record.files["model.zip"]
            with sqlite3.connect(requests.path) as connection:
                existing = connection.execute(
                    "SELECT checkpoint_sha256,report_json FROM player_final_evaluations "
                    "WHERE run_id=?",
                    (run_id,),
                ).fetchone()
            if existing is None:
                with sqlite3.connect(requests.path) as connection:
                    periodic = connection.execute(
                        "SELECT checkpoint_sha256,status,report_json "
                        "FROM player_checkpoint_evaluations WHERE run_id=? AND unit=?",
                        (run_id, base_unit + units),
                    ).fetchone()
                if periodic is not None:
                    if periodic[0] != checkpoint_hash or periodic[1] != "completed":
                        raise RuntimeError("invalid checkpoint evaluation")
                    try:
                        evaluation = json.loads(periodic[2])
                    except (TypeError, ValueError) as error:
                        raise RuntimeError("invalid checkpoint evaluation") from error
                else:
                    evaluation = dict(
                        evaluate(record.directory / "model.zip", config.evaluation_seed)
                        if evaluate is not None
                        else _evaluate_checkpoint(
                            record.directory / "model.zip",
                            config.evaluation_seed,
                            progress=progress,
                        )
                    )
                report = {
                    "format": "player-final-diagnostic-v1",
                    "checkpoint_sha256": checkpoint_hash,
                    "unit": base_unit + units,
                    "publication_eligible": None,
                    "publication_evaluation_status": "not_evaluated",
                    "evaluation": evaluation,
                }
                if not _valid_report(
                    report, checkpoint_hash=checkpoint_hash, unit=base_unit + units
                ):
                    raise RuntimeError("invalid final evaluation")
                with sqlite3.connect(requests.path) as connection:
                    connection.execute(
                        "INSERT INTO player_final_evaluations VALUES (?,?,?)",
                        (
                            run_id,
                            checkpoint_hash,
                            json.dumps(report, sort_keys=True, allow_nan=False),
                        ),
                    )
            else:
                try:
                    saved = json.loads(existing[1])
                except (TypeError, ValueError) as error:
                    raise RuntimeError("invalid final evaluation") from error
                if existing[0] != checkpoint_hash or not _valid_report(
                    saved, checkpoint_hash=checkpoint_hash, unit=base_unit + units
                ):
                    raise RuntimeError("invalid final evaluation")
            try:
                scheduler.transition(job_id, JobStatus.COMPLETED, "final_diagnostic_completed")
            except OrchestrationError:
                if scheduler.status(job_id)["status"] != "cancelled":
                    raise
            return str(job_id)
        return None


def worker_cycle(
    requests: TrainingRequests,
    scheduler: OrchestrationStore,
    *,
    root: Path,
    config: object,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Dispatch, execute at most one unit, and settle terminal reservations."""
    from dinorl_engine.standalone.official_matches import process_official_match
    from dinorl_engine.standalone.private_matches import PrivateMatchFailed, process_one
    from dinorl_engine.standalone.publication import (
        process_publication_evaluation,
        process_snapshot_request,
    )

    if isinstance(config, S6Config):
        from dinorl_engine.standalone import _STARTER_SHA256

        if config.starter_weights_sha256 != _STARTER_SHA256:
            raise ValueError("player starter hash differs from starter-zero-v1")
        with sqlite3.connect(requests.path) as db:
            pvp_enabled = (
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pvp_confrontations'"
                ).fetchone()
                is not None
            )
        if pvp_enabled:
            from dinorl_engine.rl.orchestration.player_worker import exclusive_worker
            from dinorl_engine.standalone import arena, pvp_matches
            from dinorl_engine.standalone.pvp_publications import Publications

            publications = Publications(requests, scheduler, root, config)
            with exclusive_worker(scheduler):
                pvp_result = (
                    pvp_matches.process(publications, progress)
                    or publications.process()
                    or publications.import_legacy()
                )
                with sqlite3.connect(requests.path) as db:
                    arena_enabled = (
                        db.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='arena_reigns'"
                        ).fetchone()
                        is not None
                    )
                arena_result = (
                    arena.process(publications, progress)
                    if arena_enabled and pvp_result is None
                    else None
                )
            if arena_result is not None:
                return {
                    "dispatched": None,
                    "job": None,
                    "finalized": None,
                    "settled": 0,
                    "arena": arena_result,
                }
            if pvp_result is not None:
                return {
                    "dispatched": None,
                    "job": None,
                    "finalized": None,
                    "settled": 0,
                    "pvp": pvp_result,
                }
        official = process_official_match(
            requests, scheduler, root=root, config=config, progress=progress
        )
        if official is not None:
            return {
                "dispatched": None,
                "job": None,
                "finalized": None,
                "settled": 0,
                "official_confrontation": official,
            }
        try:
            private_match = process_one(requests, scheduler, root=root, config=config)
        except PrivateMatchFailed as error:
            return {
                "dispatched": None,
                "job": None,
                "finalized": None,
                "settled": 0,
                "private_error": str(error),
            }
        if private_match is not None:
            return {
                "dispatched": None,
                "job": None,
                "finalized": None,
                "settled": 0,
                "private_match": private_match,
            }
        snapshot = process_snapshot_request(
            requests=requests,
            scheduler=scheduler,
            root=root,
            config=config,
            load_policy=_load_snapshot_checkpoint,
        )
        if snapshot is not None:
            return {
                "dispatched": None,
                "job": None,
                "finalized": None,
                "settled": 0,
                "snapshot": snapshot,
            }
        publication = process_publication_evaluation(
            requests=requests,
            scheduler=scheduler,
            root=root,
            config=config,
            evaluate=lambda path, seed, count: _evaluate_publication_checkpoint(
                path, seed, count, progress=progress
            ),
        )
        if publication is not None:
            return {
                "dispatched": None,
                "job": None,
                "finalized": None,
                "settled": 0,
                "publication_evaluation": publication,
            }
    dispatched = requests.dispatch_one(scheduler)
    if isinstance(config, S6Config):
        periodic = process_checkpoint_evaluation(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate_initial=lambda cfg, seed, settings: _evaluate_initial_checkpoint(
                cfg, seed, settings, progress=progress
            ),
            evaluate_checkpoint=lambda path, seed: _evaluate_checkpoint(
                path, seed, progress=progress
            ),
        )
        if periodic is not None:
            return {
                "dispatched": dispatched,
                "job": None,
                "finalized": None,
                "settled": 0,
                "checkpoint_evaluation": periodic,
            }
        finalized = finalize_one(requests, scheduler, root=root, config=config, progress=progress)
    else:
        finalized = None
    job = run_pending_training(requests, scheduler, root=root, config=config)
    with sqlite3.connect(requests.path) as connection:
        runs = connection.execute(
            "SELECT run_id FROM player_training_requests "
            "WHERE status='dispatched' AND settled_units IS NULL"
        ).fetchall()
    settled = 0
    for (run_id,) in runs:
        status = scheduler.status_for_run(run_id)
        if status["status"] in {"completed", "failed", "cancelled"}:
            requests.settle(scheduler, run_id)
            settled += 1
    return {"dispatched": dispatched, "job": job, "finalized": finalized, "settled": settled}


def main() -> None:
    parser = argparse.ArgumentParser(description="Process player PPO jobs outside the web server")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--scheduler", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.database.is_file() or args.database.resolve() == args.scheduler.resolve():
        parser.error("web database must exist and differ from the scheduler database")
    requests = TrainingRequests(args.database, timezone=args.timezone)
    scheduler = OrchestrationStore(args.scheduler)
    config = S6Config.load(args.config)
    while True:
        started = time.monotonic()

        def progress(done: int, total: int, start: float = started) -> None:
            if total > 12 and done % 12 and done != total:
                return
            elapsed = max(time.monotonic() - start, 1e-9)
            rate = done / elapsed
            print(
                f"Évaluation : {done}/{total} parties ({100 * done / total:.1f}%) "
                f"débit={rate:.2f}/s ETA={(total - done) / rate:.0f}s",
                file=sys.stderr,
                flush=True,
            )

        result = worker_cycle(
            requests,
            scheduler,
            root=args.root,
            config=config,
            progress=None if args.quiet else progress,
        )
        if not args.quiet:
            job_id = result["job"]
            if isinstance(job_id, str):
                state = scheduler.status(job_id)
                done, total = state["validated_units"], state["reserved_units"]
                if type(done) is not int or type(total) is not int or total <= 0:
                    raise RuntimeError("worker progress has invalid counters")
                print(
                    f"Worker {job_id}: {done}/{total} units "
                    f"({100 * done / total:.1f}%) status={state['status']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif result["dispatched"] is not None or result["settled"]:
                print(
                    f"Worker: dispatched={result['dispatched']} settled={result['settled']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif result.get("private_match"):
                print(
                    f"Match privé terminé : {result['private_match']}", file=sys.stderr, flush=True
                )
            elif result.get("official_confrontation"):
                print(
                    f"Confrontation traitée : {result['official_confrontation']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif result.get("pvp"):
                print(f"Demande PvP traitée · {result['pvp']}", file=sys.stderr, flush=True)
            elif result.get("arena"):
                print(f"Défi d’arène traité · {result['arena']}", file=sys.stderr, flush=True)
            elif result.get("private_error"):
                print(result["private_error"], file=sys.stderr, flush=True)
            elif result.get("checkpoint_evaluation"):
                print(
                    f"Diagnostic enregistré : {result['checkpoint_evaluation']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif result.get("publication_evaluation"):
                print(
                    f"Évaluation de publication traitée : {result['publication_evaluation']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif result.get("snapshot"):
                print(f"Publication traitée : {result['snapshot']}", file=sys.stderr, flush=True)
        if args.once:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
