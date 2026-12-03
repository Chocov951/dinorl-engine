"""Durable standalone training submission outbox; no PPO runs in web requests."""

import json
import re
import sqlite3
import uuid
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.training.opponent_pool import FrozenOpponentPool
from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
from dinorl_engine.standalone.training_bots import (
    TrainingBotRegistry,
    current_training_pool,
    training_reference_pool,
)


class RequestConflict(RuntimeError):
    """A request violates ownership, idempotency, or the reserved daily budget."""


def load_player_config(source: object, digest: object) -> PlayerTrainingConfig | None:
    """Read and verify settings from trusted storage, including legacy runs."""
    if source is not None and not isinstance(source, str):
        raise RequestConflict("player configuration is invalid")
    try:
        player_config = (
            None if source is None else PlayerTrainingConfig.from_mapping(json.loads(source))
        )
    except (TypeError, ValueError) as error:
        raise RequestConflict("player configuration is invalid") from error
    if digest != (None if player_config is None else player_config.sha256):
        raise RequestConflict("player configuration hash mismatch")
    return player_config


class TrainingRequests:
    def __init__(self, path: Path, *, daily_limit: int = 100, timezone: str = "UTC") -> None:
        if type(daily_limit) is not int or daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        self.path = path
        self.daily_limit = daily_limit
        self.timezone = UTC if timezone == "UTC" else ZoneInfo(timezone)
        with sqlite3.connect(path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_training_settings "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT OR IGNORE INTO player_training_settings(key,value) VALUES ('timezone',?)",
                (timezone,),
            )
            stored_timezone = connection.execute(
                "SELECT value FROM player_training_settings WHERE key='timezone'"
            ).fetchone()
            if stored_timezone != (timezone,):
                raise RequestConflict("training quota timezone differs from stored configuration")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_training_grants ("
                "id INTEGER PRIMARY KEY, owner TEXT NOT NULL, budget_day TEXT NOT NULL, "
                "units INTEGER NOT NULL CHECK(units > 0), "
                "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS player_training_grants_owner_day "
                "ON player_training_grants(owner,budget_day)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_training_requests ("
                "run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, agent_id TEXT NOT NULL, "
                "seed INTEGER NOT NULL, units INTEGER NOT NULL, request_key TEXT NOT NULL, "
                "budget_day TEXT NOT NULL, status TEXT NOT NULL "
                "CHECK(status IN ('pending_dispatch','dispatched')), "
                "scheduler_job TEXT, UNIQUE(owner, request_key))"
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(player_training_requests)")
            }
            if "config_sha256" not in columns:
                connection.execute(
                    "ALTER TABLE player_training_requests ADD COLUMN config_sha256 TEXT"
                )
            if "settled_units" not in columns:
                connection.execute(
                    "ALTER TABLE player_training_requests ADD COLUMN settled_units INTEGER"
                )
            for name, kind in (
                ("parent_run_id", "TEXT"),
                ("parent_unit", "INTEGER"),
                ("parent_sha256", "TEXT"),
                ("player_config_json", "TEXT"),
                ("player_config_sha256", "TEXT"),
                ("runtime_provenance_json", "TEXT"),
                ("runtime_provenance_sha256", "TEXT"),
                ("runtime_lineage_verified", "INTEGER NOT NULL DEFAULT 0"),
                ("pool_selection", "TEXT"),
            ):
                if name not in columns:
                    connection.execute(
                        f"ALTER TABLE player_training_requests ADD COLUMN {name} {kind}"
                    )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_final_evaluations ("
                "run_id TEXT PRIMARY KEY, checkpoint_sha256 TEXT NOT NULL, "
                "report_json TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_checkpoint_evaluations ("
                "run_id TEXT NOT NULL, unit INTEGER NOT NULL, checkpoint_sha256 TEXT NOT NULL, "
                "status TEXT NOT NULL CHECK(status IN ('pending','completed','failed')), "
                "report_json TEXT, PRIMARY KEY(run_id,unit))"
            )
            evaluation_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(player_checkpoint_evaluations)")
            }
            if "attempts" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE player_checkpoint_evaluations "
                    "ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "failure_code" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE player_checkpoint_evaluations ADD COLUMN failure_code TEXT"
                )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_publication_evaluations ("
                "run_id TEXT NOT NULL, unit INTEGER NOT NULL, owner TEXT NOT NULL, "
                "checkpoint_sha256 TEXT NOT NULL, candidate_json TEXT NOT NULL, "
                "status TEXT NOT NULL CHECK(status IN ('pending','completed','failed')), "
                "attempts INTEGER NOT NULL DEFAULT 0, report_json TEXT, "
                "PRIMARY KEY(run_id,unit))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_snapshot_requests ("
                "snapshot_id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_key TEXT NOT NULL, "
                "run_id TEXT NOT NULL, unit INTEGER NOT NULL, evaluation_sha256 TEXT NOT NULL, "
                "created_at TEXT NOT NULL, status TEXT NOT NULL "
                "CHECK(status IN ('pending','completed','failed')), "
                "attempts INTEGER NOT NULL DEFAULT 0, UNIQUE(owner,request_key))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS player_best_checkpoints ("
                "run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, unit INTEGER NOT NULL, "
                "checkpoint_sha256 TEXT NOT NULL)"
            )

    def runtime_provenance(
        self, run_id: str, *, verify_current: bool = False
    ) -> dict[str, object] | None:
        """Verify a frozen runtime record; old runs retain explicit unknown provenance."""
        from dinorl_engine.rl.training.provenance import (
            capture_runtime_provenance,
            provenance_sha256,
        )

        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT runtime_provenance_json,runtime_provenance_sha256,runtime_lineage_verified "
                "FROM player_training_requests WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RequestConflict("runtime provenance unavailable")
        if row[0] is None and row[1] is None and row[2] == 0:
            return None
        try:
            value = json.loads(row[0])
            if (
                not isinstance(value, dict)
                or value.get("format")
                not in {"player-runtime-provenance-v1", "player-runtime-provenance-v2"}
                or row[2] not in (0, 1)
                or provenance_sha256(value) != row[1]
            ):
                raise ValueError("invalid runtime provenance")
            current = (
                (
                    capture_runtime_provenance(legacy_v1=True)
                    if value["format"] == "player-runtime-provenance-v1"
                    else capture_runtime_provenance()
                )
                if verify_current
                else None
            )
            if verify_current and current != value:
                raise RequestConflict("runtime provenance differs from frozen run")
        except (TypeError, ValueError, OSError) as error:
            raise RequestConflict("runtime provenance invalid") from error
        return {**value, "lineage_verified": bool(row[2])}

    def checkpoint_runtime_matches(self, run_id: str, state: Mapping[str, object]) -> bool:
        """Verify embedded provenance when present without invalidating old checkpoints."""
        if "runtime_provenance" in state:
            try:
                runtime = self.runtime_provenance(run_id)
            except RequestConflict:
                return False
            if runtime is None or state["runtime_provenance"] != {
                key: value for key, value in runtime.items() if key != "lineage_verified"
            }:
                return False
        if "player_training_config" in state:
            from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
            from dinorl_engine.rl.training.config import PPOConfig

            with sqlite3.connect(self.path) as connection:
                row = connection.execute(
                    "SELECT player_config_json,player_config_sha256 "
                    "FROM player_training_requests WHERE run_id=?",
                    (run_id,),
                ).fetchone()
            if row is None:
                return False
            try:
                settings = load_player_config(row[0], row[1]) or PlayerTrainingConfig(
                    REFERENCE_REWARD_SOURCE, PPOConfig()
                )
            except (RequestConflict, ValueError):
                return False
            if state["player_training_config"] != settings.to_mapping():
                return False
        return True

    def _budget_limit(self, connection: sqlite3.Connection, owner: str, day: str) -> int:
        (bonus,) = connection.execute(
            "SELECT COALESCE(SUM(units),0) FROM player_training_grants "
            "WHERE owner=? AND budget_day=?",
            (owner, day),
        ).fetchone()
        return self.daily_limit + int(bonus)

    def grant_units(self, *, owner: str, units: int) -> tuple[str, int]:
        """Credit one account for its current budget day and return its new daily limit."""
        if not owner or type(units) is not int or units <= 0:
            raise ValueError("Indique un compte et un nombre d’unités strictement positif.")
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute("SELECT 1 FROM accounts WHERE username=?", (owner,)).fetchone()
                is None
            ):
                raise RequestConflict(f"Compte introuvable : {owner}")
            day = datetime.now(UTC).astimezone(self.timezone).date().isoformat()
            limit = self._budget_limit(connection, owner, day) + units
            if limit > 2**63 - 1:
                raise ValueError("Le quota total dépasse la capacité de stockage.")
            connection.execute(
                "INSERT INTO player_training_grants(owner,budget_day,units) VALUES (?,?,?)",
                (owner, day, units),
            )
        return day, limit

    def budget(self, *, owner: str) -> dict[str, object]:
        """Show the same current-day reservations used by the atomic submission check."""
        if not owner:
            raise ValueError("owner is required")
        day = datetime.now(UTC).astimezone(self.timezone).date().isoformat()
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN")
            limit = self._budget_limit(connection, owner, day)
            reserved, consumed = connection.execute(
                "SELECT COALESCE(SUM(CASE WHEN settled_units IS NULL THEN units ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN settled_units IS NOT NULL "
                "THEN settled_units ELSE 0 END),0) "
                "FROM player_training_requests WHERE owner=? AND budget_day=?",
                (owner, day),
            ).fetchone()
        if min(reserved, consumed) < 0 or reserved + consumed > limit:
            raise RequestConflict("training budget is inconsistent")
        return {
            "day": day,
            "timezone": str(self.timezone),
            "limit_units": limit,
            "reserved_units": reserved,
            "consumed_units": consumed,
            "remaining_units": limit - reserved - consumed,
        }

    def submit(
        self,
        *,
        owner: str,
        agent_id: str,
        seed: int,
        units: int,
        key: str,
        config_sha256: str,
        parent_run_id: str | None = None,
        parent_unit: int | None = None,
        parent_sha256: str | None = None,
        player_config: PlayerTrainingConfig | None = None,
        pool_selection: str | None = None,
        parent_runtime_recorded: bool | None = None,
    ) -> dict[str, object]:
        if (
            not owner
            or not agent_id
            or not key
            or len(key) > 128
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or type(units) is not int
            or units < 1
            or not isinstance(config_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", config_sha256) is None
            or (player_config is not None and not isinstance(player_config, PlayerTrainingConfig))
            or (
                pool_selection is not None
                and (
                    not isinstance(pool_selection, str)
                    or player_config is None
                    or player_config.opponent_pool is not None
                    or player_config.self_play
                    or (pool_selection == "parent" and parent_run_id is None)
                )
            )
            or (parent_run_id is None and (parent_unit is not None or parent_sha256 is not None))
            or (
                parent_run_id is not None
                and (
                    not isinstance(parent_run_id, str)
                    or re.fullmatch(r"run-[0-9a-f]{32}", parent_run_id) is None
                    or type(parent_unit) is not int
                    or parent_unit < 1
                    or not isinstance(parent_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", parent_sha256) is None
                )
            )
        ):
            raise ValueError("invalid training request")
        day = datetime.now(UTC).astimezone(self.timezone).date().isoformat()
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT run_id,agent_id,seed,units,config_sha256,parent_run_id,parent_unit,"
                "parent_sha256,player_config_sha256,pool_selection,player_config_json "
                "FROM player_training_requests "
                "WHERE owner=? AND request_key=?",
                (owner, key),
            ).fetchone()
            if existing is not None:
                retry_hash = None if player_config is None else player_config.sha256
                if pool_selection is not None and player_config is not None:
                    saved = load_player_config(existing[10], existing[8])
                    if saved is not None:
                        retry_config = replace(
                            player_config,
                            opponent_pool=saved.opponent_pool,
                            self_play=saved.self_play,
                        )
                        retry_hash = retry_config.sha256
                if existing[1:10] != (
                    agent_id,
                    seed,
                    units,
                    config_sha256,
                    parent_run_id,
                    parent_unit,
                    parent_sha256,
                    retry_hash,
                    pool_selection,
                ):
                    raise RequestConflict("idempotency key conflicts")
                return {"run_id": existing[0], "agent_id": agent_id, "seed": seed, "units": units}
            if (
                connection.execute(
                    "SELECT 1 FROM player_agents WHERE id=? AND owner=?", (agent_id, owner)
                ).fetchone()
                is None
            ):
                raise RequestConflict("agent unavailable")
            used = connection.execute(
                "SELECT COALESCE(SUM(COALESCE(settled_units,units)),0) "
                "FROM player_training_requests "
                "WHERE owner=? AND budget_day=?",
                (owner, day),
            ).fetchone()[0]
            if used + units > self._budget_limit(connection, owner, day):
                raise RequestConflict("daily training budget exhausted")
            existing_run = connection.execute(
                "SELECT 1 FROM player_training_requests WHERE agent_id=? AND owner=? "
                "AND (settled_units IS NULL OR settled_units > 0)",
                (agent_id, owner),
            ).fetchone()
            if parent_run_id is None:
                if existing_run is not None:
                    raise RequestConflict("checkpoint required for continuation")
            else:
                if (
                    connection.execute(
                        "SELECT 1 FROM player_training_requests WHERE agent_id=? AND owner=? "
                        "AND settled_units IS NULL",
                        (agent_id, owner),
                    ).fetchone()
                    is not None
                ):
                    raise RequestConflict("agent already has an active run")
                parent = connection.execute(
                    "SELECT seed,config_sha256,settled_units,COALESCE(parent_unit,0),"
                    "player_config_sha256,runtime_provenance_sha256,runtime_lineage_verified,"
                    "runtime_provenance_json,player_config_json "
                    "FROM player_training_requests WHERE run_id=? AND owner=? AND agent_id=?",
                    (parent_run_id, owner, agent_id),
                ).fetchone()
                if (
                    parent is None
                    or parent[0] != seed
                    or parent[1] != config_sha256
                    or parent[2] is None
                    or not parent[3] < parent_unit <= parent[3] + parent[2]
                    or (player_config is None and parent[4] is not None)
                ):
                    raise RequestConflict("parent checkpoint unavailable")
            from dinorl_engine.rl.training.provenance import (
                capture_runtime_provenance,
                provenance_sha256,
                trusted_previous_runtime,
            )

            runtime = capture_runtime_provenance()
            runtime_hash = provenance_sha256(runtime)
            historical_parent = False
            if parent_run_id is not None:
                try:
                    if parent[5] is None and parent[7] is None and parent[6] == 0:
                        if pool_selection is not None:
                            raise RequestConflict("parent runtime provenance invalid")
                    else:
                        parent_runtime = json.loads(parent[7])
                        if (
                            not isinstance(parent_runtime, dict)
                            or parent_runtime.get("format")
                            not in {"player-runtime-provenance-v1", "player-runtime-provenance-v2"}
                            or parent[6] not in (0, 1)
                            or provenance_sha256(parent_runtime) != parent[5]
                        ):
                            raise ValueError("invalid parent runtime")
                        current_parent = (
                            capture_runtime_provenance(legacy_v1=True)
                            if parent_runtime["format"] == "player-runtime-provenance-v1"
                            else runtime
                        )
                        if parent[5] != provenance_sha256(current_parent):
                            historical_parent = (
                                player_config is not None
                                and trusted_previous_runtime(parent_runtime, runtime)
                            )
                            if not historical_parent:
                                raise RequestConflict(
                                    "parent runtime differs from the current runtime"
                                )
                            if parent_runtime_recorded is False:
                                raise RequestConflict("parent runtime provenance invalid")
                except (TypeError, ValueError) as error:
                    raise RequestConflict("parent runtime provenance invalid") from error
            if pool_selection is not None and player_config is not None:
                pool = None
                self_play = pool_selection == "self-play"
                if pool_selection == "parent":
                    parent_settings = load_player_config(parent[8], parent[4])
                    self_play = parent_settings is not None and parent_settings.self_play
                    if not self_play:
                        pool = current_training_pool(
                            None if parent_settings is None else parent_settings.opponent_pool
                        )
                elif pool_selection == "official":
                    pool = training_reference_pool()
                elif not self_play:
                    pool = FrozenOpponentPool.from_mapping(
                        TrainingBotRegistry.freeze_in(connection, owner, pool_selection)
                    )
                player_config = replace(player_config, opponent_pool=pool, self_play=self_play)
            lineage_verified = parent_run_id is None or (
                (parent[5] == runtime_hash or historical_parent) and parent[6] == 1
            )
            run_id = f"run-{uuid.uuid4().hex}"
            connection.execute(
                "INSERT INTO player_training_requests "
                "(run_id,owner,agent_id,seed,units,request_key,budget_day,status,config_sha256,"
                "parent_run_id,parent_unit,parent_sha256,player_config_json,player_config_sha256,"
                "runtime_provenance_json,runtime_provenance_sha256,runtime_lineage_verified,"
                "pool_selection) VALUES (?,?,?,?,?,?,?,'pending_dispatch',?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    owner,
                    agent_id,
                    seed,
                    units,
                    key,
                    day,
                    config_sha256,
                    parent_run_id,
                    parent_unit,
                    parent_sha256,
                    None
                    if player_config is None
                    else json.dumps(
                        player_config.to_mapping(),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    None if player_config is None else player_config.sha256,
                    json.dumps(runtime, sort_keys=True, separators=(",", ":"), allow_nan=False),
                    runtime_hash,
                    int(lineage_verified),
                    pool_selection,
                ),
            )
        return {"run_id": run_id, "agent_id": agent_id, "seed": seed, "units": units}

    def _mark_dispatched(
        self, run_id: str, job_id: str, connection: sqlite3.Connection | None = None
    ) -> None:
        if connection is None:
            with sqlite3.connect(self.path) as owned:
                self._mark_dispatched(run_id, job_id, owned)
        else:
            changed = connection.execute(
                "UPDATE player_training_requests SET status='dispatched', scheduler_job=? "
                "WHERE run_id=? AND status='pending_dispatch' AND settled_units IS NULL",
                (job_id, run_id),
            )
            if changed.rowcount != 1:
                raise RequestConflict("training request is no longer pending")

    def dispatch_one(self, scheduler: OrchestrationStore) -> str | None:
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT run_id,owner,units,config_sha256 FROM player_training_requests "
                "WHERE status='pending_dispatch' AND settled_units IS NULL ORDER BY rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            run_id, owner, units, config_hash = row
            if (
                not isinstance(config_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", config_hash) is None
            ):
                raise RequestConflict("training configuration is not frozen")
            job_id = scheduler.submit_training(
                owner_id=owner, run_id=run_id, budget_units=units, key=f"player-{run_id}"
            )
            self._mark_dispatched(run_id, job_id, connection)
            return str(run_id)

    def cancel_before_dispatch(
        self, scheduler: OrchestrationStore, *, owner: str, run_id: str
    ) -> str | None:
        """Cancel a pending outbox request, including a scheduler job left by a crash."""
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status,settled_units FROM player_training_requests "
                "WHERE run_id=? AND owner=?",
                (run_id, owner),
            ).fetchone()
            if row is None:
                raise RequestConflict("training request unavailable")
            if row[0] != "pending_dispatch":
                return None
            if row[1] == 0:
                return "cancelled"
            if row[1] is not None:
                raise RequestConflict("pending request has an invalid settlement")
            with sqlite3.connect(scheduler.database_path) as scheduler_connection:
                job = scheduler_connection.execute(
                    "SELECT job_id FROM jobs WHERE run_id=?", (run_id,)
                ).fetchone()
            if job is not None:
                state = scheduler.status(job[0])
                if state.get("owner_id") != owner or state.get("run_id") != run_id:
                    raise RequestConflict("scheduler provenance differs")
                if state["status"] in {"queued", "running", "evaluating"}:
                    scheduler.cancel(job[0])
                    state = scheduler.status(job[0])
                if state["status"] != "cancelled" or state["validated_units"] != 0:
                    self._mark_dispatched(run_id, job[0], connection)
                    return str(state["status"])
            connection.execute(
                "UPDATE player_training_requests SET settled_units=0 WHERE run_id=? AND owner=?",
                (run_id, owner),
            )
            return "cancelled"

    def settle(self, scheduler: OrchestrationStore, run_id: str) -> int:
        """Release unused reserved units once a verified scheduler run is terminal."""
        status = scheduler.status_for_run(run_id)
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner,units,scheduler_job,status,settled_units "
                "FROM player_training_requests WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if (
                row is None
                or row[3] != "dispatched"
                or row[0] != status.get("owner_id")
                or row[2] != status.get("job_id")
                or row[1] != status.get("reserved_units")
            ):
                raise RequestConflict("scheduler and request do not match")
            used = status.get("validated_units")
            if (
                status.get("status") not in {"completed", "failed", "cancelled"}
                or type(used) is not int
                or not 0 <= used <= row[1]
                or status.get("released_units") != row[1] - used
            ):
                raise RequestConflict("run is not settled")
            if row[4] is not None and row[4] != used:
                raise RequestConflict("settlement differs from previous result")
            connection.execute(
                "UPDATE player_training_requests SET settled_units=? WHERE run_id=?", (used, run_id)
            )
            return used


def run_pending_training(
    requests: TrainingRequests, scheduler: OrchestrationStore, *, root: Path, config: object
) -> str | None:
    """Run at most one unit using only server-stored, owner-bound request data."""
    from dinorl_engine.rl.orchestration.player_ppo import (
        PPORecoveryBridge,
        compatible_player_config_hash,
        player_metadata,
        run_real_player_unit,
    )
    from dinorl_engine.rl.s6_config import S6Config
    from dinorl_engine.rl.training.provenance import PlayerRuntimeMismatch

    if not isinstance(config, S6Config):
        raise ValueError("a validated S6 configuration is required")
    cache: dict[str, tuple[str, int, int, PlayerTrainingConfig | None]] = {}

    def binding(job: str) -> tuple[str, int, int, PlayerTrainingConfig | None]:
        if job not in cache:
            status = scheduler.status(job)
            run_id, owner = status.get("run_id"), status.get("owner_id")
            if not isinstance(run_id, str) or not re.fullmatch(r"run-[0-9a-f]{32}", run_id):
                raise RequestConflict("invalid run identity")
            with sqlite3.connect(requests.path) as connection:
                row = connection.execute(
                    "SELECT owner,seed,units,config_sha256,player_config_sha256,player_config_json "
                    "FROM player_training_requests WHERE run_id=?",
                    (run_id,),
                ).fetchone()
            if (
                row is None
                or row[0] != owner
                or row[2] != status.get("reserved_units")
                or not compatible_player_config_hash(config, row[3])
            ):
                raise RequestConflict("training request does not match scheduler")
            player_config = load_player_config(row[5], row[4])
            cache[job] = (run_id, row[1], row[2], player_config)
        return cache[job]

    def bridge(job: str) -> PPORecoveryBridge:
        run_id, seed, units, player_config = binding(job)
        with sqlite3.connect(requests.path) as connection:
            row = connection.execute(
                "SELECT parent_run_id,parent_unit,parent_sha256,owner,agent_id,config_sha256 "
                "FROM player_training_requests WHERE run_id=?",
                (run_id,),
            ).fetchone()
            parent_row = (
                None
                if row[0] is None
                else connection.execute(
                    "SELECT units,seed,config_sha256,settled_units,COALESCE(parent_unit,0),"
                    "player_config_sha256,player_config_json "
                    "FROM player_training_requests WHERE run_id=? AND owner=? AND agent_id=?",
                    (row[0], row[3], row[4]),
                ).fetchone()
            )
        result = PPORecoveryBridge(
            root / run_id,
            run_id=run_id,
            units=units,
            metadata=player_metadata(
                config, seed=seed, player_config=player_config, config_sha256=row[5]
            ),
            base_unit=0 if row[1] is None else row[1],
            runtime_validator=lambda state: requests.checkpoint_runtime_matches(run_id, state),
        )
        if row[0] is not None:
            if (
                not isinstance(row[0], str)
                or re.fullmatch(r"run-[0-9a-f]{32}", row[0]) is None
                or type(row[1]) is not int
                or parent_row is None
                or parent_row[1] != seed
                or not compatible_player_config_hash(config, parent_row[2])
                or parent_row[3] is None
                or not parent_row[4] < row[1] <= parent_row[4] + parent_row[3]
            ):
                raise RequestConflict("parent checkpoint unavailable")
            parent_player_config = load_player_config(parent_row[6], parent_row[5])
            from dinorl_engine.rl.training.config import PPOConfig
            from dinorl_engine.rl.training.player_config import branch_transfer_kind

            effective_parent = parent_player_config or PlayerTrainingConfig(
                config.reward_dsl, PPOConfig()
            )
            effective_child = player_config or PlayerTrainingConfig(config.reward_dsl, PPOConfig())
            transfer_kind = branch_transfer_kind(effective_parent, effective_child)
            from dinorl_engine.rl.training.provenance import (
                capture_runtime_provenance,
                trusted_previous_runtime,
            )

            old_runtime = requests.runtime_provenance(row[0])
            historical = False
            if old_runtime is not None:
                previous = {
                    key: value for key, value in old_runtime.items() if key != "lineage_verified"
                }
                current = capture_runtime_provenance(
                    legacy_v1=previous["format"] == "player-runtime-provenance-v1"
                )
                if previous != current:
                    historical = trusted_previous_runtime(previous, current)
                    if not historical:
                        raise PlayerRuntimeMismatch("parent runtime provenance invalid")
                    transfer_kind = "weights_only"
            parent = PPORecoveryBridge(
                root / row[0],
                run_id=row[0],
                units=parent_row[0],
                metadata=player_metadata(
                    config,
                    seed=seed,
                    player_config=parent_player_config,
                    config_sha256=parent_row[2],
                ),
                base_unit=parent_row[4],
                runtime_validator=lambda state: requests.checkpoint_runtime_matches(row[0], state),
            )
            result.fork_from(
                parent,
                parent_unit=row[1],
                transfer_kind=transfer_kind,
                parent_config=effective_parent,
                child_config=effective_child,
                historical=historical,
            )
            baseline = result.recovery._read_record(result.units_path / f"unit-{row[1]}")
            if baseline is None or baseline.files.get("model.zip") != row[2]:
                raise RequestConflict("parent checkpoint hash mismatch")
        return result

    def check_runtime(job: str) -> None:
        try:
            requests.runtime_provenance(binding(job)[0], verify_current=True)
        except RequestConflict as error:
            raise PlayerRuntimeMismatch("runtime provenance invalid") from error

    def recovery_runtime(job: str) -> dict[str, object] | None:
        value = requests.runtime_provenance(binding(job)[0])
        return (
            None
            if value is None
            else {key: item for key, item in value.items() if key != "lineage_verified"}
        )

    return run_real_player_unit(
        scheduler,
        bridge_for_job=bridge,
        config_for_job=lambda job: (config, binding(job)[1]),
        player_config_for_job=lambda job: binding(job)[3],
        runtime_check_for_job=check_runtime,
        runtime_provenance_for_job=recovery_runtime,
    )
