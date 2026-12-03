"""Local standalone application for the scripted match and replay path."""

import hashlib
import json
import math
import re
import secrets
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from dinorl_engine.core.constants import MAP_ID, Actor
from dinorl_engine.match.replay import ReplayControllerDescriptor
from dinorl_engine.match.runner import run_controller_match
from dinorl_engine.standalone.accounts import initialize_accounts
from dinorl_engine.standalone.jobs import JobConflict, JobStore
from dinorl_engine.standalone.match_participants import replay_participants
from dinorl_engine.standalone.training_bot_routes import training_bot_routes
from dinorl_engine.standalone.training_bots import (
    TrainingBotRegistry,
    current_reference_id,
    training_reference,
    training_reference_pool,
)
from dinorl_engine.standalone.training_summary import best_unit, checkpoint_catalog_digest

_STARTER_SHA256 = "50018e5c7b87ea369d0e01b4f2d4be9f1a24e3cab554c8170886fd6fb3c065e5"
_STARTER_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts/rl/starter-zero-v1/weights.safetensors"
)


def create_app(
    *,
    database: Path | None = None,
    beta: bool = False,
    secret_key: str | None = None,
    timezone: str = "UTC",
    training_config: Path | None = None,
    training_scheduler: Path | None = None,
    training_root: Path | None = None,
) -> Flask:
    app = Flask(__name__)

    @app.errorhandler(sqlite3.OperationalError)
    def unavailable_database(error):  # type: ignore[no-untyped-def]
        return jsonify(error="Service temporairement indisponible. Réessayez dans un instant."), 503

    # A valid 32 KiB UTF-8 reward can expand to six JSON bytes per escaped byte.
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
    if beta:
        if secret_key is None or len(secret_key) < 32:
            raise ValueError("beta requires a secret key of at least 32 characters")
        app.secret_key = secret_key
        app.config.update(
            SESSION_COOKIE_SECURE=True, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax"
        )
    database_path = (
        database if database is not None else Path(app.instance_path) / "matches.sqlite3"
    )
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS matches "
            "(id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "result TEXT NOT NULL, replay TEXT, replay_sha256 TEXT, replay_size INTEGER, "
            "replay_purged_at TEXT)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS player_agents "
            "(id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, "
            "starter_sha256 TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        columns = {row[1]: row for row in connection.execute("PRAGMA table_info(matches)")}
        if "replay_sha256" not in columns:
            connection.execute("ALTER TABLE matches RENAME TO matches_legacy")
            connection.execute(
                "CREATE TABLE matches (id TEXT PRIMARY KEY, created_at TEXT NOT NULL "
                "DEFAULT CURRENT_TIMESTAMP, result TEXT NOT NULL, replay TEXT, "
                "replay_sha256 TEXT, replay_size INTEGER, replay_purged_at TEXT)"
            )
            for match_id, created_at, result, replay in connection.execute(
                "SELECT id, created_at, result, replay FROM matches_legacy"
            ).fetchall():
                replay = json.dumps(
                    json.loads(replay), ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                content = replay.encode("utf-8")
                connection.execute(
                    "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, NULL)",
                    (
                        match_id,
                        created_at,
                        result,
                        replay,
                        hashlib.sha256(content).hexdigest(),
                        len(content),
                    ),
                )
            connection.execute("DROP TABLE matches_legacy")
    jobs = JobStore(database_path, timezone=timezone)
    bot_registry = TrainingBotRegistry(database_path)
    app.register_blueprint(training_bot_routes(bot_registry, jobs, beta=beta))
    from dinorl_engine.standalone.official_matches import initialize as initialize_official_matches
    from dinorl_engine.standalone.private_matches import initialize as initialize_private_matches

    initialize_private_matches(database_path)
    initialize_official_matches(database_path)
    if (training_config is None) != (training_scheduler is None):
        raise ValueError("training configuration and scheduler must be provided together")
    training = None
    scheduler = None
    frozen_training_config = None
    if training_config is not None and training_scheduler is not None:
        from dinorl_engine.rl.orchestration.database import OrchestrationStore
        from dinorl_engine.rl.s6_config import S6Config
        from dinorl_engine.standalone.training_requests import TrainingRequests

        if database_path.resolve() == training_scheduler.resolve():
            raise ValueError("training scheduler must use a separate database")
        frozen_training_config = S6Config.load(training_config)
        if frozen_training_config.starter_weights_sha256 != _STARTER_SHA256:
            raise ValueError("player starter hash differs from starter-zero-v1")
        scheduler = OrchestrationStore(training_scheduler)
        training = TrainingRequests(database_path, timezone=timezone)
    if beta:
        initialize_accounts(database_path)
    pvp_enabled = (
        beta
        and training is not None
        and scheduler is not None
        and training_root is not None
        and frozen_training_config is not None
    )
    if (
        beta
        and training is not None
        and scheduler is not None
        and training_root is not None
        and frozen_training_config is not None
    ):
        from dinorl_engine.standalone import arena, pvp_matches, pvp_publications, pvp_routes

        pvp_publications.initialize(database_path)
        pvp_matches.initialize(database_path)
        arena.initialize(database_path)
        app.register_blueprint(
            pvp_routes.routes(
                pvp_publications.Publications(
                    training, scheduler, training_root, frozen_training_config
                ),
                match_limit=jobs.daily_limit,
            )
        )
    dummy_hash = generate_password_hash(secrets.token_urlsafe(32)) if beta else ""

    @app.before_request
    def protect():  # type: ignore[no-untyped-def]
        if not beta:
            return None
        if request.endpoint in {"static", "login", "login_page"}:
            return None
        if not session.get("user"):
            if request.endpoint == "index":
                return redirect(url_for("login_page"))
            return jsonify(error="Authentification requise."), 401
        with sqlite3.connect(database_path) as connection:
            active = connection.execute(
                "SELECT a.active FROM accounts a JOIN sessions s ON s.username=a.username "
                "WHERE a.username=? AND s.token_hash=? "
                "AND s.created_at >= datetime('now', '-12 hours')",
                (session["user"], hashlib.sha256(str(session.get("sid", "")).encode()).hexdigest()),
            ).fetchone()
        if active != (1,):
            session.clear()
            return jsonify(error="Authentification requise."), 401
        if request.method == "POST" and not secrets.compare_digest(
            str(session.get("csrf", "")).encode("utf-8"),
            request.headers.get("X-CSRF-Token", "").encode("utf-8"),
        ):
            return jsonify(error="Jeton CSRF invalide."), 403
        return None

    @app.after_request
    def security_headers(response):  # type: ignore[no-untyped-def]
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/login")
    def login():  # type: ignore[no-untyped-def]
        if not beta or not request.is_json:
            return jsonify(error="Connexion indisponible."), 400
        value = request.get_json(silent=True)
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("username"), str)
            or not isinstance(value.get("password"), str)
        ):
            return jsonify(error="Identifiants invalides."), 400
        address = request.remote_addr or "unknown"
        with sqlite3.connect(database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM login_attempts WHERE created_at < datetime('now','-15 minutes')"
            )
            attempts = connection.execute(
                "SELECT COUNT(*) FROM login_attempts WHERE address=?", (address,)
            ).fetchone()[0]
            if attempts >= 10:
                return jsonify(error="Trop de tentatives."), 429
            connection.execute("INSERT INTO login_attempts(address) VALUES (?)", (address,))
            row = connection.execute(
                "SELECT password_hash, active FROM accounts WHERE username=?", (value["username"],)
            ).fetchone()
        valid = check_password_hash(row[0] if row else dummy_hash, value["password"])
        if not valid or not row or row[1] != 1:
            return jsonify(error="Identifiants invalides."), 401
        session.clear()
        session["user"] = value["username"]
        session["csrf"] = secrets.token_urlsafe(32)
        session["sid"] = secrets.token_urlsafe(32)
        with sqlite3.connect(database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT password_hash,active FROM accounts WHERE username=?", (value["username"],)
            ).fetchone()
            if current != row:
                session.clear()
                return jsonify(error="Identifiants invalides."), 401
            connection.execute(
                "DELETE FROM sessions WHERE created_at < datetime('now', '-12 hours')"
            )
            connection.execute(
                "INSERT INTO sessions(token_hash, username) VALUES (?, ?)",
                (hashlib.sha256(session["sid"].encode()).hexdigest(), session["user"]),
            )
        return jsonify(csrf=session["csrf"])

    @app.get("/login")
    def login_page():  # type: ignore[no-untyped-def]
        if not beta:
            return "Not found", 404
        return render_template("login.html")

    @app.get("/api/session")
    def session_info():  # type: ignore[no-untyped-def]
        return jsonify(csrf=session.get("csrf") if beta else None)

    @app.post("/logout")
    def logout():  # type: ignore[no-untyped-def]
        if beta:
            with sqlite3.connect(database_path) as connection:
                connection.execute(
                    "DELETE FROM sessions WHERE token_hash=?",
                    (hashlib.sha256(session["sid"].encode()).hexdigest(),),
                )
        session.clear()
        return jsonify(ok=True)

    @app.get("/")
    def index():  # type: ignore[no-untyped-def]
        from dinorl_engine.rl.rewards.dsl import DECISION_PROFILE, REWARD_PROFILE

        catalogs = {
            profile.entrypoint: {
                "types": sorted(profile.types),
                "constants": sorted(profile.constants),
                "builtins": sorted(profile.builtins),
                "fields": sorted({field for path in profile.fields for field in path}),
            }
            for profile in (REWARD_PROFILE, DECISION_PROFILE)
        }
        return render_template(
            "index.html",
            controllers=[
                {"id": bot.id, "name": bot.name} for bot in training_reference_pool().members
            ],
            beta=beta,
            username=session.get("user") if beta else None,
            training_enabled=training is not None,
            pvp_enabled=pvp_enabled,
            reference_reward=(frozen_training_config.reward_dsl if frozen_training_config else ""),
            dsl_catalogs=catalogs,
        )

    @app.post("/api/reward/guided")
    def guided_reward():  # type: ignore[no-untyped-def]
        from dinorl_engine.rl.rewards.guided import guided_reward_source
        from dinorl_engine.rl.rewards.runtime import compile_reward

        if training is None:
            return jsonify(error="Entraînement indisponible."), 503
        try:
            source = guided_reward_source(request.get_json(silent=True))
        except ValueError:
            return jsonify(error="Coefficients de récompense invalides."), 400
        return jsonify(source=source, warnings=list(compile_reward(source).warnings))

    @app.post("/api/reward/validate")
    def validate_reward():  # type: ignore[no-untyped-def]
        from dinorl_engine.rl.rewards.dsl import RewardParseError, RewardTypeError
        from dinorl_engine.rl.rewards.runtime import compile_reward

        if training is None:
            return jsonify(error="Entraînement indisponible."), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != {"source"}:
            return jsonify(error="Programme de récompense invalide."), 400
        source = data["source"]
        if not isinstance(source, str) or not source.strip():
            return jsonify(error="Le programme ne peut pas être vide."), 400
        try:
            program = compile_reward(source)
        except (RewardParseError, RewardTypeError) as error:
            return jsonify(
                error=str(error), code=error.code, line=error.span.line, column=error.span.column
            ), 400
        except (UnicodeError, RecursionError):
            return jsonify(error="Encodage ou imbrication du programme invalide."), 400
        return jsonify(warnings=list(program.warnings))

    @app.post("/api/agents/<agent_id>/training")
    def submit_training(agent_id: str):  # type: ignore[no-untyped-def]
        from dinorl_engine.rl.orchestration.player_ppo import player_config_sha256
        from dinorl_engine.rl.rewards.dsl import RewardParseError, RewardTypeError
        from dinorl_engine.rl.training.config import PPOConfig
        from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None or frozen_training_config is None:
            return jsonify(error="Entraînement indisponible."), 503
        value = request.get_json(silent=True)
        if not isinstance(value, dict) or set(value) - {"player_config", "pool_selection"} not in (
            {"seed", "units"},
            {"seed", "units", "parent_run_id", "parent_unit", "parent_sha256"},
        ):
            return jsonify(error="Paramètres invalides."), 400
        parent_runtime_recorded = None
        if "parent_run_id" in value:
            parent_id = value["parent_run_id"]
            if not isinstance(parent_id, str):
                return jsonify(error="Paramètres invalides."), 400
            if type(value["parent_unit"]) is not int or value["parent_unit"] <= 0:
                return jsonify(error="Checkpoint indisponible."), 409
            checkpoints = training_checkpoints(parent_id, selected_unit=value["parent_unit"])
            if not hasattr(checkpoints, "get_json") or checkpoints.status_code != 200:
                return jsonify(error="Checkpoint indisponible."), 409
            available = checkpoints.get_json()
            selected = next(
                (
                    item
                    for item in available
                    if item["unit"] == value["parent_unit"]
                    and item["sha256"] == value["parent_sha256"]
                ),
                None,
            )
            if selected is None:
                return jsonify(error="Checkpoint indisponible."), 409
            parent_runtime_recorded = selected["runtime_provenance_recorded"]
            with sqlite3.connect(database_path) as connection:
                parent = connection.execute(
                    "SELECT config_sha256 FROM player_training_requests WHERE run_id=? AND owner=?",
                    (parent_id, session["user"] if beta else "local"),
                ).fetchone()
            if parent is None or not isinstance(parent[0], str):
                return jsonify(error="Checkpoint indisponible."), 409
            selected_config_sha256 = parent[0]
        else:
            selected_config_sha256 = player_config_sha256(frozen_training_config)
        try:
            if "player_config" in value and (
                not isinstance(value["player_config"], dict)
                or "opponent_pool" in value["player_config"]
                or "self_play" in value["player_config"]
            ):
                return jsonify(error="Paramètres invalides."), 400
            player_config = (
                None
                if "player_config" not in value
                else PlayerTrainingConfig.from_mapping(value["player_config"])
            )
            pool_selection = value.get("pool_selection")
            if pool_selection is None:
                pool_selection = "parent" if "parent_run_id" in value else "official"
            if player_config is None:
                player_config = PlayerTrainingConfig(frozen_training_config.reward_dsl, PPOConfig())
            result = training.submit(
                owner=session["user"] if beta else "local",
                agent_id=agent_id,
                seed=value["seed"],
                units=value["units"],
                key=request.headers.get("Idempotency-Key", ""),
                config_sha256=selected_config_sha256,
                parent_run_id=value.get("parent_run_id"),
                parent_unit=value.get("parent_unit"),
                parent_sha256=value.get("parent_sha256"),
                player_config=player_config,
                pool_selection=pool_selection,
                parent_runtime_recorded=parent_runtime_recorded,
            )
        except (RewardParseError, RewardTypeError) as error:
            return jsonify(
                error=f"Récompense invalide : {error}",
                code=error.code,
                line=error.span.line,
                column=error.span.column,
            ), 400
        except ValueError:
            return jsonify(error="Paramètres invalides."), 400
        except RequestConflict as error:
            messages = {
                "daily training budget exhausted": (
                    "budget_exhausted",
                    "Budget insuffisant pour le nombre d’unités demandé.",
                ),
                "checkpoint required for continuation": (
                    "checkpoint_required",
                    "Choisissez un checkpoint pour continuer cet agent.",
                ),
                "agent already has an active run": (
                    "agent_busy",
                    "Cet agent a déjà un entraînement en attente ou en cours.",
                ),
                "parent checkpoint unavailable": (
                    "checkpoint_unavailable",
                    "Le checkpoint choisi est indisponible.",
                ),
                "parent runtime differs from the current runtime": (
                    "checkpoint_provenance",
                    "Le checkpoint provient d’une version différente du moteur ; "
                    "sa continuation est indisponible sur ce serveur.",
                ),
                "parent runtime provenance invalid": (
                    "checkpoint_provenance",
                    "La provenance du checkpoint ne peut pas être vérifiée ; "
                    "sa continuation est indisponible.",
                ),
            }
            code, message = messages.get(
                str(error), ("request_conflict", "Demande impossible : agent ou clé indisponible.")
            )
            return jsonify(error=message, code=code), 409
        detail = training_status(str(result["run_id"]))
        if not hasattr(detail, "get_json") or detail.status_code != 200:
            return jsonify(error="Statut de la demande temporairement indisponible."), 503
        return jsonify(
            **result,
            status=detail.get_json()["status"],
            warnings=[] if player_config is None else list(player_config.warnings),
        ), 202

    @app.get("/api/training-budget")
    def training_budget():  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None:
            return jsonify(error="Budget indisponible."), 503
        try:
            return jsonify(training.budget(owner=session["user"] if beta else "local"))
        except RequestConflict:
            return jsonify(error="Budget temporairement indisponible."), 503

    @app.get("/api/training/<run_id>")
    def training_status(run_id: str):  # type: ignore[no-untyped-def]
        if training is None or scheduler is None:
            return jsonify(error="Entraînement indisponible."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT agent_id,seed,units,status,scheduler_job,player_config_json,"
                "player_config_sha256,settled_units,COALESCE(parent_unit,0),parent_run_id,"
                "config_sha256 "
                "FROM player_training_requests "
                "WHERE run_id=? AND owner=?",
                (run_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Entraînement introuvable."), 404
        detail = {
            "run_id": run_id,
            "agent_id": row[0],
            "seed": row[1],
            "units": row[2],
            "status": row[3],
            "validated_units": 0,
            "failure_code": None,
            "phase": None,
            "heartbeat_at": None,
            "reconciliation_pending": False,
        }
        from dinorl_engine.standalone.training_requests import RequestConflict, load_player_config

        try:
            player_config = load_player_config(row[5], row[6])
        except RequestConflict:
            return jsonify(error="Configuration de l’entraînement invalide."), 503
        detail["player_config"] = None if player_config is None else player_config.to_mapping()
        from dinorl_engine.rl.orchestration.player_ppo import compatible_player_config_hash
        from dinorl_engine.rl.training.config import PPOConfig
        from dinorl_engine.rl.training.player_config import PlayerTrainingConfig
        from dinorl_engine.standalone.checkpoint_evaluations import list_checkpoint_evaluations

        effective = player_config
        if (
            effective is None
            and frozen_training_config is not None
            and compatible_player_config_hash(frozen_training_config, row[10])
        ):
            effective = PlayerTrainingConfig(frozen_training_config.reward_dsl, PPOConfig())
        detail["effective_config"] = None if effective is None else effective.to_mapping()
        detail["start_unit"], detail["parent_run_id"] = row[8], row[9]
        if row[4] is None and row[7] == 0:
            detail["status"] = "cancelled"
        if row[4] is not None:
            state = scheduler.status(row[4])
            if state.get("owner_id") != owner or state.get("run_id") != run_id:
                return jsonify(error="Statut indisponible."), 503
            detail.update(status=state["status"], validated_units=state["validated_units"])
            detail["failure_code"] = state.get("failure_code")
            detail["phase"] = state.get("phase")
            detail["heartbeat_at"] = state.get("heartbeat_at")
            detail["reconciliation_pending"] = state.get("reconciliation_pending") == 1
        last = row[8] + detail["validated_units"]
        detail["last_unit"] = last
        evaluations = list_checkpoint_evaluations(database_path, run_id=run_id)
        last_evaluation = next((entry for entry in evaluations if entry["unit"] == last), None)
        with sqlite3.connect(database_path) as connection:
            final = connection.execute(
                "SELECT checkpoint_sha256,report_json FROM player_final_evaluations WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if final is not None and (
            last_evaluation is None or last_evaluation["status"] != "completed"
        ):
            final_report = json.loads(final[1])
            if final_report.get("unit") == last:
                last_evaluation = {
                    "unit": last,
                    "status": "completed",
                    "checkpoint_sha256": final[0],
                    "evaluation": final_report.get("evaluation"),
                }
                evaluations.append(last_evaluation)
        detail["last_evaluation"] = last_evaluation
        detail["best_unit"] = best_unit(evaluations, base=row[8], last=last)
        return jsonify(detail)

    @app.get("/api/training")
    def training_list():  # type: ignore[no-untyped-def]
        if training is None or scheduler is None:
            return jsonify(error="Entraînement indisponible."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            rows = connection.execute(
                "SELECT r.run_id,r.agent_id,r.seed,r.units,r.status,r.scheduler_job,"
                "r.settled_units,a.name,COALESCE(r.parent_unit,0),r.parent_run_id,r.budget_day "
                "FROM player_training_requests r "
                "LEFT JOIN player_agents a ON a.id=r.agent_id AND a.owner=r.owner "
                "WHERE r.owner=? ORDER BY r.rowid DESC",
                (owner,),
            ).fetchall()
        output = []
        for (
            run_id,
            agent_id,
            seed,
            units,
            state,
            job_id,
            settled_units,
            agent_name,
            start_unit,
            parent_run_id,
            budget_day,
        ) in rows:
            validated = 0
            failure_code = None
            can_cancel = state == "pending_dispatch" and settled_units is None
            reconciliation_pending = False
            phase = heartbeat_at = None
            if job_id is None and settled_units == 0:
                state = "cancelled"
            if job_id is not None:
                job = scheduler.status(job_id)
                if job.get("owner_id") != owner or job.get("run_id") != run_id:
                    return jsonify(error="Statut indisponible."), 503
                state, validated = job["status"], job["validated_units"]
                failure_code = job.get("failure_code")
                reconciliation_pending = job.get("reconciliation_pending") == 1
                phase, heartbeat_at = job.get("phase"), job.get("heartbeat_at")
                can_cancel = state in {
                    "queued",
                    "running",
                    "evaluating",
                } and not job.get("cancel_requested")
            output.append(
                {
                    "run_id": run_id,
                    "agent_id": agent_id,
                    "agent_name": agent_name,
                    "start_unit": start_unit,
                    "last_unit": start_unit + validated,
                    "parent_run_id": parent_run_id,
                    "date": budget_day,
                    "seed": seed,
                    "units": units,
                    "status": state,
                    "validated_units": validated,
                    "failure_code": failure_code,
                    "phase": phase,
                    "heartbeat_at": heartbeat_at,
                    "reconciliation_pending": reconciliation_pending,
                    "can_cancel": can_cancel,
                    "resume_ready": settled_units is not None and settled_units > 0,
                }
            )
        return jsonify(output)

    @app.post("/api/training/<run_id>/cancel")
    def cancel_training(run_id: str):  # type: ignore[no-untyped-def]
        from dinorl_engine.rl.orchestration.database import OrchestrationError
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None or scheduler is None:
            return jsonify(error="Entraînement indisponible."), 503
        owner = session["user"] if beta else "local"
        try:
            pending_status = training.cancel_before_dispatch(scheduler, owner=owner, run_id=run_id)
        except RequestConflict:
            return jsonify(error="Entraînement introuvable ou annulation impossible."), 409
        if pending_status is not None:
            return jsonify(status=pending_status)
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT scheduler_job FROM player_training_requests WHERE run_id=? AND owner=?",
                (run_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Entraînement introuvable."), 404
        if row[0] is None:
            return jsonify(error="La demande est temporairement indisponible."), 409
        try:
            state = scheduler.status(row[0])
            if state.get("owner_id") != owner or state.get("run_id") != run_id:
                return jsonify(error="Entraînement introuvable."), 404
            scheduler.cancel(row[0])
            state = scheduler.status(row[0])
            if state["status"] == "cancelled":
                training.settle(scheduler, run_id)
        except OrchestrationError:
            return jsonify(error="Annulation impossible pour cet état."), 409
        return jsonify(status=state["status"])

    @app.get("/api/training/<run_id>/checkpoints")
    def training_checkpoints(
        run_id: str, *, selected_unit: int | None = None, catalog: bool = False
    ):  # type: ignore[no-untyped-def]
        if (
            training is None
            or scheduler is None
            or frozen_training_config is None
            or training_root is None
        ):
            return jsonify(error="Checkpoints indisponibles."), 503
        owner = session["user"] if beta else "local"
        if re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None:
            return jsonify(error="Entraînement introuvable."), 404
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT seed,units,scheduler_job,config_sha256,COALESCE(parent_unit,0),"
                "player_config_json,player_config_sha256,settled_units "
                "FROM player_training_requests "
                "WHERE run_id=? AND owner=?",
                (run_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Entraînement introuvable."), 404
        from dinorl_engine.rl.orchestration.player_ppo import compatible_player_config_hash

        if not compatible_player_config_hash(frozen_training_config, row[3]):
            return jsonify(error="Configuration du checkpoint indisponible."), 503
        if row[2] is None:
            return jsonify([])
        state = scheduler.status(row[2])
        if state.get("owner_id") != owner or state.get("run_id") != run_id:
            return jsonify(error="Statut indisponible."), 503
        validated = state.get("validated_units")
        if type(validated) is not int or validated < 0:
            return jsonify(error="Statut indisponible."), 503
        if catalog:
            validated = min(validated, row[7] or 0)
        from dinorl_engine.rl.orchestration.player_ppo import player_metadata
        from dinorl_engine.rl.training.runner import (
            AtomicRecoveryStore,
            _metrics_from_mapping,
            _metrics_mapping,
        )
        from dinorl_engine.standalone.training_requests import RequestConflict, load_player_config

        try:
            player_config = load_player_config(row[5], row[6])
        except RequestConflict:
            return jsonify(error="Configuration du checkpoint invalide."), 503

        recovery_root = training_root / run_id / "recovery"
        if validated > 0 and not (recovery_root / "units").is_dir():
            return jsonify(error="Checkpoint indisponible."), 503
        recovery = AtomicRecoveryStore(recovery_root) if validated > 0 else None
        with sqlite3.connect(database_path) as connection:
            evaluations = {
                entry[0]: (entry[1], entry[2])
                for entry in connection.execute(
                    "SELECT unit,checkpoint_sha256,status FROM player_checkpoint_evaluations "
                    "WHERE run_id=?",
                    (run_id,),
                )
            }
            final_evaluation = connection.execute(
                "SELECT checkpoint_sha256 FROM player_final_evaluations WHERE run_id=?", (run_id,)
            ).fetchone()
        result = []
        all_units = request.args.get("all") == "1"
        units = (
            range(row[4] + 1, row[4] + validated + 1)
            if selected_unit is None
            else (selected_unit,)
            if row[4] < selected_unit <= row[4] + validated
            else ()
        )
        for unit in units:
            final = unit == row[4] + validated and (
                validated == row[1] or state["status"] in {"cancelled", "failed", "completed"}
            )
            if selected_unit is None and not (catalog or all_units or unit % 5 == 0 or final):
                continue
            if catalog:
                digest = checkpoint_catalog_digest(recovery_root / "units" / f"unit-{unit}", unit)
                if digest is not None:
                    result.append({"unit": unit, "sha256": digest})
                continue
            assert recovery is not None
            record = recovery._read_record(recovery_root / "units" / f"unit-{unit}")
            if (
                record is None
                or record.sequence != unit
                or record.state.get("run_id") != run_id
                or record.state.get("metadata")
                != player_metadata(
                    frozen_training_config,
                    seed=row[0],
                    player_config=player_config,
                    config_sha256=row[3],
                )
                or not training.checkpoint_runtime_matches(run_id, record.state)
                or not {"model.zip", "ppo_state.npz"}.issubset(record.files)
            ):
                return jsonify(error="Checkpoint invalide."), 503
            evaluation = evaluations.get(unit)
            if evaluation is None and final_evaluation is not None and unit == row[4] + row[1]:
                evaluation = (final_evaluation[0], "completed")
            if evaluation is not None and evaluation[0] != record.files["model.zip"]:
                return jsonify(error="Évaluation du checkpoint invalide."), 503
            evaluation_status = (
                "not_evaluated"
                if evaluation is None
                else {
                    "pending": "evaluation_pending",
                    "completed": "evaluated",
                    "failed": "evaluation_failed",
                }[evaluation[1]]
            )
            training_metrics = None
            raw_metrics = record.state.get("metrics")
            if raw_metrics is not None:
                try:
                    metrics = _metrics_from_mapping(raw_metrics)
                    if not all(math.isfinite(number) for number in metrics.diagnostics.values()):
                        raise ValueError("non-finite metrics")
                    training_metrics = _metrics_mapping(metrics)
                except (TypeError, ValueError):
                    return jsonify(error="Métriques du checkpoint invalides."), 503
            result.append(
                {
                    "unit": unit,
                    "sha256": record.files["model.zip"],
                    "evaluation_status": evaluation_status,
                    "training_metrics": training_metrics,
                    "opponent_diagnostics": record.state.get("opponent_diagnostics"),
                    "runtime_provenance_recorded": "runtime_provenance" in record.state,
                }
            )
        if row[4] == 0 and selected_unit is None and not catalog:
            try:
                starter_hash = hashlib.sha256(
                    (frozen_training_config.starter_directory / "weights.safetensors").read_bytes()
                ).hexdigest()
            except OSError:
                return jsonify(error="Checkpoint initial indisponible."), 503
            if starter_hash != frozen_training_config.starter_weights_sha256:
                return jsonify(error="Checkpoint initial invalide."), 503
            evaluation = evaluations.get(0)
            if evaluation is not None and evaluation[0] != starter_hash:
                return jsonify(error="Évaluation du checkpoint initial invalide."), 503
            status = (
                "not_evaluated"
                if evaluation is None
                else {
                    "pending": "evaluation_pending",
                    "completed": "evaluated",
                    "failed": "evaluation_failed",
                }[evaluation[1]]
            )
            result.append(
                {"unit": 0, "sha256": starter_hash, "kind": "starter", "evaluation_status": status}
            )
        return jsonify(result)

    @app.get("/api/agents/<agent_id>/checkpoints")
    def agent_checkpoints(agent_id: str):  # type: ignore[no-untyped-def]
        if training is None or scheduler is None:
            return jsonify(error="Checkpoints indisponibles."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM player_agents WHERE id=? AND owner=?", (agent_id, owner)
                ).fetchone()
                is None
            ):
                return jsonify(error="Agent introuvable."), 404
            rows = connection.execute(
                "SELECT run_id,budget_day,seed FROM player_training_requests "
                "WHERE agent_id=? AND owner=? AND settled_units>0 ORDER BY rowid DESC",
                (agent_id, owner),
            ).fetchall()
        groups = []
        for run_id, date, seed in rows:
            response = training_checkpoints(run_id, catalog=True)
            if hasattr(response, "get_json") and response.status_code == 200:
                checkpoints = response.get_json()
                if checkpoints:
                    groups.append(
                        dict(run_id=run_id, date=date, seed=seed, checkpoints=checkpoints)
                    )
        return jsonify(groups)

    @app.get("/api/training/<run_id>/checkpoint-evaluations")
    def checkpoint_evaluations(run_id: str):  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.checkpoint_evaluations import list_checkpoint_evaluations

        if training is None:
            return jsonify(error="Évaluations indisponibles."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM player_training_requests WHERE run_id=? AND owner=?", (run_id, owner)
            ).fetchone()
        if row is None:
            return jsonify(error="Entraînement introuvable."), 404
        return jsonify(list_checkpoint_evaluations(database_path, run_id=run_id))

    @app.get("/api/training/<run_id>/evaluation")
    def training_evaluation(run_id: str):  # type: ignore[no-untyped-def]
        if training is None:
            return jsonify(error="Évaluation indisponible."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT e.report_json FROM player_training_requests r "
                "LEFT JOIN player_final_evaluations e ON e.run_id=r.run_id "
                "WHERE r.run_id=? AND r.owner=?",
                (run_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Entraînement introuvable."), 404
        if row[0] is None:
            return jsonify(evaluation_status="not_evaluated"), 202
        return jsonify(json.loads(row[0]))

    @app.route(
        "/api/training/<run_id>/checkpoints/<int:unit>/publication-evaluation",
        methods=["GET", "POST"],
    )
    def publication_evaluation(run_id: str, unit: int):  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.publication import (
            PublicationConflict,
            publication_candidate,
            request_publication_evaluation,
        )
        from dinorl_engine.standalone.training_requests import RequestConflict

        if (
            training is None
            or scheduler is None
            or frozen_training_config is None
            or training_root is None
        ):
            return jsonify(error="Évaluation de publication indisponible."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            exists = connection.execute(
                "SELECT 1 FROM player_training_requests WHERE run_id=? AND owner=?",
                (run_id, owner),
            ).fetchone()
        if exists is None:
            return jsonify(error="Entraînement introuvable."), 404
        if request.method == "POST":
            try:
                runtime = training.runtime_provenance(run_id, verify_current=True)
                if runtime is None or runtime.get("lineage_verified") is not True:
                    return jsonify(
                        error="Provenance du checkpoint non vérifiée : publication impossible ; "
                        "les tests privés restent accessibles."
                    ), 409
                status = request_publication_evaluation(
                    requests=training,
                    scheduler=scheduler,
                    root=training_root,
                    config=frozen_training_config,
                    owner=owner,
                    run_id=run_id,
                    unit=unit,
                )
            except RequestConflict:
                return jsonify(
                    error="Provenance du checkpoint invalide ou différente du serveur ; "
                    "les tests privés restent accessibles."
                ), 409
            except (PublicationConflict, ValueError):
                return jsonify(
                    error="Vérifiez que le checkpoint est disponible et que ses deux diagnostics "
                    "consécutifs ont réussi."
                ), 409
            except OSError:
                return jsonify(error="Checkpoint temporairement indisponible."), 503
            return jsonify(status=status), 202 if status == "pending" else 200
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT status,attempts,report_json FROM player_publication_evaluations "
                "WHERE run_id=? AND unit=? AND owner=?",
                (run_id, unit, owner),
            ).fetchone()
            snapshot = connection.execute(
                "SELECT snapshot_id,status FROM player_snapshot_requests "
                "WHERE run_id=? AND unit=? AND owner=? "
                "ORDER BY (status='completed') DESC, rowid DESC LIMIT 1",
                (run_id, unit, owner),
            ).fetchone()
            other_pending = connection.execute(
                "SELECT 1 FROM player_publication_evaluations WHERE owner=? AND status='pending'",
                (owner,),
            ).fetchone()
        if row is not None:
            return jsonify(
                status=row[0],
                attempts=row[1],
                report=None if row[2] is None else json.loads(row[2]),
                can_request=False,
                snapshot=dict(id=snapshot[0], status=snapshot[1]) if snapshot is not None else None,
            )
        if other_pending is not None:
            return jsonify(
                status="not_evaluated",
                can_request=False,
                reason="Une autre évaluation de publication est déjà en cours pour ce compte.",
            )
        try:
            runtime = training.runtime_provenance(run_id, verify_current=True)
            if runtime is None or runtime.get("lineage_verified") is not True:
                raise RequestConflict("publication requires verified runtime")
        except RequestConflict:
            reason = "La provenance du checkpoint ne permet pas de demander sa publication."
        else:
            try:
                candidate = publication_candidate(
                    requests=training,
                    scheduler=scheduler,
                    root=training_root,
                    config=frozen_training_config,
                    owner=owner,
                    run_id=run_id,
                    unit=unit,
                )
            except (PublicationConflict, ValueError, OSError):
                reason = "Le checkpoint n’est pas encore disponible ou sa provenance a changé."
            else:
                if candidate["status"] == "candidate":
                    return jsonify(status="not_evaluated", can_request=True)
                reason = (
                    "Deux diagnostics consécutifs doivent être disponibles."
                    if candidate["status"] == "not_evaluated"
                    else "Les deux diagnostics consécutifs doivent réussir, dont le seuil de 90 % "
                    "contre random-legal-v1 et les critères contre les bots scriptés."
                )
        return jsonify(status="not_evaluated", can_request=False, reason=reason)

    @app.get("/api/snapshots")
    def player_snapshots():  # type: ignore[no-untyped-def]
        if training is None:
            return jsonify(error="Publications indisponibles."), 503
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            rows = connection.execute(
                "SELECT snapshot_id,run_id,unit,status,attempts,created_at "
                "FROM player_snapshot_requests WHERE owner=? ORDER BY rowid DESC",
                (owner,),
            ).fetchall()
        return jsonify(
            [
                {
                    "snapshot_id": snapshot_id,
                    "run_id": run_id,
                    "unit": unit,
                    "status": status,
                    "attempts": attempts,
                    "created_at": created_at,
                }
                for snapshot_id, run_id, unit, status, attempts, created_at in rows
            ]
        )

    @app.post("/api/agents")
    def create_agent():  # type: ignore[no-untyped-def]
        value = request.get_json(silent=True)
        if (
            not isinstance(value, dict)
            or set(value) != {"name"}
            or not isinstance(value["name"], str)
        ):
            return jsonify(error="Nom invalide."), 400
        name = value["name"].strip()
        if not 1 <= len(name) <= 60 or any(ord(char) < 32 for char in name):
            return jsonify(error="Nom invalide."), 400
        starter_path = (
            _STARTER_PATH
            if frozen_training_config is None
            else frozen_training_config.starter_directory / "weights.safetensors"
        )
        if (
            frozen_training_config is not None
            and frozen_training_config.starter_weights_sha256 != _STARTER_SHA256
        ):
            return jsonify(error="Configuration du starter invalide."), 503
        try:
            valid = hashlib.sha256(starter_path.read_bytes()).hexdigest() == _STARTER_SHA256
        except OSError:
            valid = False
        if not valid:
            return jsonify(error="Starter indisponible ou invalide."), 503
        agent_id = str(uuid.uuid4())
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            connection.execute(
                "INSERT INTO player_agents(id,owner,name,starter_sha256) VALUES (?,?,?,?)",
                (agent_id, owner, name, _STARTER_SHA256),
            )
        return jsonify(
            id=agent_id,
            name=name,
            architecture="mlp-compact-v2",
            starter="starter-zero-v1",
            starter_sha256=_STARTER_SHA256,
            training_units=0,
        ), 201

    @app.get("/api/agents")
    def agents():  # type: ignore[no-untyped-def]
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            rows = connection.execute(
                "SELECT id,name,starter_sha256,created_at FROM player_agents "
                "WHERE owner=? ORDER BY rowid DESC",
                (owner,),
            ).fetchall()
            published = {}
            publication_status = {}
            if pvp_enabled:
                for agent_id, unit, status in connection.execute(
                    "SELECT agent_id,unit,status FROM pvp_publications "
                    "WHERE owner=? ORDER BY rowid",
                    (owner,),
                ):
                    publication_status[agent_id] = status
                    if status == "published":
                        published[agent_id] = unit
            elif training is not None:
                for agent_id, unit in connection.execute(
                    "SELECT r.agent_id,s.unit FROM player_snapshot_requests s "
                    "JOIN player_training_requests r ON r.run_id=s.run_id AND r.owner=s.owner "
                    "WHERE s.owner=? AND s.status='completed' ORDER BY s.rowid",
                    (owner,),
                ):
                    published[agent_id] = unit
        return jsonify(
            [
                {
                    "id": row[0],
                    "published_unit": published.get(row[0]),
                    **(
                        {"publication_status": publication_status.get(row[0])}
                        if pvp_enabled
                        else {}
                    ),
                    "name": row[1],
                    "starter_sha256": row[2],
                    "created_at": row[3],
                    "architecture": "mlp-compact-v2",
                    "starter": "starter-zero-v1",
                }
                for row in rows
            ]
        )

    @app.post("/api/agents/<agent_id>/name")
    def rename_agent(agent_id: str):  # type: ignore[no-untyped-def]
        value = request.get_json(silent=True)
        if (
            not isinstance(value, dict)
            or set(value) != {"name"}
            or not isinstance(value["name"], str)
        ):
            return jsonify(error="Nom invalide."), 400
        name = value["name"].strip()
        if not 1 <= len(name) <= 60 or any(ord(char) < 32 for char in name):
            return jsonify(error="Nom invalide."), 400
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            updated = connection.execute(
                "UPDATE player_agents SET name=? WHERE id=? AND owner=?", (name, agent_id, owner)
            )
            if updated.rowcount != 1:
                return jsonify(error="Agent introuvable."), 404
        return jsonify(id=agent_id, name=name)

    @app.get("/api/agents/<agent_id>")
    def agent_detail(agent_id: str):  # type: ignore[no-untyped-def]
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT id,name,starter_sha256,created_at FROM player_agents "
                "WHERE id=? AND owner=?",
                (agent_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Agent introuvable."), 404
        return jsonify(
            id=row[0],
            name=row[1],
            starter_sha256=row[2],
            created_at=row[3],
            architecture="mlp-compact-v2",
            starter="starter-zero-v1",
        )

    @app.post("/api/private-matches")
    def submit_private_match():  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.private_matches import submit
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None or scheduler is None or training_root is None:
            return jsonify(error="Match privé indisponible."), 503
        value = request.get_json(silent=True)
        if not isinstance(value, dict) or set(value) != {
            "run_id",
            "unit",
            "sha256",
            "opponent",
            "seed",
        }:
            return jsonify(error="Paramètres invalides."), 400
        if not isinstance(value["run_id"], str) or type(value["unit"]) is not int:
            return jsonify(error="Paramètres invalides."), 400
        checkpoints = training_checkpoints(
            value["run_id"], selected_unit=value["unit"] if value["unit"] != 0 else None
        )
        if (
            not hasattr(checkpoints, "get_json")
            or checkpoints.status_code != 200
            or not any(
                item["unit"] == value["unit"] and item["sha256"] == value["sha256"]
                for item in checkpoints.get_json()
            )
        ):
            return jsonify(error="Checkpoint indisponible."), 409
        try:
            match_id = submit(
                training,
                owner=session["user"] if beta else "local",
                key=request.headers.get("Idempotency-Key", ""),
                **value,
            )
        except ValueError:
            return jsonify(error="Paramètres invalides."), 400
        except RequestConflict:
            return jsonify(error="Quota atteint ou demande impossible."), 409
        with sqlite3.connect(database_path) as connection:
            state = connection.execute("SELECT status FROM jobs WHERE id=?", (match_id,)).fetchone()
        return jsonify(id=match_id, status=state[0]), 202

    @app.get("/api/private-matches/<match_id>")
    def private_match_status(match_id: str):  # type: ignore[no-untyped-def]
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            row = connection.execute(
                "SELECT j.status FROM private_matches p JOIN jobs j ON j.id=p.id "
                "WHERE p.id=? AND p.owner=?",
                (match_id, owner),
            ).fetchone()
        if row is None:
            return jsonify(error="Combat introuvable."), 404
        return jsonify(id=match_id, status=row[0])

    @app.post("/api/published-private-matches")
    def submit_published_private_match():  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.private_matches import submit_published
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None or scheduler is None or training_root is None:
            return jsonify(error="Match privé indisponible."), 503
        value = request.get_json(silent=True)
        if not isinstance(value, dict) or set(value) != {"snapshot_id", "opponent", "seed"}:
            return jsonify(error="Paramètres invalides."), 400
        try:
            match_id = submit_published(
                training,
                owner=session["user"] if beta else "local",
                key=request.headers.get("Idempotency-Key", ""),
                **value,
            )
        except (TypeError, ValueError):
            return jsonify(error="Paramètres invalides."), 400
        except RequestConflict:
            return jsonify(error="Snapshot ou quota indisponible."), 409
        with sqlite3.connect(database_path) as connection:
            state = connection.execute("SELECT status FROM jobs WHERE id=?", (match_id,)).fetchone()
        return jsonify(id=match_id, status=state[0]), 202

    @app.get("/api/private-matches")
    def private_match_list():  # type: ignore[no-untyped-def]
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            agent_column, agent_join = "NULL", ""
            if training is not None:
                agent_column = "a.name"
                agent_join = (
                    "LEFT JOIN player_training_requests r ON r.run_id=p.run_id AND r.owner=p.owner "
                    "LEFT JOIN player_agents a ON a.id=r.agent_id AND a.owner=p.owner "
                )
            rows = connection.execute(
                f"SELECT p.id,j.status,p.run_id,p.unit,p.opponent,p.snapshot_id,{agent_column} "
                "FROM private_matches p "
                f"JOIN jobs j ON j.id=p.id {agent_join}"
                "WHERE p.owner=? ORDER BY p.rowid DESC LIMIT 100",
                (owner,),
            ).fetchall()
        return jsonify(
            [
                dict(
                    id=r[0],
                    status=r[1],
                    run_id=r[2],
                    unit=r[3],
                    opponent=r[4],
                    snapshot_id=r[5],
                    agent_name=r[6],
                )
                for r in rows
            ]
        )

    @app.post("/api/official-confrontations")
    def submit_confrontation():  # type: ignore[no-untyped-def]
        from dinorl_engine.standalone.official_matches import submit_official_match
        from dinorl_engine.standalone.training_requests import RequestConflict

        if training is None or scheduler is None or training_root is None:
            return jsonify(error="Confrontation indisponible."), 503
        value = request.get_json(silent=True)
        if not isinstance(value, dict) or set(value) != {"snapshot_id", "opponent", "seed"}:
            return jsonify(error="Paramètres invalides."), 400
        try:
            match_id = submit_official_match(
                training,
                owner=session["user"] if beta else "local",
                key=request.headers.get("Idempotency-Key", ""),
                **value,
            )
        except (TypeError, ValueError):
            return jsonify(error="Paramètres invalides."), 400
        except RequestConflict:
            return jsonify(error="Snapshot ou quota indisponible."), 409
        with sqlite3.connect(database_path) as connection:
            status = connection.execute(
                "SELECT status FROM jobs WHERE id=?", (match_id,)
            ).fetchone()
        return jsonify(id=match_id, status=status[0]), 202

    @app.get("/api/official-confrontations")
    def confrontation_list():  # type: ignore[no-untyped-def]
        owner = session["user"] if beta else "local"
        with sqlite3.connect(database_path) as connection:
            rows = connection.execute(
                "SELECT c.id,c.snapshot_id,c.opponent,c.seed,j.status,c.result_json "
                "FROM official_confrontations c JOIN jobs j ON j.id=c.id "
                "WHERE c.owner=? ORDER BY c.rowid DESC LIMIT 100",
                (owner,),
            ).fetchall()
            output = []
            for match_id, snapshot_id, opponent, seed, status, result in rows:
                rounds = [
                    row[0]
                    for row in connection.execute(
                        "SELECT match_id FROM official_rounds "
                        "WHERE confrontation_id=? ORDER BY round_index",
                        (match_id,),
                    )
                ]
                output.append(
                    {
                        "id": match_id,
                        "snapshot_id": snapshot_id,
                        "opponent": opponent,
                        "seed": seed,
                        "status": status,
                        "rounds": rounds,
                        **({} if result is None else json.loads(result)),
                    }
                )
        return jsonify(output)

    @app.post("/api/matches")
    def match():  # type: ignore[no-untyped-def]
        value = request.get_json(silent=True)
        if (
            not isinstance(value, dict)
            or set(value) not in ({"a", "b"}, {"a", "b", "seed"})
            or not isinstance(value["a"], str)
            or not isinstance(value["b"], str)
            or ("seed" in value and type(value["seed"]) is not int)
            or ("seed" in value and not 0 <= value["seed"] < 2**63)
        ):
            return jsonify(error="Choix des bots ou seed invalide."), 400
        first = training_reference(current_reference_id(value["a"]))
        second = training_reference(current_reference_id(value["b"]))
        if first is None or second is None:
            return jsonify(error="Choix des bots ou seed invalide."), 400
        match_id = str(uuid.uuid4())
        try:
            jobs.reserve(session["user"] if beta else "local", match_id)
        except JobConflict:
            return jsonify(error="Quota atteint ou combat déjà en cours."), 429
        try:
            from random import Random

            seed = value["seed"] if "seed" in value else secrets.randbelow(2**31)
            initiative = Random(seed).choice(tuple(Actor))
            outcome = run_controller_match(
                map_id=MAP_ID,
                seed=seed,
                first_actor=initiative,
                controller_a=first.controller(initiative),
                controller_b=second.controller(initiative),
                controller_a_descriptor=ReplayControllerDescriptor("sequence", first.id),
                controller_b_descriptor=ReplayControllerDescriptor("sequence", second.id),
                include_replay=True,
            )
        except Exception:
            jobs.fail(match_id)
            app.logger.exception("Match simulation failed")
            return jsonify(error="La simulation a échoué."), 500
        replay_json = json.dumps(
            outcome.replay, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        replay_bytes = replay_json.encode("utf-8")
        with sqlite3.connect(database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            day = datetime.now(UTC).astimezone(jobs.timezone).date().isoformat()
            updated = connection.execute(
                "UPDATE jobs SET status='completed', completed_day=? "
                "WHERE id=? AND status='pending'",
                (day, match_id),
            )
            if updated.rowcount != 1:
                raise JobConflict("job is not pending")
            connection.execute(
                "INSERT INTO matches (id, result, replay, replay_sha256, replay_size) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    match_id,
                    json.dumps(outcome.summary()),
                    replay_json,
                    hashlib.sha256(replay_bytes).hexdigest(),
                    len(replay_bytes),
                ),
            )
        return jsonify(
            id=match_id,
            result=outcome.summary(),
            replay=outcome.replay,
            participants={"A": {"name": first.name}, "B": {"name": second.name}},
        )

    @app.get("/api/matches")
    def history():  # type: ignore[no-untyped-def]
        fields = (
            "m.id, m.created_at, m.result, "
            "CASE WHEN json_valid(m.replay) THEN json_extract(m.replay, '$.controllers') END"
        )
        with sqlite3.connect(database_path) as connection:
            if beta:
                rows = connection.execute(
                    f"SELECT {fields} FROM matches m "
                    "WHERE EXISTS (SELECT 1 FROM jobs j WHERE j.id=m.id AND j.owner=?) "
                    "OR EXISTS (SELECT 1 FROM official_rounds r "
                    "JOIN jobs j ON j.id=r.confrontation_id "
                    "WHERE r.match_id=m.id AND j.owner=? AND j.status='completed') "
                    "ORDER BY m.rowid DESC LIMIT 100",
                    (session["user"], session["user"]),
                ).fetchall()
            else:
                exclusions = [
                    f"id NOT IN (SELECT match_id FROM {table})"
                    for table in ("pvp_rounds", "arena_rounds")
                    if connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
                    ).fetchone()
                ]
                exclusion = "WHERE " + " AND ".join(exclusions) if exclusions else ""
                rows = connection.execute(
                    f"SELECT {fields} FROM matches m {exclusion} ORDER BY m.rowid DESC LIMIT 100"
                ).fetchall()
            history = []
            for match_id, created, raw_result, controllers in rows:
                result = json.loads(raw_result)
                item = {"id": match_id, "created_at": created, "result": result}
                if "bot_id" not in result:
                    item["participants"] = replay_participants(
                        connection, match_id, {"controllers": json.loads(controllers or "null")}
                    )
                history.append(item)
            if pvp_enabled:
                history.extend(
                    dict(duel, kind="pvp")
                    for duel in pvp_matches.history(connection, session["user"], public=False)
                )
                history.extend(
                    dict(duel, kind="arena")
                    for duel in arena.history(connection, session["user"], public=False)
                )
                history.sort(key=lambda item: str(item["created_at"]), reverse=True)
                history = history[:100]
        return jsonify(history)

    @app.get("/api/matches/<match_id>")
    def get_match(match_id: str):  # type: ignore[no-untyped-def]
        with sqlite3.connect(database_path) as connection:
            if not beta and any(
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
                ).fetchone()
                and connection.execute(
                    f"SELECT 1 FROM {table} WHERE match_id=?", (match_id,)
                ).fetchone()
                for table in ("pvp_rounds", "arena_rounds")
            ):
                return jsonify(error="Combat introuvable."), 404
            pvp_participants = (
                pvp_matches.get_round_participants(connection, match_id)
                or arena.round_participants(connection, match_id)
                if pvp_enabled
                else None
            )
            if (
                beta
                and pvp_participants is None
                and connection.execute(
                    "SELECT 1 FROM jobs WHERE id=? AND owner=? AND status='completed' "
                    "UNION ALL SELECT 1 FROM official_rounds r "
                    "JOIN jobs j ON j.id=r.confrontation_id "
                    "WHERE r.match_id=? AND j.owner=? AND j.status='completed'",
                    (match_id, session["user"], match_id, session["user"]),
                ).fetchone()
                is None
            ):
                return jsonify(error="Combat introuvable."), 404
            row = connection.execute(
                "SELECT result, replay, replay_sha256, replay_size, replay_purged_at "
                "FROM matches WHERE id = ?",
                (match_id,),
            ).fetchone()
            if row is None:
                return jsonify(error="Combat introuvable."), 404
            replay = json.loads(row[1]) if row[1] is not None else None
            participants = pvp_participants or replay_participants(connection, match_id, replay)
            result = json.loads(row[0])
            if "bot_id" in result:
                participants = {
                    "A": {
                        "name": result["bot_name"],
                        "version_id": result["version_id"],
                        "bot_id": result["bot_id"],
                    },
                    "B": {"name": result["opponent"]},
                }
                if result.get("opponent_version_id"):
                    participants["B"] = {
                        "name": result["opponent_name"],
                        "version_id": result["opponent_version_id"],
                        "bot_id": result["opponent"],
                    }
        return jsonify(
            id=match_id,
            result=result,
            replay=replay,
            participants=participants,
            replay_sha256=row[2],
            replay_size=row[3],
            replay_purged_at=row[4],
        )

    return app
