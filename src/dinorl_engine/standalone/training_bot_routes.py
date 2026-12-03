"""Authenticated endpoints for training bot and pool management."""

import hashlib
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from random import Random
from secrets import randbelow

from flask import Blueprint, Response, current_app, jsonify, request, session

from dinorl_engine.core.constants import MAP_ID, Actor
from dinorl_engine.match.replay import ReplayControllerDescriptor
from dinorl_engine.match.runner import run_controller_match
from dinorl_engine.rl.rewards.decision import compile_decision
from dinorl_engine.rl.rewards.decision_controller import DecisionBotError, DecisionController
from dinorl_engine.rl.rewards.dsl import RewardParseError, RewardTypeError
from dinorl_engine.rl.rewards.runtime import RewardRuntimeError
from dinorl_engine.rl.training.opponent_pool import OFFICIAL_BOTS, FrozenOpponent
from dinorl_engine.standalone.jobs import JobConflict, JobStore
from dinorl_engine.standalone.training_bots import (
    TrainingBotRegistry,
    training_reference,
    training_reference_pool,
)


def training_bot_routes(registry: TrainingBotRegistry, jobs: JobStore, *, beta: bool) -> Blueprint:
    routes = Blueprint("training_bots", __name__)

    def owner() -> str:
        return str(session["user"]) if beta else "local"

    def payload(fields: set[str]) -> dict[str, object]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError("Paramètres invalides.")
        return data

    @routes.errorhandler(RewardParseError)
    @routes.errorhandler(RewardTypeError)
    def invalid_source(error: RewardParseError | RewardTypeError) -> tuple[Response, int]:
        return jsonify(error=str(error), line=error.span.line, column=error.span.column), 400

    @routes.errorhandler(ValueError)
    def invalid_request(error: ValueError) -> tuple[Response, int]:
        return jsonify(error=str(error)), 400

    @routes.get("/api/training-bots")
    def list_bots() -> Response:
        reference_pool = training_reference_pool()
        references = [
            {"id": bot.id, "name": bot.name, "version_id": bot.version_id}
            for bot in reference_pool.members
        ]
        return jsonify(
            **registry.list_all(owner()),
            official=OFFICIAL_BOTS,
            references=references,
            reference_pool_id=reference_pool.id,
        )

    @routes.post("/api/training-bots/validate")
    def validate_source() -> Response:
        source = payload({"source"})["source"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Le programme ne peut pas être vide.")
        return jsonify(warnings=list(compile_decision(source).warnings))

    @routes.get("/api/training-bot-trials")
    def list_trials() -> Response:
        with sqlite3.connect(registry.path) as connection:
            rows = connection.execute(
                "SELECT m.id,m.result FROM matches m JOIN jobs j ON m.id=j.id "
                "WHERE j.owner=? AND j.status='completed' "
                "AND json_extract(m.result,'$.bot_id') IS NOT NULL "
                "ORDER BY m.rowid DESC LIMIT 50",
                (owner(),),
            ).fetchall()
        return jsonify([{"id": match_id, **json.loads(result)} for match_id, result in rows])

    @routes.post("/api/training-bots")
    def create_bot() -> tuple[Response, int]:
        data = payload({"name", "source"})
        return jsonify(id=registry.create_bot(owner(), data["name"], data["source"])), 201

    @routes.post("/api/training-pools")
    def create_pool() -> tuple[Response, int]:
        data = payload({"name", "members"})
        return jsonify(id=registry.create_pool(owner(), data["name"], data["members"])), 201

    @routes.get("/api/training-bots/<bot_id>/versions/<version_id>")
    def version(bot_id: str, version_id: str) -> Response:
        reference = training_reference(bot_id)
        if reference is not None and reference.version_id == version_id:
            return jsonify(reference.to_mapping())
        return jsonify(registry.version(owner(), bot_id, version_id))

    @routes.post("/api/training-bots/<bot_id>/edit")
    def edit_bot(bot_id: str) -> Response:
        return jsonify(version_id=registry.edit_bot(owner(), bot_id, payload({"source"})["source"]))

    @routes.post("/api/training-pools/<pool_id>/edit")
    def edit_pool(pool_id: str) -> Response:
        registry.edit_pool(owner(), pool_id, payload({"members"})["members"])
        return jsonify(id=pool_id)

    @routes.post("/api/training-bots/<item_id>/rename", defaults={"kind": "bot"})
    @routes.post("/api/training-pools/<item_id>/rename", defaults={"kind": "pool"})
    def rename(item_id: str, kind: str) -> Response:
        registry.rename(owner(), kind, item_id, payload({"name"})["name"])
        return jsonify(id=item_id)

    @routes.post("/api/training-bots/<bot_id>/archive")
    def archive_bot(bot_id: str) -> Response:
        registry.archive_bot(owner(), bot_id)
        return jsonify(id=bot_id)

    @routes.post("/api/training-pools/<pool_id>/archive")
    def archive_pool(pool_id: str) -> Response:
        registry.archive_pool(owner(), pool_id)
        return jsonify(id=pool_id)

    @routes.post("/api/training-bots/<bot_id>/trial")
    def trial(bot_id: str) -> tuple[Response, int]:
        data = payload({"seed", "opponent"})
        seed, opponent = data["seed"], data["opponent"]
        if type(seed) is not int or not 0 <= seed < 2**32 or not isinstance(opponent, str):
            raise ValueError("Adversaire ou graine invalide.")
        return play_trial(bot_id, opponent, seed)

    @routes.post("/api/training-bot-trials")
    def trial_from_history() -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) not in ({"a", "b"}, {"a", "b", "seed"}):
            raise ValueError("Paramètres invalides.")
        first, second = data["a"], data["b"]
        seed = data["seed"] if "seed" in data else randbelow(2**32)
        if (
            not isinstance(first, str)
            or not isinstance(second, str)
            or type(seed) is not int
            or not 0 <= seed < 2**32
        ):
            raise ValueError("Adversaire ou graine invalide.")
        return play_trial(first, second, seed)

    def play_trial(bot_id: str, opponent: str, seed: int) -> tuple[Response, int]:
        account = owner()
        official = opponent in OFFICIAL_BOTS
        first_reference = training_reference(bot_id)
        reference = training_reference(opponent)
        bot_ids = []
        if first_reference is None:
            bot_ids.append(bot_id)
        if reference is None and not official and opponent not in bot_ids:
            bot_ids.append(opponent)
        programs = registry.active_programs(account, *bot_ids)
        member = first_reference or FrozenOpponent.from_mapping({"id": bot_id, **programs[bot_id]})
        if reference is not None:
            rival = reference
        elif official:
            rival = FrozenOpponent(opponent)
        else:
            rival = FrozenOpponent.from_mapping({"id": opponent, **programs[opponent]})
        version_id = member.version_id
        if version_id is None:
            raise ValueError("Version de bot invalide.")
        first_actor = Random(seed).choice(tuple(Actor))
        controller = member.controller(first_actor)
        opponent_controller = rival.controller(first_actor)
        if not isinstance(controller, DecisionController):
            raise ValueError("Version de bot invalide.")
        opponent_descriptor = (
            ReplayControllerDescriptor("scripted", opponent)
            if rival.version_id is None
            else ReplayControllerDescriptor("sequence", rival.version_id)
        )
        match_id = str(uuid.uuid4())
        try:
            jobs.reserve(account, match_id)
        except JobConflict:
            return jsonify(error="Quota atteint ou combat déjà en cours."), 429
        try:
            outcome = run_controller_match(
                map_id=MAP_ID,
                seed=seed,
                controller_a=controller,
                controller_b=opponent_controller,
                controller_a_descriptor=ReplayControllerDescriptor("sequence", version_id),
                controller_b_descriptor=opponent_descriptor,
                include_replay=True,
            )
            result: dict[str, object] = {
                **outcome.summary(),
                "bot_id": bot_id,
                "version_id": version_id,
                "bot_name": member.name,
                "opponent": opponent,
                "fallbacks": controller.fallbacks,
            }
            if isinstance(opponent_controller, DecisionController):
                result.update(
                    opponent_name=rival.name,
                    opponent_version_id=rival.version_id,
                    opponent_fallbacks=opponent_controller.fallbacks,
                )
            replay = json.dumps(
                outcome.replay, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            content = replay.encode()
            with sqlite3.connect(registry.path) as connection:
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
                    "INSERT INTO matches (id,result,replay,replay_sha256,replay_size) "
                    "VALUES (?,?,?,?,?)",
                    (
                        match_id,
                        json.dumps(result),
                        replay,
                        hashlib.sha256(content).hexdigest(),
                        len(content),
                    ),
                )
        except RewardRuntimeError as error:
            jobs.fail(match_id)
            failed_version = (
                error.failure_code.split(":")[1] if isinstance(error, DecisionBotError) else None
            )
            return jsonify(error=str(error), version_id=failed_version), 422
        except Exception:
            jobs.fail(match_id)
            current_app.logger.exception("Programmed bot trial failed")
            return jsonify(error="Le match d’essai a échoué."), 500
        return jsonify(id=match_id, **result), 201

    return routes
