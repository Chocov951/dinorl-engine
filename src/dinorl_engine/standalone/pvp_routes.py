"""Authenticated beta publication and PvP routes."""

import sqlite3

from flask import Blueprint, Response, jsonify, request, session

from dinorl_engine.standalone import arena, pvp_matches
from dinorl_engine.standalone.pvp_publications import Publications
from dinorl_engine.standalone.training_requests import RequestConflict


def routes(publications: Publications, *, match_limit: int) -> Blueprint:
    router = Blueprint("pvp", __name__)

    @router.get("/api/pvp/players")
    def players() -> Response:
        owner = session["user"]
        with sqlite3.connect(publications.path) as db:
            versions: dict[str, list[dict[str, object]]] = {
                name: []
                for (name,) in db.execute(
                    "SELECT username FROM accounts WHERE active=1 ORDER BY username"
                )
            }
            for row in pvp_matches.publication_rows(db):
                versions[row["owner"]].append(pvp_matches.label(row))
        return jsonify(
            own=versions.pop(owner, []),
            players=[dict(username=name, publications=items) for name, items in versions.items()],
        )

    @router.get("/api/agents/<agent_id>/publications")
    def options(agent_id: str) -> Response | tuple[Response, int]:
        owner = session["user"]
        try:
            checkpoints, default = publications.catalog(owner, agent_id)
        except LookupError as error:
            return jsonify(error=str(error)), 404
        with sqlite3.connect(publications.path) as db:
            db.row_factory = sqlite3.Row
            versions = db.execute(
                "SELECT id,run_id,unit,status FROM pvp_publications "
                "WHERE owner=? AND agent_id=? ORDER BY rowid DESC",
                (owner, agent_id),
            ).fetchall()
        return jsonify(
            checkpoints=checkpoints, default=default, versions=[dict(row) for row in versions]
        )

    @router.post("/api/agents/<agent_id>/publications")
    def publish(agent_id: str) -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if (
            not isinstance(data, dict)
            or set(data) != {"run_id", "unit", "sha256"}
            or not isinstance(data["run_id"], str)
            or type(data["unit"]) is not int
            or not isinstance(data["sha256"], str)
        ):
            return jsonify(error="Checkpoint invalide."), 400
        try:
            identity = publications.submit(
                session["user"], agent_id, data["run_id"], data["unit"], data["sha256"]
            )
        except LookupError as error:
            return jsonify(error=str(error)), 404
        except RequestConflict as error:
            return jsonify(error=str(error)), 409
        with sqlite3.connect(publications.path) as db:
            status = db.execute(
                "SELECT status FROM pvp_publications WHERE id=?", (identity,)
            ).fetchone()[0]
        return jsonify(id=identity, status=status), 200 if status == "published" else 202

    @router.get("/api/pvp/confrontations")
    def confrontations() -> Response:
        with sqlite3.connect(publications.path) as db:
            public = pvp_matches.history(db, session["user"], public=True)
            pending = [
                duel
                for duel in pvp_matches.history(db, session["user"], public=False)
                if duel["status"] != "completed"
            ]
        return jsonify(completed=public, active=pending)

    @router.post("/api/pvp/confrontations")
    def challenge() -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if (
            not isinstance(data, dict)
            or set(data) != {"a", "b"}
            or not all(isinstance(data[key], str) for key in ("a", "b"))
        ):
            return jsonify(error="Publications invalides."), 400
        try:
            identity = pvp_matches.submit(
                publications,
                session["user"],
                data["a"],
                data["b"],
                request.headers.get("Idempotency-Key", ""),
                match_limit,
            )
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except RequestConflict as error:
            return jsonify(error=str(error)), 409
        return jsonify(id=identity), 202

    @router.get("/api/arena")
    def arena_state() -> Response:
        return jsonify(arena.state(publications, session["user"]))

    @router.post("/api/arena/claim")
    def claim_arena() -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if (
            not isinstance(data, dict)
            or set(data) != {"publication"}
            or not isinstance(data["publication"], str)
        ):
            return jsonify(error="Publication invalide."), 400
        try:
            reign = arena.claim(publications, session["user"], data["publication"])
        except RequestConflict as error:
            return jsonify(error=str(error)), 409
        return jsonify(reign=reign), 201

    @router.post("/api/arena/challenges")
    def challenge_arena() -> tuple[Response, int]:
        data = request.get_json(silent=True)
        if (
            not isinstance(data, dict)
            or set(data) != {"publication", "reign"}
            or not isinstance(data["publication"], str)
            or type(data["reign"]) is not int
        ):
            return jsonify(error="Défi invalide."), 400
        try:
            identity = arena.submit(
                publications,
                session["user"],
                data["publication"],
                data["reign"],
                request.headers.get("Idempotency-Key", ""),
                match_limit,
            )
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except RequestConflict as error:
            return jsonify(error=str(error)), 409
        return jsonify(id=identity), 202

    return router
