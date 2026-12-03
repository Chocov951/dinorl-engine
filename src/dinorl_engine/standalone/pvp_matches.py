"""Durable two-leg player confrontations and their public summaries."""

import hashlib
import json
import logging
import secrets
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from dinorl_engine.core.constants import MAP_ID, Actor
from dinorl_engine.match.replay import ReplayControllerDescriptor, canonical_replay_json
from dinorl_engine.match.runner import run_controller_match
from dinorl_engine.standalone.pvp_publications import (
    Publications,
    contract_digest,
    load_weights,
    weights_path,
)
from dinorl_engine.standalone.training_requests import RequestConflict

LOGGER = logging.getLogger(__name__)


def initialize(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS pvp_confrontations (
                id TEXT PRIMARY KEY, challenger TEXT NOT NULL, opponent TEXT NOT NULL,
                request_key TEXT NOT NULL, seed INTEGER NOT NULL,
                side_a_json TEXT NOT NULL, side_b_json TEXT NOT NULL,
                score_a REAL, completed_at TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                UNIQUE(challenger, request_key)
            );
            CREATE TABLE IF NOT EXISTS pvp_rounds (
                confrontation_id TEXT NOT NULL, leg INTEGER NOT NULL, match_id TEXT NOT NULL UNIQUE,
                PRIMARY KEY(confrontation_id,leg)
            );
        """)


def publication_rows(
    db: sqlite3.Connection, ids: tuple[str, str] | None = None
) -> list[sqlite3.Row]:
    db.row_factory = sqlite3.Row
    requested = "AND p.id IN (?,?) " if ids else ""
    return db.execute(
        "SELECT p.*, a.name FROM pvp_publications p "
        "JOIN player_agents a ON a.id=p.agent_id AND a.owner=p.owner "
        "JOIN accounts u ON u.username=p.owner AND u.active=1 "
        f"WHERE p.status='published' {requested}ORDER BY p.created_at DESC,p.rowid DESC",
        ids or (),
    ).fetchall()


def label(row: sqlite3.Row) -> dict[str, object]:
    return dict(id=row["id"], player=row["owner"], name=row["name"], unit=row["unit"])


def submit(
    publications: Publications, owner: str, a: str, b: str, key: str, daily_limit: int
) -> str:
    if not 0 < len(key) <= 128:
        raise ValueError("Clé de demande invalide.")
    day = datetime.now(UTC).astimezone(publications.requests.timezone).date().isoformat()
    with sqlite3.connect(publications.path) as db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT id,side_a_json,side_b_json FROM pvp_confrontations "
            "WHERE challenger=? AND request_key=?",
            (owner, key),
        ).fetchone()
        if previous is not None:
            if (json.loads(previous[1])["id"], json.loads(previous[2])["id"]) != (a, b):
                raise RequestConflict("Cette clé a déjà servi pour un autre défi.")
            return str(previous[0])
        selected = {row["id"]: row for row in publication_rows(db, (a, b))}
        first, second = selected.get(a), selected.get(b)
        if first is None or second is None or first["owner"] != owner or second["owner"] == owner:
            raise RequestConflict("Sélectionne ta publication et celle d’un autre joueur.")
        if (
            db.execute(
                "SELECT count(*) FROM jobs WHERE owner=? "
                "AND status='completed' AND completed_day=?",
                (owner, day),
            ).fetchone()[0]
            >= daily_limit
        ):
            raise RequestConflict("Quota de matchs atteint pour aujourd’hui.")
        identity = str(uuid.uuid4())
        try:
            db.execute(
                "INSERT INTO jobs(id,owner,status) VALUES (?,?,'pending')", (identity, owner)
            )
        except sqlite3.IntegrityError as error:
            raise RequestConflict("Un match est déjà en attente.") from error
        db.execute(
            "INSERT INTO pvp_confrontations "
            "(id,challenger,opponent,request_key,seed,side_a_json,side_b_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                identity,
                owner,
                second["owner"],
                key,
                secrets.randbelow(2**31),
                json.dumps(dict(first)),
                json.dumps(dict(second)),
            ),
        )
    return identity


def public_side(raw: str) -> dict[str, object]:
    row = json.loads(raw)
    return dict(name=row["name"], player=row["owner"], unit=row["unit"], version_id=row["id"])


def get_round_participants(db: sqlite3.Connection, match_id: str) -> dict[str, object] | None:
    row = db.execute(
        "SELECT c.side_a_json,c.side_b_json FROM pvp_rounds r "
        "JOIN pvp_confrontations c ON c.id=r.confrontation_id "
        "JOIN jobs j ON j.id=c.id AND j.status='completed' WHERE r.match_id=?",
        (match_id,),
    ).fetchone()
    return {"A": public_side(row[0]), "B": public_side(row[1])} if row else None


def history(db: sqlite3.Connection, owner: str, *, public: bool) -> list[dict[str, object]]:
    condition = "j.status='completed'" if public else "(c.challenger=? OR c.opponent=?)"
    parameters = () if public else (owner, owner)
    rows = db.execute(
        "SELECT c.id,c.side_a_json,c.side_b_json,c.score_a,c.seed,"
        "j.status,COALESCE(c.completed_at,j.created_at) "
        "FROM pvp_confrontations c JOIN jobs j ON j.id=c.id "
        f"WHERE {condition} ORDER BY {'c.completed_at' if public else 'j.created_at'} DESC,"
        "c.rowid DESC LIMIT 100",
        parameters,
    ).fetchall()
    return [
        dict(
            id=identity,
            participants={"A": public_side(a), "B": public_side(b)},
            seed=seed,
            status=status,
            created_at=created,
            score_a=score,
            score_b=None if score is None else 2 - score,
            rounds=[
                dict(id=match_id, leg=leg, available=bool(available))
                for leg, match_id, available in db.execute(
                    "SELECT r.leg,r.match_id,m.replay IS NOT NULL FROM pvp_rounds r "
                    "JOIN matches m ON m.id=r.match_id WHERE r.confrontation_id=? ORDER BY r.leg",
                    (identity,),
                )
            ],
        )
        for identity, a, b, score, seed, status, created in rows
    ]


def play_pair(
    root: Path,
    a: dict[str, str],
    b: dict[str, str],
    seed: int,
    progress: Callable[[int, int], None] | None = None,
) -> list[tuple[dict[str, object], bytes]]:
    from dinorl_engine.rl.evaluation.policy import MaskablePolicyController

    rounds = []
    contract = contract_digest()
    with ExitStack() as stack:
        loaded = []
        for participant in (a, b):
            if participant["contract_sha256"] != contract:
                raise ValueError("PvP publication no longer matches the inference contract")
            identity, digest = participant["id"], participant["weights_sha256"]
            path = publication_weights_path(
                root, identity, legacy=bool(participant["legacy_evaluation_sha256"])
            )
            environment, policy = load_weights(path, digest, seed)
            stack.callback(environment.close)
            loaded.append(policy)
        for index, first in enumerate((Actor.A, Actor.B), start=1):
            controllers = []
            for actor, participant, model in zip((Actor.A, Actor.B), (a, b), loaded, strict=True):
                material = f"pvp-v1:{seed}:{participant['id']}:{actor.name}".encode()
                stream = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") >> 1
                controllers.append(
                    MaskablePolicyController(
                        model,
                        learner_actor=actor,
                        first_actor=first,
                        deterministic=False,
                        stochastic_seed=stream,
                    )
                )
            outcome = run_controller_match(
                map_id=MAP_ID,
                seed=seed,
                first_actor=first,
                include_replay=True,
                controller_a=controllers[0],
                controller_b=controllers[1],
                controller_a_descriptor=ReplayControllerDescriptor("sequence", a["id"]),
                controller_b_descriptor=ReplayControllerDescriptor("sequence", b["id"]),
            )
            if outcome.replay is None:
                raise RuntimeError("PvP round did not produce a replay")
            rounds.append(
                (
                    dict(outcome.summary(), first_actor=first.name),
                    canonical_replay_json(outcome.replay),
                )
            )
            if progress is not None:
                progress(index, 2)
    return rounds


def process(
    publications: Publications, progress: Callable[[int, int], None] | None = None
) -> str | None:
    with sqlite3.connect(publications.path) as db:
        row = db.execute(
            "SELECT c.id,c.side_a_json,c.side_b_json,c.seed,c.attempts "
            "FROM pvp_confrontations c JOIN jobs j ON j.id=c.id "
            "WHERE j.status='pending' ORDER BY j.rowid LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    identity, a, b, seed, attempts = row
    try:
        rounds = play_pair(publications.root, json.loads(a), json.loads(b), seed, progress)
        if len(rounds) != 2 or [result.get("first_actor") for result, _ in rounds] != ["A", "B"]:
            raise ValueError("Invalid pair")
        score = score_for_a(rounds)
        day = datetime.now(UTC).astimezone(publications.requests.timezone).date().isoformat()
        with sqlite3.connect(publications.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute(
                    "UPDATE jobs SET status='completed',completed_day=? "
                    "WHERE id=? AND status='pending'",
                    (day, identity),
                ).rowcount
                != 1
            ):
                raise RequestConflict("Confrontation indisponible.")
            for index, (result, replay) in enumerate(rounds, start=1):
                match_id = store_round(db, result, replay)
                db.execute("INSERT INTO pvp_rounds VALUES (?,?,?)", (identity, index, match_id))
            db.execute(
                "UPDATE pvp_confrontations SET score_a=?,completed_at=CURRENT_TIMESTAMP WHERE id=?",
                (score, identity),
            )
    except Exception as error:
        LOGGER.warning("PvP confrontation %s failed (%s)", identity, type(error).__name__)
        with sqlite3.connect(publications.path) as db:
            db.execute("UPDATE pvp_confrontations SET attempts=attempts+1 WHERE id=?", (identity,))
            if not isinstance(error, OSError) or attempts >= 2:
                db.execute(
                    "UPDATE jobs SET status='failed' WHERE id=? AND status='pending'", (identity,)
                )
    return str(identity)


def score_for_a(rounds: list[tuple[dict[str, object], bytes]]) -> float:
    score = 0.0
    for result, _ in rounds:
        winner = result["winner"]
        if winner == "A":
            score += 1.0
        elif winner in ("draw", None):
            score += 0.5
        elif winner != "B":
            raise ValueError("Invalid match winner")
    return score


def store_round(db: sqlite3.Connection, result: dict[str, object], replay: bytes) -> str:
    match_id = str(uuid.uuid4())
    db.execute(
        "INSERT INTO matches(id,result,replay,replay_sha256,replay_size) VALUES (?,?,?,?,?)",
        (
            match_id,
            json.dumps(result),
            replay.decode(),
            hashlib.sha256(replay).hexdigest(),
            len(replay),
        ),
    )
    return match_id


def publication_weights_path(root: Path, identity: str, *, legacy: bool) -> Path:
    path = weights_path(root, identity)
    if legacy:
        return root / "snapshots" / path.stem / "weights.safetensors"
    return path
