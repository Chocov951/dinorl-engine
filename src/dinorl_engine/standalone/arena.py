"""Reigns and durable six-leg arena challenges for the standalone beta."""

import hashlib
import json
import logging
import secrets
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from dinorl_engine.standalone import pvp_matches
from dinorl_engine.standalone.pvp_publications import Publications, contract_digest
from dinorl_engine.standalone.training_requests import RequestConflict

LOGGER = logging.getLogger(__name__)


def initialize(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS arena_reigns (
                id INTEGER PRIMARY KEY, owner TEXT NOT NULL, publication_json TEXT NOT NULL,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, ended_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS arena_one_master
            ON arena_reigns ((1)) WHERE ended_at IS NULL;
            CREATE TABLE IF NOT EXISTS arena_challenges (
                id TEXT PRIMARY KEY, reign_id INTEGER NOT NULL, challenger TEXT NOT NULL,
                defender TEXT NOT NULL, request_key TEXT NOT NULL, seeds_json TEXT NOT NULL,
                side_a_json TEXT NOT NULL, side_b_json TEXT NOT NULL, score_a REAL,
                completed_at TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                UNIQUE(challenger, request_key)
            );
            CREATE INDEX IF NOT EXISTS arena_challenges_reign ON arena_challenges(reign_id);
            CREATE TABLE IF NOT EXISTS arena_rounds (
                challenge_id TEXT NOT NULL, leg INTEGER NOT NULL, match_id TEXT NOT NULL UNIQUE,
                PRIMARY KEY(challenge_id,leg)
            );
        """)


def _active_reign(db: sqlite3.Connection) -> tuple[int, str, str, str] | None:
    row = db.execute(
        "SELECT r.id,r.owner,r.publication_json,r.started_at FROM arena_reigns r "
        "JOIN accounts a ON a.username=r.owner AND a.active=1 WHERE r.ended_at IS NULL"
    ).fetchone()
    return (row[0], row[1], row[2], row[3]) if row else None


def _expire_inactive(db: sqlite3.Connection) -> None:
    db.execute(
        "UPDATE arena_reigns SET ended_at=CURRENT_TIMESTAMP WHERE ended_at IS NULL "
        "AND owner NOT IN (SELECT username FROM accounts WHERE active=1)"
    )
    db.execute(
        "UPDATE jobs SET status='failed' WHERE status='pending' AND id IN ("
        "SELECT c.id FROM arena_challenges c JOIN arena_reigns r ON r.id=c.reign_id "
        "JOIN accounts a ON a.username=c.challenger "
        "WHERE r.ended_at IS NOT NULL OR a.active<>1)"
    )


def _publication(db: sqlite3.Connection, root: Path, owner: str, identity: str) -> str:
    rows = pvp_matches.publication_rows(db, (identity, identity))
    if not rows or rows[0]["owner"] != owner or rows[0]["contract_sha256"] != contract_digest():
        raise RequestConflict("Choisis une de tes publications compatibles.")
    try:
        path = pvp_matches.publication_weights_path(
            root, identity, legacy=bool(rows[0]["legacy_evaluation_sha256"])
        )
        valid = hashlib.sha256(path.read_bytes()).hexdigest() == rows[0]["weights_sha256"]
    except (OSError, ValueError):
        valid = False
    if not valid:
        raise RequestConflict("La publication sélectionnée est indisponible.")
    return json.dumps(dict(rows[0]))


def _start_reign(db: sqlite3.Connection, owner: str, publication: str) -> int:
    reign = db.execute(
        "INSERT INTO arena_reigns(owner,publication_json) VALUES (?,?)", (owner, publication)
    ).lastrowid
    assert reign is not None
    return reign


def claim(publications: Publications, owner: str, identity: str) -> int:
    with sqlite3.connect(publications.path) as db:
        db.execute("BEGIN IMMEDIATE")
        _expire_inactive(db)
        if _active_reign(db):
            raise RequestConflict("Le titre est déjà occupé. Actualise l’arène.")
        return _start_reign(db, owner, _publication(db, publications.root, owner, identity))


def submit(
    publications: Publications, owner: str, identity: str, reign: int, key: str, limit: int
) -> str:
    if not 0 < len(key) <= 128:
        raise ValueError("Clé de demande invalide.")
    day = datetime.now(UTC).astimezone(publications.requests.timezone).date().isoformat()
    with sqlite3.connect(publications.path) as db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT id,reign_id,side_a_json FROM arena_challenges "
            "WHERE challenger=? AND request_key=?",
            (owner, key),
        ).fetchone()
        if previous:
            if (previous[1], json.loads(previous[2])["id"]) != (reign, identity):
                raise RequestConflict("Cette clé a déjà servi pour un autre défi.")
            return str(previous[0])
        _expire_inactive(db)
        active = _active_reign(db)
        if active is None or active[0] != reign:
            raise RequestConflict("Le titre a changé. Actualise l’arène.")
        _, defender, frozen_defender, _ = active
        if defender == owner:
            raise RequestConflict("Tu détiens déjà le titre.")
        if db.execute(
            "SELECT 1 FROM arena_challenges c JOIN jobs j ON j.id=c.id AND j.status='pending'"
        ).fetchone():
            raise RequestConflict("Un défi d’arène est déjà en cours.")
        challenger = _publication(db, publications.root, owner, identity)
        if (
            db.execute(
                "SELECT count(*) FROM jobs WHERE owner=? "
                "AND status='completed' AND completed_day=?",
                (owner, day),
            ).fetchone()[0]
            >= limit
        ):
            raise RequestConflict("Quota de matchs atteint pour aujourd’hui.")
        challenge = str(uuid.uuid4())
        try:
            db.execute(
                "INSERT INTO jobs(id,owner,status) VALUES (?,?,'pending')", (challenge, owner)
            )
        except sqlite3.IntegrityError as error:
            raise RequestConflict("Un match est déjà en attente.") from error
        seeds = secrets.SystemRandom().sample(range(2**31), 3)
        db.execute(
            "INSERT INTO arena_challenges "
            "(id,reign_id,challenger,defender,request_key,seeds_json,side_a_json,side_b_json) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                challenge,
                reign,
                owner,
                defender,
                key,
                json.dumps(seeds),
                challenger,
                frozen_defender,
            ),
        )
    return challenge


def master(db: sqlite3.Connection) -> dict[str, object] | None:
    active = _active_reign(db)
    if active is None:
        return None
    reign, _, raw, started = active
    defenses, wins, draws = db.execute(
        """SELECT count(*), count(CASE WHEN score_a<3 THEN 1 END),
        count(CASE WHEN score_a=3 THEN 1 END)
        FROM arena_challenges WHERE reign_id=? AND completed_at IS NOT NULL""",
        (reign,),
    ).fetchone()
    started_at = datetime.fromisoformat(started).replace(tzinfo=UTC)
    return dict(
        id=reign,
        participant=pvp_matches.public_side(raw),
        started_at=started_at.isoformat(),
        defenses=defenses,
        wins=wins,
        draws=draws,
    )


def state(publications: Publications, owner: str) -> dict[str, object]:
    with sqlite3.connect(publications.path) as db:
        db.execute("BEGIN")
        current = master(db)
        pending = (
            current is not None
            and db.execute(
                "SELECT 1 FROM arena_challenges c JOIN jobs j ON j.id=c.id AND j.status='pending' "
                "JOIN accounts a ON a.username=c.challenger AND a.active=1 WHERE c.reign_id=?",
                (current["id"],),
            ).fetchone()
            is not None
        )
        own = [
            pvp_matches.label(row)
            for row in pvp_matches.publication_rows(db)
            if row["owner"] == owner
        ]
        completed = history(db, owner, public=True)
        recent = history(db, owner, public=False)
    return dict(
        master=current,
        busy=pending,
        own=own,
        completed=completed,
        active=[duel for duel in recent if duel["status"] != "completed"],
    )


def history(db: sqlite3.Connection, owner: str, *, public: bool) -> list[dict[str, object]]:
    condition = "j.status='completed'" if public else "(c.challenger=? OR c.defender=?)"
    rows = db.execute(
        "SELECT c.id,c.side_a_json,c.side_b_json,c.score_a,c.seeds_json,j.status,"
        "COALESCE(c.completed_at,j.created_at) AS date FROM arena_challenges c "
        f"JOIN jobs j ON j.id=c.id WHERE {condition} ORDER BY date DESC,c.rowid DESC LIMIT 100",
        () if public else (owner, owner),
    ).fetchall()
    results = []
    for identity, a, b, score, raw_seeds, status, date in rows:
        seeds = json.loads(raw_seeds)
        results.append(
            dict(
                id=identity,
                participants={"A": pvp_matches.public_side(a), "B": pvp_matches.public_side(b)},
                score_a=score,
                score_b=None if score is None else 6 - score,
                transferred=None if score is None else score > 3,
                status=status,
                created_at=date,
                rounds=[
                    dict(
                        id=match_id,
                        leg=1 + (leg - 1) % 2,
                        seed=seeds[(leg - 1) // 2],
                        available=bool(available),
                    )
                    for leg, match_id, available in db.execute(
                        "SELECT r.leg,r.match_id,m.replay IS NOT NULL FROM arena_rounds r "
                        "JOIN matches m ON m.id=r.match_id WHERE r.challenge_id=? ORDER BY r.leg",
                        (identity,),
                    )
                ],
            )
        )
    return results


def round_participants(db: sqlite3.Connection, match_id: str) -> dict[str, object] | None:
    row = db.execute(
        "SELECT c.side_a_json,c.side_b_json FROM arena_rounds r "
        "JOIN arena_challenges c ON c.id=r.challenge_id "
        "JOIN jobs j ON j.id=c.id AND j.status='completed' WHERE r.match_id=?",
        (match_id,),
    ).fetchone()
    return (
        {"A": pvp_matches.public_side(row[0]), "B": pvp_matches.public_side(row[1])}
        if row
        else None
    )


def process(
    publications: Publications, progress: Callable[[int, int], None] | None = None
) -> str | None:
    with sqlite3.connect(publications.path) as db:
        db.execute("BEGIN IMMEDIATE")
        _expire_inactive(db)
        row = db.execute(
            "SELECT c.id,c.reign_id,c.challenger,c.seeds_json,"
            "c.side_a_json,c.side_b_json,c.attempts "
            "FROM arena_challenges c JOIN jobs j ON j.id=c.id "
            "WHERE j.status='pending' ORDER BY c.rowid LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    identity, reign, challenger, raw_seeds, a, b, attempts = row
    try:
        seeds = json.loads(raw_seeds)
        if (
            not isinstance(seeds, list)
            or len(seeds) != 3
            or any(type(seed) is not int or not 0 <= seed < 2**31 for seed in seeds)
            or len(set(seeds)) != 3
        ):
            raise ValueError("Invalid arena seeds")
        rounds = []
        side_a, side_b = json.loads(a), json.loads(b)
        for seed in seeds:
            pair = pvp_matches.play_pair(publications.root, side_a, side_b, seed)
            if [result.get("first_actor") for result, _ in pair] != ["A", "B"]:
                raise ValueError("Invalid arena pair")
            for result, replay in pair:
                rounds.append((result, replay))
                if progress:
                    progress(len(rounds), 6)
        score = pvp_matches.score_for_a(rounds)
        day = datetime.now(UTC).astimezone(publications.requests.timezone).date().isoformat()
        with sqlite3.connect(publications.path) as db:
            db.execute("BEGIN IMMEDIATE")
            _expire_inactive(db)
            active = _active_reign(db)
            if (
                active is None
                or active[0] != reign
                or db.execute(
                    "UPDATE jobs SET status='completed',completed_day=? "
                    "WHERE id=? AND status='pending'",
                    (day, identity),
                ).rowcount
                != 1
            ):
                return str(identity)
            for leg, (result, replay) in enumerate(rounds, start=1):
                match_id = pvp_matches.store_round(db, result, replay)
                db.execute("INSERT INTO arena_rounds VALUES (?,?,?)", (identity, leg, match_id))
            db.execute(
                "UPDATE arena_challenges SET score_a=?,completed_at=CURRENT_TIMESTAMP WHERE id=?",
                (score, identity),
            )
            if score > 3:
                db.execute(
                    "UPDATE arena_reigns SET ended_at=CURRENT_TIMESTAMP WHERE id=?", (reign,)
                )
                _start_reign(db, challenger, a)
    except Exception as error:
        LOGGER.warning("Arena challenge %s failed (%s)", identity, type(error).__name__)
        with sqlite3.connect(publications.path) as db:
            db.execute("UPDATE arena_challenges SET attempts=attempts+1 WHERE id=?", (identity,))
            if not isinstance(error, (OSError, sqlite3.OperationalError)) or attempts >= 2:
                db.execute(
                    "UPDATE jobs SET status='failed' WHERE id=? AND status='pending'", (identity,)
                )
    return str(identity)
