"""Private training bots, immutable versions and editable pools."""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from dinorl_engine.rl.rewards.decision import DECISION_LANGUAGE, compile_decision
from dinorl_engine.rl.training.opponent_pool import (
    FrozenOpponent,
    FrozenOpponentPool,
)

_REFERENCE_ALIASES = {
    "aggressive-v1": "bot-reference-agressif",
    "opportunist-v1": "bot-reference-bouffeur",
    "prudent-v1": "bot-reference-prudent",
}


def current_reference_id(bot_id: str) -> str:
    return _REFERENCE_ALIASES.get(bot_id, bot_id)


def current_pool_members(members: list[str]) -> list[str]:
    return list(dict.fromkeys(current_reference_id(member) for member in members))


@lru_cache(maxsize=1)
def training_reference_pool() -> FrozenOpponentPool:
    """Load and verify the versioned reference opponents bundled with the web game."""
    manifest = Path(__file__).with_name("training_reference_pool.json")
    return FrozenOpponentPool.from_mapping(json.loads(manifest.read_text(encoding="utf-8")))


def training_reference(bot_id: str) -> FrozenOpponent | None:
    return next((bot for bot in training_reference_pool().members if bot.id == bot_id), None)


def current_training_pool(pool: FrozenOpponentPool | None) -> FrozenOpponentPool:
    if pool is None:
        return training_reference_pool()
    members: dict[str, FrozenOpponent] = {}
    for member in pool.members:
        alias = current_reference_id(member.id)
        current = (training_reference(alias) or member) if alias != member.id else member
        members.setdefault(current.id, current)
    return FrozenOpponentPool(pool.id, pool.name, tuple(members.values()))


class TrainingBotRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS training_bots (id TEXT PRIMARY KEY, "
                "owner TEXT NOT NULL, "
                "name TEXT NOT NULL, active_version TEXT NOT NULL, "
                "archived INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS training_bot_versions (id TEXT PRIMARY KEY, "
                "bot_id TEXT NOT NULL, "
                " source TEXT NOT NULL, sha256 TEXT NOT NULL, language TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS training_bot_pools (id TEXT PRIMARY KEY, "
                "owner TEXT NOT NULL, "
                " name TEXT NOT NULL, members TEXT NOT NULL, archived INTEGER NOT NULL DEFAULT 0)"
            )

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    @staticmethod
    def _name(name: object) -> str:
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise ValueError("Nom invalide.")
        return name.strip()

    @staticmethod
    def _new_version(db: sqlite3.Connection, bot_id: str, source: object) -> str:
        if not isinstance(source, str):
            raise ValueError("Programme manquant.")
        program = compile_decision(source)
        version = f"botv-{uuid.uuid4().hex}"
        db.execute(
            "INSERT INTO training_bot_versions VALUES (?,?,?,?,?)",
            (version, bot_id, source, program.sha256, DECISION_LANGUAGE),
        )
        return version

    def create_bot(self, owner: str, name: object, source: object) -> str:
        bot_id = f"bot-{uuid.uuid4().hex}"
        with self.transaction() as db:
            version = self._new_version(db, bot_id, source)
            db.execute(
                "INSERT INTO training_bots (id,owner,name,active_version) VALUES (?,?,?,?)",
                (bot_id, owner, self._name(name), version),
            )
        return bot_id

    @staticmethod
    def _bot(db: sqlite3.Connection | sqlite3.Cursor, owner: str, bot_id: str) -> sqlite3.Row:
        bot = db.execute(
            "SELECT id,name,active_version FROM training_bots "
            "WHERE owner=? AND id=? AND archived=0",
            (owner, bot_id),
        ).fetchone()
        if not isinstance(bot, sqlite3.Row):
            raise ValueError("Bot indisponible.")
        return bot

    def edit_bot(self, owner: str, bot_id: str, source: object) -> str:
        with self.transaction() as db:
            self._bot(db, owner, bot_id)
            version = self._new_version(db, bot_id, source)
            db.execute("UPDATE training_bots SET active_version=? WHERE id=?", (version, bot_id))
        return version

    def version(self, owner: str, bot_id: str, version_id: str) -> dict[str, str]:
        with self.transaction(write=False) as db:
            row = db.execute(
                "SELECT b.name,v.id AS version_id,v.source,v.sha256,v.language "
                "FROM training_bot_versions v JOIN training_bots b ON b.id=v.bot_id "
                "WHERE b.owner=? AND b.id=? AND v.id=?",
                (owner, bot_id, version_id),
            ).fetchone()
        if row is None:
            raise ValueError("Version indisponible.")
        return dict(row)

    def active_programs(self, owner: str, *bot_ids: str) -> dict[str, dict[str, str]]:
        """Resolve the current versions and names in a single read snapshot."""
        programs: dict[str, dict[str, str]] = {}
        with self.transaction(write=False) as db:
            for bot_id in bot_ids:
                row = db.execute(
                    "SELECT b.name,v.id AS version_id,v.source,v.sha256,v.language "
                    "FROM training_bots b JOIN training_bot_versions v "
                    "ON v.id=b.active_version AND v.bot_id=b.id "
                    "WHERE b.owner=? AND b.id=? AND b.archived=0",
                    (owner, bot_id),
                ).fetchone()
                if row is None:
                    raise ValueError("Bot indisponible.")
                programs[bot_id] = dict(row)
        return programs

    def archive_bot(self, owner: str, bot_id: str) -> None:
        with self.transaction() as db:
            self._bot(db, owner, bot_id)
            for row in db.execute(
                "SELECT members FROM training_bot_pools WHERE owner=? AND archived=0", (owner,)
            ):
                if bot_id in json.loads(row["members"]):
                    raise ValueError("Retirez ce bot de ses pools actifs avant de l’archiver.")
            db.execute("UPDATE training_bots SET archived=1 WHERE id=?", (bot_id,))

    @staticmethod
    def _members(db: sqlite3.Connection, owner: str, members: object) -> str:
        if (
            not isinstance(members, list)
            or not members
            or any(not isinstance(member, str) for member in members)
            or len(set(members)) != len(members)
        ):
            raise ValueError("Choisissez un ou plusieurs bots distincts.")
        members = current_pool_members(members)
        for bot_id in members:
            if training_reference(bot_id) is None:
                TrainingBotRegistry._bot(db, owner, bot_id)
        return json.dumps(members)

    def create_pool(self, owner: str, name: object, members: object) -> str:
        pool_id = f"pool-{uuid.uuid4().hex}"
        with self.transaction() as db:
            db.execute(
                "INSERT INTO training_bot_pools (id,owner,name,members) VALUES (?,?,?,?)",
                (pool_id, owner, self._name(name), self._members(db, owner, members)),
            )
        return pool_id

    def edit_pool(self, owner: str, pool_id: str, members: object) -> None:
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE training_bot_pools SET members=? WHERE owner=? AND id=? AND archived=0",
                (self._members(db, owner, members), owner, pool_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Pool indisponible.")

    def rename(self, owner: str, kind: str, item_id: str, name: object) -> None:
        table = {"bot": "training_bots", "pool": "training_bot_pools"}[kind]
        with self.transaction() as db:
            cursor = db.execute(
                f"UPDATE {table} SET name=? WHERE owner=? AND id=? AND archived=0",
                (self._name(name), owner, item_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Élément indisponible.")

    def archive_pool(self, owner: str, pool_id: str) -> None:
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE training_bot_pools SET archived=1 WHERE owner=? AND id=? AND archived=0",
                (owner, pool_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Pool indisponible.")

    def list_all(self, owner: str) -> dict[str, list[dict[str, object]]]:
        with self.transaction(write=False) as db:
            bots = [
                dict(row)
                for row in db.execute(
                    "SELECT b.id,b.name,v.id AS version_id,v.source,v.sha256,v.language "
                    "FROM training_bots b JOIN training_bot_versions v ON v.id=b.active_version "
                    "WHERE b.owner=? AND b.archived=0 ORDER BY b.name,b.id",
                    (owner,),
                )
            ]
            pools = [
                {**dict(row), "members": current_pool_members(json.loads(row["members"]))}
                for row in db.execute(
                    "SELECT id,name,members FROM training_bot_pools "
                    "WHERE owner=? AND archived=0 ORDER BY name,id",
                    (owner,),
                )
            ]
        return {"bots": bots, "pools": pools}

    def freeze(self, owner: str, pool_id: str) -> dict[str, object]:
        with self.transaction(write=False) as db:
            return self.freeze_in(db, owner, pool_id)

    @staticmethod
    def freeze_in(db: sqlite3.Connection, owner: str, pool_id: str) -> dict[str, object]:
        cursor = db.cursor()
        cursor.row_factory = sqlite3.Row
        pool = cursor.execute(
            "SELECT name,members FROM training_bot_pools WHERE owner=? AND id=? AND archived=0",
            (owner, pool_id),
        ).fetchone()
        if pool is None:
            raise ValueError("Pool indisponible.")
        members = []
        for bot_id in current_pool_members(json.loads(pool["members"])):
            reference = training_reference(bot_id)
            if reference is not None:
                members.append(reference.to_mapping())
                continue
            bot = TrainingBotRegistry._bot(cursor, owner, bot_id)
            version = cursor.execute(
                "SELECT id AS version_id,source,sha256,language FROM training_bot_versions "
                "WHERE id=? AND bot_id=?",
                (bot["active_version"], bot_id),
            ).fetchone()
            if version is None:
                raise ValueError("Version indisponible.")
            members.append({"id": bot_id, "name": bot["name"], **dict(version)})
        return {
            "format": "training-opponent-pool-v1",
            "id": pool_id,
            "name": pool["name"],
            "members": members,
        }
