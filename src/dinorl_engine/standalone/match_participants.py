"""Display identities separate from the recorded replay contract."""

import sqlite3
from typing import TypedDict

from dinorl_engine.standalone.training_bots import training_reference


class Participant(TypedDict, total=False):
    name: str
    player: str
    unit: int
    version_id: str
    bot_id: str


def replay_participants(
    connection: sqlite3.Connection, match_id: str, replay: object
) -> dict[str, Participant]:
    participants: dict[str, Participant] = {}
    controllers = replay.get("controllers") if isinstance(replay, dict) else None
    if isinstance(controllers, dict):
        for side in ("A", "B"):
            controller = controllers.get(side)
            if isinstance(controller, dict) and isinstance(controller.get("id"), str):
                reference = training_reference(controller["id"])
                participants[side] = {
                    "name": (reference.name or reference.id) if reference else controller["id"]
                }

    if (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='player_training_requests' AND type='table'"
        ).fetchone()
        is None
    ):
        return participants

    row = connection.execute(
        """
        WITH binding AS (
            SELECT run_id, owner, unit, opponent FROM private_matches WHERE id=?
            UNION ALL
            SELECT s.run_id, c.owner, s.unit, c.opponent
            FROM official_rounds o
            JOIN official_confrontations c ON o.confrontation_id=c.id
            LEFT JOIN player_snapshot_requests s ON s.snapshot_id=c.snapshot_id AND s.owner=c.owner
            WHERE o.match_id=?
        )
        SELECT b.owner, b.unit, b.opponent, a.name
        FROM binding b
        LEFT JOIN player_training_requests r ON r.run_id=b.run_id AND r.owner=b.owner
        LEFT JOIN player_agents a ON a.id=r.agent_id AND a.owner=b.owner
        """,
        (match_id, match_id),
    ).fetchone()
    if row is not None:
        owner, unit, opponent, agent_name = row
        # Both private and official player matches assign the learner to A.
        player: Participant = {"name": agent_name or "Agent", "player": owner}
        if unit is not None:
            player["unit"] = unit
        participants["A"] = player
        reference = training_reference(opponent)
        participants["B"] = {"name": (reference.name or reference.id) if reference else opponent}
    return participants
