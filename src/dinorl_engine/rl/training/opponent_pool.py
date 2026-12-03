"""Versioned, immutable opponent definitions resolved at training submission."""

from dataclasses import dataclass
from random import Random

from dinorl_engine.controllers.protocol import Controller, is_opaque_controller_id
from dinorl_engine.controllers.scripted import SCRIPTED_CONTROLLER_IDS, create_scripted_controller
from dinorl_engine.core.constants import Actor
from dinorl_engine.rl.rewards.decision import DECISION_LANGUAGE, DecisionProgram, compile_decision
from dinorl_engine.rl.rewards.decision_controller import DecisionController


@dataclass(frozen=True, slots=True)
class FrozenOpponent:
    id: str
    name: str | None = None
    version_id: str | None = None
    source: str | None = None
    program: DecisionProgram | None = None

    @classmethod
    def from_mapping(cls, data: object) -> "FrozenOpponent":
        if not isinstance(data, dict) or not is_opaque_controller_id(data.get("id")):
            raise ValueError("Identifiant de bot invalide.")
        if data["id"] in SCRIPTED_CONTROLLER_IDS and set(data) == {"id"}:
            return cls(data["id"])
        if (
            set(data) != {"id", "name", "version_id", "source", "sha256", "language"}
            or not data["id"].startswith("bot-")
            or not is_opaque_controller_id(data["version_id"])
            or data["language"] != DECISION_LANGUAGE
            or not isinstance(data["source"], str)
            or not isinstance(data["name"], str)
        ):
            raise ValueError("Version de bot invalide.")
        program = compile_decision(data["source"])
        if program.sha256 != data["sha256"]:
            raise ValueError("Empreinte de bot invalide.")
        return cls(data["id"], data["name"], data["version_id"], data["source"], program)

    def to_mapping(self) -> dict[str, object]:
        if self.program is None:
            return {"id": self.id}
        return {
            "id": self.id,
            "name": self.name,
            "version_id": self.version_id,
            "source": self.source,
            "sha256": self.program.sha256,
            "language": DECISION_LANGUAGE,
        }

    def controller(self, first_actor: Actor, state: object = None) -> Controller:
        if self.program is None and state is None:
            return create_scripted_controller(self.id)
        if self.program is not None and self.version_id is not None:
            if state is None:
                return DecisionController(self.program, self.version_id, first_actor)
            if (
                isinstance(state, dict)
                and set(state) == {"fallbacks"}
                and type(state["fallbacks"]) is int
                and state["fallbacks"] >= 0
            ):
                return DecisionController(
                    self.program, self.version_id, first_actor, fallbacks=state["fallbacks"]
                )
        raise ValueError("État du bot invalide.")


@dataclass(frozen=True, slots=True)
class FrozenOpponentPool:
    id: str
    name: str
    members: tuple[FrozenOpponent, ...]

    @classmethod
    def from_mapping(cls, data: object) -> "FrozenOpponentPool":
        if (
            not isinstance(data, dict)
            or set(data) != {"format", "id", "name", "members"}
            or data["format"] != "training-opponent-pool-v1"
            or not is_opaque_controller_id(data["id"])
            or not isinstance(data["name"], str)
            or not isinstance(data["members"], list)
            or not data["members"]
        ):
            raise ValueError("Pool figé invalide.")
        members = tuple(FrozenOpponent.from_mapping(member) for member in data["members"])
        if len({member.id for member in members}) != len(members):
            raise ValueError("Le pool contient des bots en double.")
        return cls(data["id"], data["name"], members)

    def to_mapping(self) -> dict[str, object]:
        return {
            "format": "training-opponent-pool-v1",
            "id": self.id,
            "name": self.name,
            "members": [member.to_mapping() for member in self.members],
        }

    @property
    def identity(self) -> tuple[tuple[str, str | None, str | None], ...]:
        return tuple(
            (member.id, member.version_id, member.program.sha256 if member.program else None)
            for member in self.members
        )

    def select(
        self, *, selection_seed: int, learner_actor: Actor, first_actor: Actor
    ) -> tuple[str, Controller]:
        member = Random(selection_seed).choice(self.members)
        return member.id, member.controller(first_actor)

    def restore(
        self,
        *,
        opponent_id: str,
        selection_seed: int,
        learner_actor: Actor,
        first_actor: Actor,
        controller_state: object,
    ) -> Controller:
        member = Random(selection_seed).choice(self.members)
        if member.id != opponent_id or (member.program is not None and controller_state is None):
            raise ValueError("Le bot de la partie ne correspond pas au pool figé.")
        return member.controller(first_actor, controller_state)


OFFICIAL_BOTS = SCRIPTED_CONTROLLER_IDS
OFFICIAL_IDENTITY = tuple((identifier, None, None) for identifier in OFFICIAL_BOTS)
