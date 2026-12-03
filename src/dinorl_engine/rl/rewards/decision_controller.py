"""Engine adapter for a frozen action-selection program."""

from dinorl_engine.core.actions import Action
from dinorl_engine.core.constants import MAP_ID, Actor
from dinorl_engine.core.maps import load_map
from dinorl_engine.core.state import PublicSnapshot
from dinorl_engine.rl.rewards.decision import DecisionProgram
from dinorl_engine.rl.rewards.runtime import RewardRuntimeError
from dinorl_engine.rl.rewards.transition import _view

_ARENA = load_map(MAP_ID)
_TILES = {
    f"{row},{column}": _ARENA.tile_at((row, column)).name
    for row in range(_ARENA.rows)
    for column in range(_ARENA.columns)
}
_MAP = {
    "rows": _ARENA.rows,
    "columns": _ARENA.columns,
    "walls": tuple(sorted(_ARENA.walls)),
    "mud": tuple(sorted(_ARENA.mud)),
}


class DecisionBotError(RewardRuntimeError):
    def __init__(self, version_id: str, cause: str) -> None:
        self.failure_code = f"DECISION_RUNTIME_BOT:{version_id}:{cause}"
        super().__init__("DECISION_RUNTIME_BOT", f"{version_id}: {cause}")


class DecisionController:
    def __init__(
        self,
        program: DecisionProgram,
        version_id: str,
        first_actor: Actor,
        *,
        fallbacks: int = 0,
    ) -> None:
        self.program = program
        self.version_id = version_id
        self.first_actor = first_actor
        self.fallbacks = fallbacks

    def choose_action(self, state: PublicSnapshot, legal_actions: tuple[bool, ...]) -> Action:
        actor = Actor[str(state["active_actor"])]
        view = _view(state, actor, self.first_actor, include_pm=True)
        view.update(
            tiles=_TILES,
            map=_MAP,
            legal_actions={action.name: legal_actions[int(action)] for action in Action},
        )
        try:
            action = self.program.choose(view)
        except RewardRuntimeError as error:
            raise DecisionBotError(self.version_id, error.code) from error
        if legal_actions[int(action)]:
            return action
        if legal_actions[int(Action.END_TURN)]:
            self.fallbacks += 1
            return Action.END_TURN
        raise DecisionBotError(self.version_id, f"DECISION_ILLEGAL_ACTION_{action.name}")

    def export_recovery_state(self) -> dict[str, int]:
        return {"fallbacks": self.fallbacks}
