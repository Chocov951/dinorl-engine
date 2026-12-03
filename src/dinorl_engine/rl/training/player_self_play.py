"""Play against frozen versions of the learner while preserving open episodes."""

import re
from collections.abc import Callable

from sb3_contrib import MaskablePPO

from dinorl_engine.core.constants import Actor
from dinorl_engine.rl.evaluation.policy import MaskablePolicyController


class PlayerSelfPlayPool:
    def __init__(
        self, *, base: int, current: int, load_policy: Callable[[int], MaskablePPO]
    ) -> None:
        self.base = base
        self.current = current
        self.load_policy = load_policy
        self._policies: dict[int, MaskablePPO] = {}

    def _controller(
        self, unit: int, selection_seed: int, learner_actor: Actor, first_actor: Actor
    ) -> MaskablePolicyController:
        if unit not in self._policies:
            self._policies[unit] = self.load_policy(unit)
        return MaskablePolicyController(
            self._policies[unit],
            learner_actor=Actor.B if learner_actor is Actor.A else Actor.A,
            first_actor=first_actor,
            deterministic=False,
            stochastic_seed=selection_seed,
        )

    def select(
        self, *, selection_seed: int, learner_actor: Actor, first_actor: Actor
    ) -> tuple[str, MaskablePolicyController]:
        return f"self-play-unit-{self.current}", self._controller(
            self.current, selection_seed, learner_actor, first_actor
        )

    def restore(
        self,
        *,
        opponent_id: str,
        selection_seed: int,
        learner_actor: Actor,
        first_actor: Actor,
        controller_state: object,
    ) -> MaskablePolicyController:
        match = re.fullmatch(r"self-play-unit-(0|[1-9][0-9]*)", opponent_id)
        if match is None or not self.base <= (unit := int(match[1])) <= self.current:
            raise ValueError("Snapshot de self-play invalide.")
        controller = self._controller(unit, selection_seed, learner_actor, first_actor)
        controller.restore_recovery_state(controller_state)
        return controller
