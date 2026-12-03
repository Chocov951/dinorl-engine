import pytest

from dinorl_engine.core.actions import Action
from dinorl_engine.core.constants import LEGACY_RULES_VERSION, MAP_ID, RULES_VERSION, Actor
from dinorl_engine.core.engine import DinoRLEnv
from dinorl_engine.rl.rewards.decision import compile_decision
from dinorl_engine.rl.rewards.decision_controller import DecisionController
from dinorl_engine.rl.rewards.runtime import RewardRuntimeError, compile_reward
from dinorl_engine.rl.rewards.transition import public_reward_transition


@pytest.mark.parametrize(
    ("rules_version", "legal_at_one", "cost"),
    [(LEGACY_RULES_VERSION, False, 2), (RULES_VERSION, True, 1)],
)
def test_dsl_keeps_its_contract_and_observes_feed_rules(
    rules_version: str, legal_at_one: bool, cost: int
) -> None:
    env = DinoRLEnv(MAP_ID, seed=8, rules_version=rules_version)
    env.reset(first_actor=Actor.A)
    actor = env.state.raptor(Actor.A)
    actor.position = (4, 4)
    actor.endurance = 1
    controller = DecisionController(
        compile_decision(
            "fn choose(s: Decision) -> ActionKind { "
            "if is_legal(s, FEED) { return FEED; } return END_TURN; }"
        ),
        "version-1",
        Actor.A,
    )
    expected_action = Action.FEED if legal_at_one else Action.END_TURN
    assert controller.choose_action(env.snapshot_public(), env.legal_actions()) is expected_action

    actor.endurance = cost
    before = env.snapshot_public()
    mask = env.legal_actions()
    transition = env.step(Action.FEED)
    public = public_reward_transition(
        before=before,
        after=env.snapshot_public(),
        transition=transition,
        learner_actor=Actor.A,
        first_actor=Actor.A,
        result=None,
        legal_actions=mask,
    )
    program = compile_reward(
        "fn reward(t: Transition) -> Number { return t.action.endurance_cost; }"
    )
    assert program.evaluate_vm(public) == cost


@pytest.mark.parametrize("first_actor", [Actor.A, Actor.B])
def test_controller_uses_active_actor_perspective(first_actor: Actor) -> None:
    env = DinoRLEnv(MAP_ID, seed=8)
    env.reset(first_actor=first_actor)
    controller = DecisionController(
        compile_decision(
            "fn choose(s: Decision) -> ActionKind { "
            "if s.initiative == SELF && s.active_actor == SELF && s.self.movement_points > 0 "
            "{ return END_TURN; } return BITE; }"
        ),
        "version-1",
        first_actor,
    )
    assert controller.choose_action(env.snapshot_public(), env.legal_actions()) is Action.END_TURN
    assert controller.fallbacks == 0


def test_illegal_action_and_vm_errors_are_attributed() -> None:
    env = DinoRLEnv(MAP_ID, seed=8)
    env.reset(first_actor=Actor.A)
    controller = DecisionController(
        compile_decision("fn choose(s: Decision) -> ActionKind { return BITE; }"),
        "version-1",
        Actor.A,
    )
    assert controller.choose_action(env.snapshot_public(), env.legal_actions()) is Action.END_TURN
    assert controller.export_recovery_state() == {"fallbacks": 1}
    with pytest.raises(RewardRuntimeError, match="version-1.*DECISION_ILLEGAL_ACTION"):
        controller.choose_action(env.snapshot_public(), (False,) * len(Action))
    controller = DecisionController(
        compile_decision(
            "fn choose(s: Decision) -> ActionKind { "
            "if 1 / (s.round - s.round) > 0 { return BITE; } return END_TURN; }"
        ),
        "version-2",
        Actor.A,
    )
    with pytest.raises(RewardRuntimeError, match="version-2.*REWARD_RUNTIME"):
        controller.choose_action(env.snapshot_public(), env.legal_actions())
