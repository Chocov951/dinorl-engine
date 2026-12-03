import pytest

from dinorl_engine.core.actions import Action
from dinorl_engine.rl.rewards.decision import compile_decision
from dinorl_engine.rl.rewards.dsl import RewardParseError, RewardTypeError
from dinorl_engine.rl.rewards.runtime import compile_reward


def test_reward_assignment_survives_nested_blocks_and_resets_per_call() -> None:
    program = compile_reward("""
        fn bonus(n: Number) -> Number { return n + 1; }
        fn reward(t: Transition) -> Number {
            var score: Number = 1;
            if t.before.round > 1 {
                var increment: Number = bonus(score);
                if increment > 1 { score = score + increment; }
                score = score + 2;
            } else {
                score = score - 1;
            }
            return score;
        }
    """)
    for round_number, expected in ((2, 5), (1, 0), (2, 5)):
        transition = {"before": {"round": round_number}}
        assert program.evaluate_vm(transition) == program.evaluate_reference(transition) == expected


def test_bot_assignment_supports_positions_and_does_not_leak_block_locals() -> None:
    program = compile_decision("""
        fn choose(s: Decision) -> ActionKind {
            var target: Position = position(0, 0);
            if s.round > 1 {
                var BITE: ActionKind = REST;
                target = position(0, 1);
            }
            if column(target) == 1 { return BITE; }
            return END_TURN;
        }
    """)
    assert program.choose({"round": 2}) is Action.BITE
    assert program.choose({"round": 1}) is Action.END_TURN


@pytest.mark.parametrize(
    "statements",
    [
        "let x: Number = 0; x = 1;",
        "x = 1;",
        "var x: Number = 0; x = BITE;",
        "var x: Number = BITE;",
        "if 1 == 1 { var x: Number = 0; } x = 1;",
        "if 1 == 1 { var x: Number = 0; } return x;",
        "var x: Number = 0; var x: Number = 1;",
        "var n: Number = 0; t = t;",
    ],
)
def test_rejects_bad_mutable_bindings(statements: str) -> None:
    with pytest.raises(RewardTypeError):
        compile_reward(f"fn reward(t: Transition) -> Number {{ {statements} return 0; }}")


def test_rejects_assignment_to_a_state_field() -> None:
    with pytest.raises(RewardParseError):
        compile_decision("fn choose(s: Decision) -> ActionKind { s.self.hp = 5; return END_TURN; }")


def test_call_from_assignment_participates_in_cycle_detection() -> None:
    with pytest.raises(RewardTypeError, match="REWARD_TYPE_CYCLE"):
        compile_reward(
            "fn reward(t: Transition) -> Number { var n: Number = 0; n = reward(t); return n; }"
        )


def test_var_remains_usable_as_an_existing_local_name() -> None:
    program = compile_reward(
        "fn reward(t: Transition) -> Number { let var: Number = 1; return var; }"
    )
    assert program.evaluate_vm({}) == 1
