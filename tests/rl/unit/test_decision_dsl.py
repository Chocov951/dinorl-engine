import pytest

from dinorl_engine.core.actions import Action
from dinorl_engine.rl.rewards.decision import compile_decision
from dinorl_engine.rl.rewards.dsl import RewardParseError, RewardTypeError
from dinorl_engine.rl.rewards.runtime import RewardRuntimeError


def test_choose_returns_one_action_deterministically() -> None:
    program = compile_decision(
        """
        fn fallback() -> ActionKind { return END_TURN; }
        fn choose(s: Decision) -> ActionKind {
            if s.self.movement_points > 0 && is_legal(s, MOVE_NORTH) {
                return MOVE_NORTH;
            }
            return fallback();
        }
        """
    )
    view = {"self": {"movement_points": 2}, "legal_actions": {"MOVE_NORTH": True}}
    assert program.choose(view) is Action.MOVE_NORTH
    assert program.choose(view) is Action.MOVE_NORTH
    assert program.choose({"self": {"movement_points": 0}}) is Action.END_TURN


@pytest.mark.parametrize(
    "source",
    [
        "fn reward(t: Decision) -> ActionKind { return END_TURN; }",
        "fn choose(s: Decision) -> ActionKind { return 0; }",
        "fn choose(s: Decision) -> ActionKind { if s.round > 1 { return REST; } }",
        "fn choose(s: Decision) -> ActionKind { "
        "if s.outcome == WIN { return REST; } return BITE; }",
        "fn choose(s: Decision) -> ActionKind { "
        "if bite_hit(s, SELF) { return REST; } return BITE; }",
        "fn choose(s: Decision) -> ActionKind { return choose(s); }",
        "fn choose(s: Transition) -> ActionKind { return END_TURN; }",
        "fn min(n: Number) -> Number { return n; } "
        "fn choose(s: Decision) -> ActionKind { "
        "if min(1, 2) > 0 { return BITE; } return END_TURN; }",
    ],
)
def test_choose_rejects_invalid_programs(source: str) -> None:
    with pytest.raises((RewardParseError, RewardTypeError)) as error:
        compile_decision(source)
    assert error.value.span.line == 1
    assert error.value.span.column > 0


def test_choose_shares_vm_numeric_errors() -> None:
    program = compile_decision(
        "fn choose(s: Decision) -> ActionKind { "
        "if 1 / s.round > 1 { return REST; } return END_TURN; }"
    )
    with pytest.raises(RewardRuntimeError):
        program.choose({"round": 0})


def test_choose_stops_at_instruction_limit() -> None:
    definitions = ["fn f0(n: Number) -> Number { return n; }"]
    for level in range(1, 15):
        helper = f"f{level - 1}"
        definitions.append(
            f"fn f{level}(n: Number) -> Number {{ return {helper}(n) + {helper}(n); }}"
        )
    definitions.append(
        "fn choose(s: Decision) -> ActionKind { "
        "if f14(s.round) > 0 { return BITE; } return END_TURN; }"
    )
    with pytest.raises(RewardRuntimeError, match="REWARD_RUNTIME_LIMIT"):
        compile_decision("\n".join(definitions)).choose({"round": 1})


def test_choose_builds_and_inspects_positions() -> None:
    program = compile_decision("""
        fn choose(s: Decision) -> ActionKind {
            let north: Position = neighbor(position(1, 2), NORTH);
            if row(north) == 0 && column(north) == 2 && in_bounds(north)
               && !in_bounds(neighbor(north, NORTH)) && tile_at(north) == MUD {
                return MOVE_NORTH;
            }
            return END_TURN;
        }
    """)
    assert (
        program.choose(
            {
                "tiles": {"0,2": "MUD"},
                "map": {"rows": 3, "columns": 3, "walls": (), "mud": ((0, 2),)},
            }
        )
        is Action.MOVE_NORTH
    )


def test_step_towards_routes_around_a_wall_and_uses_legal_mask() -> None:
    program = compile_decision("""
        fn choose(s: Decision) -> ActionKind { return step_towards(s, position(1, 2)); }
    """)
    view = {
        "self": {"position": (1, 0)},
        "map": {"rows": 3, "columns": 3, "walls": ((1, 1),), "mud": ()},
    }
    assert (
        program.choose({**view, "legal_actions": {"MOVE_NORTH": True, "MOVE_SOUTH": True}})
        is Action.MOVE_NORTH
    )
    assert program.choose({**view, "legal_actions": {"MOVE_SOUTH": True}}) is Action.MOVE_SOUTH
    assert program.choose(view) is Action.END_TURN


def test_position_rejects_fractional_coordinates() -> None:
    program = compile_decision("""
        fn choose(s: Decision) -> ActionKind {
            if in_bounds(position(1.5, 2)) { return REST; }
            return END_TURN;
        }
    """)
    with pytest.raises(RewardRuntimeError, match="DECISION_RUNTIME_POSITION"):
        program.choose({})


def test_existing_helper_with_a_new_builtin_name_still_works() -> None:
    program = compile_decision("""
        fn position(s: Decision) -> ActionKind { return END_TURN; }
        fn choose(s: Decision) -> ActionKind { return position(s); }
    """)
    assert program.choose({}) is Action.END_TURN
