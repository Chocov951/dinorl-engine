"""Generate ordinary Reward DSL source from a closed set of numeric terms."""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation

from dinorl_engine.rl.rewards.runtime import compile_reward

_KEYS = frozenset(
    ("win", "loss", "draw", "self_points", "opponent_points", "self_damage", "opponent_damage")
)


def guided_reward_source(values: object) -> str:
    if not isinstance(values, Mapping) or set(values) != _KEYS:
        raise ValueError("guided reward requires exactly seven coefficients")
    terms: dict[str, str] = {}
    for name, value in values.items():
        if not isinstance(value, str) or not value or len(value) > 64:
            raise ValueError("reward coefficient must be a short numeric string")
        try:
            decimal = Decimal(value)
        except InvalidOperation as error:
            raise ValueError("invalid reward coefficient") from error
        if not decimal.is_finite() or not -400 <= decimal.adjusted() <= 308:
            raise ValueError("reward coefficient is outside the numeric range")
        terms[str(name)] = format(decimal, "f")
    source = (
        "fn reward(t: Transition) -> Number {\n"
        f"    return terminal_score(t, {terms['win']}, {terms['loss']}, {terms['draw']})\n"
        f"         + {terms['self_points']} * carcass_points_gained(t, SELF)\n"
        f"         + {terms['opponent_points']} * carcass_points_gained(t, OPPONENT)\n"
        f"         + {terms['self_damage']} * damage_dealt(t, SELF)\n"
        f"         + {terms['opponent_damage']} * damage_dealt(t, OPPONENT);\n"
        "}\n"
    )
    compile_reward(source)
    return source
