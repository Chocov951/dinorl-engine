"""V1 deterministic action selection using the bounded Reward DSL VM."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from dinorl_engine.core.actions import Action
from dinorl_engine.rl.rewards.bytecode import BytecodeFunction, compile_bytecode
from dinorl_engine.rl.rewards.dsl import (
    DECISION_PROFILE,
    RewardParseError,
    Span,
    canonical_source,
    parse_program,
    validate_program,
)
from dinorl_engine.rl.rewards.runtime import RewardRuntimeError, _run_bytecode

DECISION_LANGUAGE = "reward-dsl-choose-v1"


@dataclass(frozen=True, slots=True)
class DecisionProgram:
    sha256: str
    bytecode: tuple[BytecodeFunction, ...]
    warnings: tuple[str, ...]

    def choose(self, view: dict[str, object]) -> Action:
        value = _run_bytecode(self.bytecode, view, entrypoint=DECISION_PROFILE.entrypoint)
        if not isinstance(value, str) or value not in Action.__members__:
            raise RewardRuntimeError("DECISION_RUNTIME_ACTION", "invalid action returned")
        return Action[value]


@lru_cache(maxsize=256)
def compile_decision(source: str) -> DecisionProgram:
    program = parse_program(source, profile=DECISION_PROFILE)
    try:
        warnings = validate_program(program, profile=DECISION_PROFILE)
    except RecursionError as error:
        raise RewardParseError(
            "REWARD_PARSE_LIMIT", Span(1, 1), "syntax nesting exceeds resource limit"
        ) from error
    identity = f"{DECISION_LANGUAGE}\n{canonical_source(source)}"
    return DecisionProgram(
        sha256(identity.encode()).hexdigest(), compile_bytecode(program), warnings
    )
