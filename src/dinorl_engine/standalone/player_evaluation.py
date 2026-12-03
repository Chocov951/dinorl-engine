"""Reproducible, balanced diagnostics for the standalone player's reference pool."""

from collections.abc import Callable, Mapping

from sb3_contrib import MaskablePPO

from dinorl_engine.controllers.protocol import Controller
from dinorl_engine.controllers.random_legal import RANDOM_LEGAL_CONTROLLER_ID
from dinorl_engine.rl.evaluation.player_publication import complete_evaluation_scores
from dinorl_engine.rl.evaluation.protocol import EvaluationGameSpec
from dinorl_engine.rl.evaluation.stochastic import paired_game_specs
from dinorl_engine.rl.evaluation.suites import _evaluate
from dinorl_engine.standalone.training_bots import training_reference, training_reference_pool

REFERENCE_SUITE = "player-reference-v1"
REFERENCE_PAIRS = 25


def reference_games(seed: int) -> dict[str, tuple[EvaluationGameSpec, ...]]:
    return {
        opponent: paired_game_specs(seed=seed, opponent_id=opponent, confrontations=REFERENCE_PAIRS)
        for opponent in (
            *(bot.id for bot in training_reference_pool().members),
            RANDOM_LEGAL_CONTROLLER_ID,
        )
    }


def reference_controller(spec: EvaluationGameSpec) -> Controller | None:
    bot = training_reference(spec.opponent_id)
    return bot.controller(spec.first_actor) if bot is not None else None


def evaluate_reference(
    model: MaskablePPO, *, seed: int, progress: Callable[[int, int], None] | None = None
) -> dict[str, object]:
    games = reference_games(seed)
    report = _evaluate(
        model,
        suite=REFERENCE_SUITE,
        games_by_opponent=games,
        deterministic=False,
        diagnostic_directory=None,
        progress=progress,
        opponent_factory=reference_controller,
    )
    report["evaluation_seed"] = seed
    report["pair_seeds"] = {
        opponent: [match.seed for match in specs[::2]] for opponent, specs in games.items()
    }
    report["bot_versions"] = {
        bot.id: {"version_id": bot.version_id, "sha256": bot.program.sha256}
        for bot in training_reference_pool().members
        if bot.program is not None
    }
    return report


def reference_scores(report: Mapping[str, object]) -> Mapping[str, object] | None:
    counts = {
        opponent: 2 * REFERENCE_PAIRS
        for opponent in (
            *(bot.id for bot in training_reference_pool().members),
            RANDOM_LEGAL_CONTROLLER_ID,
        )
    }
    return complete_evaluation_scores(report, suite=REFERENCE_SUITE, counts=counts)
