from pathlib import Path

from safetensors.torch import load_file

from dinorl_engine.controllers.random_legal import RANDOM_LEGAL_CONTROLLER_ID
from dinorl_engine.core.constants import Actor
from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.evaluation.match import run_evaluation_game
from dinorl_engine.rl.policies.local_mlp_v2 import LocalMLPV2Architecture
from dinorl_engine.rl.training.unit import create_maskable_ppo
from dinorl_engine.standalone.player_evaluation import reference_controller, reference_games
from dinorl_engine.standalone.training_bots import training_reference_pool


def test_reference_diagnostic_uses_200_seeded_and_balanced_games() -> None:
    games = reference_games(101)
    assert tuple(games) == (
        *(bot.id for bot in training_reference_pool().members),
        RANDOM_LEGAL_CONTROLLER_ID,
    )
    assert sum(map(len, games.values())) == 200
    for matches in games.values():
        assert len(matches) == 50
        assert len({game.seed for game in matches}) == 25
        assert len({game.game_id for game in matches}) == 50
        for home, away in zip(matches[::2], matches[1::2], strict=True):
            assert home.seed == away.seed
            assert (home.first_actor, away.first_actor) == (Actor.A, Actor.B)
    assert reference_games(101) == games
    assert reference_games(102) != games


def test_programmed_reference_games_replay_the_same_seeded_actions() -> None:
    environment = DinoRLSingleAgentEnv(seed=101)
    try:
        model = create_maskable_ppo(
            environment,
            seed=101,
            architecture=LocalMLPV2Architecture.COMPACT,
        )
        weights = Path("artifacts/rl/starter-zero-v1/weights.safetensors")
        model.policy.load_state_dict(load_file(weights, device="cpu"))
        for opponent, matches in reference_games(101).items():
            spec = matches[0]
            assert (reference_controller(spec) is None) == (opponent == RANDOM_LEGAL_CONTROLLER_ID)
            runs = [
                run_evaluation_game(
                    model,
                    spec,
                    deterministic=False,
                    diagnostic_replay=True,
                    opponent_controller=reference_controller(spec),
                )
                for _ in range(2)
            ]
            assert runs[0].replay_sha256 is not None
            assert runs[0].replay_sha256 == runs[1].replay_sha256
    finally:
        environment.close()
