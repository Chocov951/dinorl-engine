"""Player PPO parameters must reach the trusted learner construction."""

import pytest

from dinorl_engine.rl.training.config import PPOConfig
from dinorl_engine.rl.training.unit import create_maskable_ppo


def test_player_ppo_parameters_reach_model_without_changing_server_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = PPOConfig(
        learning_rate=0.004,
        gamma=0.8,
        entropy_coef=0.13,
        gae_lambda=0.7,
        clip_range=0.4,
        batch_size=128,
    )
    captured: dict[str, object] = {}

    def fake_model(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("dinorl_engine.rl.training.unit.MaskablePPO", fake_model)
    create_maskable_ppo(object(), seed=20, n_steps=1024, ppo=settings)  # type: ignore[arg-type]
    assert captured["learning_rate"] == settings.learning_rate
    assert captured["gamma"] == settings.gamma
    assert captured["ent_coef"] == settings.entropy_coef
    assert captured["gae_lambda"] == settings.gae_lambda
    assert captured["clip_range"] == settings.clip_range
    assert captured["batch_size"] == settings.batch_size
    assert captured["n_steps"] == 1024
    assert captured["n_epochs"] == 4
    assert captured["device"] == "cpu"
