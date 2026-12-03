import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from dinorl_engine.core.constants import Actor
from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
from dinorl_engine.rl.rewards.decision import DECISION_LANGUAGE, compile_decision
from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
from dinorl_engine.rl.training.config import PPOConfig
from dinorl_engine.rl.training.opponent_pool import FrozenOpponentPool
from dinorl_engine.rl.training.player_config import PlayerTrainingConfig, branch_transfer_kind
from dinorl_engine.rl.training.provenance import trusted_previous_runtime


def build_pool(source: str, *, mixed: bool = True) -> FrozenOpponentPool:
    return FrozenOpponentPool.from_mapping(
        {
            "format": "training-opponent-pool-v1",
            "id": "pool-demo",
            "name": "Demo",
            "members": [
                *([{"id": "prudent-v1"}] if mixed else []),
                {
                    "id": "bot-demo",
                    "name": "Bot",
                    "version_id": "botv-demo",
                    "language": DECISION_LANGUAGE,
                    "sha256": compile_decision(source).sha256,
                    "source": source,
                },
            ],
        }
    )


def test_frozen_pool_is_uniform_and_restores_programmed_opponent() -> None:
    pool = build_pool("fn choose(s: Decision) -> ActionKind { return END_TURN; }")
    chosen = [
        pool.select(selection_seed=seed, learner_actor=Actor.A, first_actor=Actor.B)[0]
        for seed in range(20)
    ]
    assert chosen == [Random(seed).choice(("prudent-v1", "bot-demo")) for seed in range(20)]
    restored = pool.restore(
        opponent_id="bot-demo",
        selection_seed=0,
        learner_actor=Actor.A,
        first_actor=Actor.B,
        controller_state={"fallbacks": 3},
    )
    assert restored.export_recovery_state() == {"fallbacks": 3}
    old = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig())
    new = PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(), pool)
    assert new.to_mapping()["format"] == "player-training-config-v2"
    assert PlayerTrainingConfig.from_mapping(new.to_mapping()) == new
    assert branch_transfer_kind(old, new) == "weights_only"
    assert branch_transfer_kind(new, new) == "exact"


def test_mid_episode_restore_replays_active_opponent_and_rng() -> None:
    from dinorl_engine.core.actions import Action

    pool = build_pool("fn choose(s: Decision) -> ActionKind { return BITE; }", mixed=False)
    original = DinoRLSingleAgentEnv(seed=20, training_opponent_pool=pool)
    original.begin_opponent_diagnostics()
    original.reset(options={"learner_actor": Actor.A, "first_actor": Actor.B})
    before = original.export_recovery_state()
    assert before["opponent_id"] == "bot-demo"
    assert before["opponent_state"] == {"fallbacks": 1}
    assert original.opponent_diagnostics() == {"bot-demo": {"episodes": 1, "fallbacks": 1}}
    resumed = DinoRLSingleAgentEnv(seed=20, training_opponent_pool=pool)
    resumed.restore_recovery_state(before)
    assert resumed.export_recovery_state() == before
    for env in (original, resumed):
        env.begin_opponent_diagnostics()
        env.step(int(Action.END_TURN))
    assert original.export_recovery_state() == resumed.export_recovery_state()
    assert original.opponent_diagnostics() == resumed.opponent_diagnostics()
    for env in (original, resumed):
        env.reset()
    assert original.export_recovery_state() == resumed.export_recovery_state()


def test_historical_runtime_requires_exact_archive_and_compatible_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = "src/dinorl_engine/core/engine.py"
    dsl = "src/dinorl_engine/rl/rewards/dsl.py"
    old: dict[str, object] = {
        "format": "player-runtime-provenance-v2",
        "python": "3.12.0",
        "packages": {"torch": "cpu"},
        "files": {core: "engine-v1", dsl: "old"},
    }
    new = {**old, "files": {core: "engine-v1", dsl: "new"}}
    assert not trusted_previous_runtime(old, new)
    archive = tmp_path / "previous.json"
    archive.write_text(json.dumps([old]), encoding="utf-8")
    monkeypatch.setenv("DINORL_PREVIOUS_RUNTIME", str(archive))
    assert trusted_previous_runtime(old, new)
    assert not trusted_previous_runtime({**old, "files": {core: "tampered"}}, new)
    assert not trusted_previous_runtime(old, {**new, "files": {core: "engine-v2"}})


def test_historical_runtime_matches_git_checkout_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "src/dinorl_engine/core/engine.py"
    source = tmp_path / key
    source.parent.mkdir(parents=True)
    lf = b"def engine():\n    return 1\n"
    old: dict[str, object] = {
        "format": "player-runtime-provenance-v2",
        "python": "3.12.0",
        "packages": {"torch": "cpu"},
        "files": {key: sha256(lf.replace(b"\n", b"\r\n")).hexdigest()},
    }
    new = {**old, "files": {key: sha256(lf).hexdigest()}}
    archive = tmp_path / "old.json"
    archive.write_text(json.dumps([old]), encoding="utf-8")
    monkeypatch.setenv("DINORL_PREVIOUS_RUNTIME", str(archive))
    source.write_bytes(lf)
    assert trusted_previous_runtime(old, new, repository=tmp_path)
    source.write_bytes(lf.replace(b"return 1", b"return 2"))
    assert not trusted_previous_runtime(old, new, repository=tmp_path)
