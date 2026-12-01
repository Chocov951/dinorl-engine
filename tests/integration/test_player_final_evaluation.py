import sqlite3
from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.player_ppo import PPORecoveryBridge, player_metadata
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.training_requests import TrainingRequests
from dinorl_engine.standalone.training_worker import finalize_one


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("reuse_periodic", [False, True])
def test_final_evaluation_is_persisted_then_completes_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom: bool, reuse_periodic: bool
) -> None:
    from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
    from dinorl_engine.rl.training.config import PPOConfig
    from dinorl_engine.rl.training.player_config import PlayerTrainingConfig

    db = tmp_path / "web.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE player_agents(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        connection.execute("INSERT INTO player_agents VALUES ('a', 'alice')")
    config = S6Config.load(Path("configs/rl/s6.yaml"))
    requests = TrainingRequests(db)
    settings = (
        PlayerTrainingConfig(REFERENCE_REWARD_SOURCE, PPOConfig(gamma=0.7)) if custom else None
    )
    run = requests.submit(
        owner="alice",
        agent_id="a",
        seed=20,
        units=1,
        key="k",
        config_sha256=config.sha256,
        player_config=settings,
    )
    scheduler = OrchestrationStore(tmp_path / "scheduler.sqlite3")
    requests.dispatch_one(scheduler)
    job = scheduler.claim_next()
    assert job is not None
    root = tmp_path / "runs"
    bridge = PPORecoveryBridge(
        root / str(run["run_id"]),
        run_id=str(run["run_id"]),
        units=1,
        metadata=player_metadata(config, seed=20, player_config=settings),
    )

    def write(directory: Path) -> tuple[str, ...]:
        (directory / "model.zip").write_bytes(b"trusted")
        (directory / "ppo_state.npz").write_bytes(b"trusted")
        return "model.zip", "ppo_state.npz"

    checkpoint = bridge.recovery.commit_json_state(
        unit_id="unit-1",
        sequence=1,
        state={
            "format": "dinorl-ppo-unit-recovery-v1",
            "run_id": run["run_id"],
            "metadata": player_metadata(config, seed=20, player_config=settings),
        },
        write_files=write,
    )
    bridge.reconcile(1)
    scheduler.complete_unit(job, "unit-1")
    if reuse_periodic:
        from dinorl_engine.standalone.checkpoint_evaluations import (
            begin_checkpoint_evaluation,
            finish_checkpoint_evaluation,
        )

        begin_checkpoint_evaluation(
            db, run_id=bridge.run_id, unit=1, checkpoint_sha256=checkpoint.files["model.zip"]
        )
        finish_checkpoint_evaluation(
            db,
            run_id=bridge.run_id,
            unit=1,
            checkpoint_sha256=checkpoint.files["model.zip"],
            evaluation={
                "scores": {
                    "random-legal-v1": 0.5,
                    "aggressive-v1": 0.5,
                    "prudent-v1": 0.5,
                    "opportunist-v1": 0.5,
                }
            },
        )
    calls: list[int] = []
    transition = scheduler.transition

    def crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("interrupted after report")

    monkeypatch.setattr(scheduler, "transition", crash)
    with pytest.raises(RuntimeError, match="interrupted after report"):
        finalize_one(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate=lambda _path, _seed: (
                calls.append(1)
                or {
                    "scores": {
                        "random-legal-v1": 0.5,
                        "aggressive-v1": 0.5,
                        "prudent-v1": 0.5,
                        "opportunist-v1": 0.5,
                    }
                }
            ),
        )
    assert scheduler.status(job)["status"] == "evaluating"
    with sqlite3.connect(db) as connection:
        original = connection.execute(
            "SELECT report_json FROM player_final_evaluations WHERE run_id=?", (run["run_id"],)
        ).fetchone()[0]
        connection.execute(
            "UPDATE player_final_evaluations SET report_json='{}' WHERE run_id=?", (run["run_id"],)
        )
    monkeypatch.setattr(scheduler, "transition", transition)
    with pytest.raises(RuntimeError, match="invalid final evaluation"):
        finalize_one(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate=lambda *_: pytest.fail("must not reevaluate"),
        )
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE player_final_evaluations SET report_json=? WHERE run_id=?",
            (original, run["run_id"]),
        )
    assert (
        finalize_one(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate=lambda *_: pytest.fail("already saved evaluation must be reused"),
        )
        == job
    )
    assert calls == ([] if reuse_periodic else [1])
    assert scheduler.status(job)["status"] == "completed"
    with sqlite3.connect(db) as connection:
        report = connection.execute(
            "SELECT report_json FROM player_final_evaluations WHERE run_id=?", (run["run_id"],)
        ).fetchone()
    assert report is not None and '"random-legal-v1"' in report[0]
    from dinorl_engine.standalone import create_app
    from dinorl_engine.standalone.accounts import create_account

    app = create_app(
        database=db,
        beta=True,
        secret_key="x" * 64,
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=scheduler.database_path,
        training_root=root,
    )
    create_account(db, "alice", "un-mot-de-passe-solide-1")
    client = app.test_client()
    client.post("/login", json={"username": "alice", "password": "un-mot-de-passe-solide-1"})
    checkpoints = client.get(f"/api/training/{run['run_id']}/checkpoints")
    assert checkpoints.status_code == 200
    assert checkpoints.json[0]["evaluation_status"] == "evaluated"
    response = client.get(f"/api/training/{run['run_id']}/evaluation")
    assert response.status_code == 200
    assert response.json["publication_eligible"] is None
    assert response.json["publication_evaluation_status"] == "not_evaluated"
    create_account(db, "bob", "un-mot-de-passe-solide-2")
    bob = app.test_client()
    bob.post("/login", json={"username": "bob", "password": "un-mot-de-passe-solide-2"})
    assert bob.get(f"/api/training/{run['run_id']}/evaluation").status_code == 404
    assert (
        finalize_one(
            requests,
            scheduler,
            root=root,
            config=config,
            evaluate=lambda *_: pytest.fail("must not reevaluate"),
        )
        is None
    )
