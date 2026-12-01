import subprocess
import sys
from pathlib import Path

import pytest

from dinorl_engine.rl.orchestration.database import OrchestrationStore
from dinorl_engine.rl.orchestration.player_worker import WorkerBusy, exclusive_worker
from dinorl_engine.rl.orchestration.worker import SingleWorker


def test_exclusive_worker_refuses_second_owner_and_recovers_running_job(tmp_path: Path) -> None:
    store = OrchestrationStore(tmp_path / "db.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    with exclusive_worker(store):
        assert store.claim_next() == job
        with pytest.raises(WorkerBusy), exclusive_worker(store):
            pass
        assert store.status(job)["status"] == "running"
    with exclusive_worker(store):
        assert store.status(job)["status"] == "queued"
        assert store.claim_next() == job


def test_worker_recovers_job_after_unexpected_interruption(tmp_path: Path) -> None:
    store = OrchestrationStore(tmp_path / "db.sqlite3")
    job = store.submit_training(owner_id="alice", run_id="run-a", budget_units=2, key="a")
    worker = SingleWorker(store)

    def crash(_: str) -> str:
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        worker.run_once(crash)
    assert store.status(job)["status"] == "running"
    assert worker.run_once(lambda _: "unit-1") == job
    assert store.status(job)["validated_units"] == 1


def test_second_process_cannot_take_worker_lock(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    store = OrchestrationStore(path)
    code = (
        "import sys; from pathlib import Path; "
        "from dinorl_engine.rl.orchestration.database import OrchestrationStore; "
        "from dinorl_engine.rl.orchestration.player_worker import exclusive_worker; "
        "s=OrchestrationStore(Path(sys.argv[1])); "
        "c=exclusive_worker(s); c.__enter__()"
    )
    with exclusive_worker(store):
        result = subprocess.run(
            [sys.executable, "-c", code, str(path)], capture_output=True, check=False
        )
        assert result.returncode != 0
        assert b"WorkerBusy" in result.stderr


def test_lock_is_released_when_worker_process_is_terminated(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    store = OrchestrationStore(path)
    code = (
        "import sys,time; from pathlib import Path; "
        "from dinorl_engine.rl.orchestration.database import OrchestrationStore; "
        "from dinorl_engine.rl.orchestration.player_worker import exclusive_worker; "
        "s=OrchestrationStore(Path(sys.argv[1])); "
        "c=exclusive_worker(s); c.__enter__(); print('locked',flush=True); time.sleep(30)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(WorkerBusy), exclusive_worker(store):
            pass
    finally:
        child.terminate()
        child.communicate(timeout=10)
    with exclusive_worker(store):
        pass
