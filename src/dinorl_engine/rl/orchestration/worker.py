"""Single-process, unit-boundary worker for the initial RL-L9 scheduler."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import suppress

from dinorl_engine.rl.orchestration.database import JobStatus, OrchestrationStore
from dinorl_engine.rl.rewards.decision_controller import DecisionBotError

__all__ = ["SingleWorker"]
_ACTIVITY_INTERVAL_SECONDS = 30.0


class SingleWorker:
    """Execute one claimed job atomically; training work never crosses a unit boundary."""

    def __init__(self, store: OrchestrationStore) -> None:
        self._store = store

    def run_once(
        self, execute: Callable[[str], str | None], *, training_only: bool = False
    ) -> str | None:
        """Run one unit/task; ``None`` means successful non-training work."""

        from dinorl_engine.rl.orchestration.player_worker import exclusive_worker

        with exclusive_worker(self._store):
            return self._run_locked(execute, training_only=training_only)

    def _run_locked(
        self, execute: Callable[[str], str | None], *, training_only: bool
    ) -> str | None:
        from dinorl_engine.rl.orchestration.player_worker import (
            CancelAtBoundary,
            ReconciliationEmpty,
            ReconciliationPending,
        )
        from dinorl_engine.rl.rewards.runtime import RewardRuntimeError
        from dinorl_engine.rl.training.provenance import PlayerRuntimeMismatch

        job_id = self._store.claim_next(training_only=training_only)
        if job_id is None:
            return None
        stopped = threading.Event()
        phase = "training" if training_only else "working"

        def heartbeat() -> None:
            while not stopped.wait(_ACTIVITY_INTERVAL_SECONDS):
                try:
                    self._store.heartbeat(job_id, phase=phase)
                except (OSError, sqlite3.Error):
                    # Activity reporting must not invalidate an otherwise committed unit.
                    continue

        with suppress(OSError, sqlite3.Error):
            self._store.heartbeat(job_id, phase=phase)
        reporter = threading.Thread(target=heartbeat, name="dinorl-heartbeat", daemon=True)
        reporter.start()
        try:
            try:
                unit_id = execute(job_id)
            finally:
                stopped.set()
                reporter.join()
        except CancelAtBoundary:
            self._store._cancel_running_at_boundary(job_id)
            return job_id
        except DecisionBotError as error:
            self._store.reward_failure(job_id, error.failure_code)
            return job_id
        except RewardRuntimeError as error:
            self._store.reward_failure(job_id, error.code)
            return job_id
        except PlayerRuntimeMismatch:
            self._store.provenance_failure(job_id)
            return job_id
        except ReconciliationPending:
            self._store.technical_failure(
                job_id, "RECONCILIATION_PENDING", reconciliation_required=True
            )
            return job_id
        except ReconciliationEmpty:
            self._store.resolve_empty_reconciliation(job_id)
            return job_id
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", None)
            if not isinstance(code, int) or (code & 0xFF) not in {
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            }:
                raise
            self._store.technical_failure(job_id, "DATABASE_BUSY")
            return job_id
        except OSError:
            self._store.technical_failure(job_id, "IO_ERROR")
            return job_id
        if unit_id is None:
            self._store.transition(job_id, JobStatus.COMPLETED, "completed")
        else:
            self._store.complete_unit(job_id, unit_id)
        return job_id
