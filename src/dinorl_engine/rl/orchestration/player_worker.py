"""Crash reconciliation rules for player-owned PPO execution."""

import errno
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from dinorl_engine.rl.orchestration.database import OrchestrationStore


class ReconciliationError(RuntimeError):
    """The scheduler and trusted recovery cannot safely be reconciled."""


class WorkerBusy(RuntimeError):
    """The orchestration database is already owned by a worker."""


class CancelAtBoundary(Exception):
    """Cancellation is safe before starting another unit."""


class ReconciliationPending(Exception):
    """A committed unit cannot yet be reconciled with its billing ledger."""


class ReconciliationEmpty(Exception):
    """The inspected recovery proves that no new unit was committed."""


def continuation_sequence(*, parent_unit: int, recovered_unit: int) -> int:
    """Map a branch's absolute recovery sequence to newly trained units."""
    if type(parent_unit) is not int or type(recovered_unit) is not int:
        raise ReconciliationError("checkpoint counters must be integers")
    if parent_unit < 0 or recovered_unit < parent_unit:
        raise ReconciliationError("recovery predates its parent checkpoint")
    return recovered_unit - parent_unit


@contextmanager
def exclusive_worker(store: OrchestrationStore) -> Iterator[None]:
    """Hold an OS-released lock for the entire worker lifetime before recovery."""
    path = store.database_path.with_suffix(store.database_path.suffix + ".worker.lock")
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                raise WorkerBusy("worker lock is already held") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]
            except BlockingIOError as error:
                raise WorkerBusy("worker lock is already held") from error
        try:
            store._recover_interrupted_jobs()
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]


def next_unit(
    *, validated: int, recovered: int, reserved: int
) -> tuple[Literal["reconcile", "train", "complete"], int]:
    """Decide without running PPO or altering either persistence authority."""
    if any(type(value) is not int for value in (validated, recovered, reserved)):
        raise ReconciliationError("unit counters must be integers")
    if reserved <= 0 or not 0 <= validated <= recovered <= reserved or recovered > validated + 1:
        raise ReconciliationError("scheduler and recovery counters disagree")
    if recovered > validated:
        return "reconcile", recovered
    if recovered == reserved:
        return "complete", recovered
    return "train", recovered + 1


def run_player_unit(
    store: OrchestrationStore,
    *,
    recovery_sequence: Callable[[str], int],
    train: Callable[[str, int], None],
    reconcile: Callable[[str, int], None],
) -> str | None:
    """Claim one job, reconcile or train, then validate only a committed unit."""
    from dinorl_engine.rl.orchestration.worker import SingleWorker

    def execute(job_id: str) -> str:
        status = store.status(job_id)
        validated, reserved = status.get("validated_units"), status.get("reserved_units")
        if type(validated) is not int or type(reserved) is not int:
            raise ReconciliationError("job is not a reserved training run")
        try:
            recovered = recovery_sequence(job_id)
        except (OSError, sqlite3.OperationalError) as error:
            raise ReconciliationPending() from error
        action, unit = next_unit(validated=validated, recovered=recovered, reserved=reserved)
        if action == "complete":
            raise ReconciliationError("completed run cannot accept another unit")
        if status.get("reconciliation_pending") == 1 and action != "reconcile":
            if action == "train":
                raise ReconciliationEmpty()
            raise ReconciliationError("pending recovery is unavailable")
        if action == "train" and status.get("cancel_requested") == 1:
            raise CancelAtBoundary()
        if action == "train":
            try:
                train(job_id, unit)
            except (OSError, sqlite3.OperationalError):
                # The atomic rename may have completed before a later I/O error.
                # Reconcile a verified unit instead of releasing its reservation.
                try:
                    recovered = recovery_sequence(job_id)
                except (OSError, sqlite3.OperationalError) as error:
                    raise ReconciliationPending() from error
                if recovered != unit:
                    raise
            try:
                recovered = recovery_sequence(job_id)
            except (OSError, sqlite3.OperationalError) as error:
                raise ReconciliationPending() from error
            if recovered != unit:
                raise ReconciliationError("training did not commit the expected recovery")
        try:
            reconcile(job_id, unit)
        except (OSError, sqlite3.OperationalError) as error:
            raise ReconciliationPending() from error
        return f"unit-{unit}"

    return SingleWorker(store).run_once(execute, training_only=True)
