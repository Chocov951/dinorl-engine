"""Fail-closed WSGI entrypoint for an HTTPS-terminated private beta."""

import os
from pathlib import Path

from dinorl_engine.standalone import create_app

secret = os.environ["DINORL_SESSION_SECRET"]
database = Path(os.environ["DINORL_DATABASE"])
if not database.is_absolute():
    raise RuntimeError("DINORL_DATABASE must be absolute")
training_config = os.environ.get("DINORL_TRAINING_CONFIG")
training_scheduler = os.environ.get("DINORL_TRAINING_SCHEDULER")
training_root = os.environ.get("DINORL_TRAINING_ROOT")
if not all((training_config, training_scheduler, training_root)):
    raise RuntimeError("all training configuration, scheduler and root paths are required")
if training_config and (
    not Path(training_config).is_absolute()
    or not Path(training_scheduler or "").is_absolute()
    or not training_root
    or not Path(training_root).is_absolute()
):
    raise RuntimeError("training configuration and scheduler paths must be absolute")
application = create_app(
    database=database,
    beta=True,
    secret_key=secret,
    timezone=os.environ.get("DINORL_TIMEZONE", "Europe/Paris"),
    training_config=Path(training_config) if training_config else None,
    training_scheduler=Path(training_scheduler) if training_scheduler else None,
    training_root=Path(training_root) if training_root else None,
)
