"""Capture the trusted code and runtime used by new player training runs."""

import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Final

_SOURCE_DIRECTORIES: Final = (
    "core",
    "controllers",
    "match",
    "rl/env",
    "rl/rewards",
    "rl/training",
    "rl/policies",
    "rl/evaluation",
)
_ADDITIONAL_FILES: Final = (
    "rl/orchestration/player_ppo.py",
    "rl/s6.py",
    "rl/s6_config.py",
    "rl/versions.py",
    "rl/contracts.py",
    "rl/s5c/a3.py",
    "rl/s5c/evidence.py",
)
_V2_ADDITIONAL_FILES: Final = (
    "standalone/training_requests.py",
    "standalone/training_worker.py",
    "standalone/checkpoint_evaluations.py",
    "standalone/publication.py",
    "rl/orchestration/player_worker.py",
    "rl/orchestration/ledger.py",
    "rl/orchestration/database.py",
    "rl/orchestration/worker.py",
)


class PlayerRuntimeMismatch(RuntimeError):
    """The server runtime no longer matches an existing player run."""


def capture_runtime_provenance(
    *, repository: Path | None = None, legacy_v1: bool = False
) -> dict[str, object]:
    """Hash the runtime sources using stable repository-relative names."""
    root = Path(__file__).resolve().parents[4] if repository is None else repository.resolve()
    package = root / "src" / "dinorl_engine"
    paths: list[Path] = []
    for name in _SOURCE_DIRECTORIES:
        entries = sorted((package / name).glob("*.py"))
        if not entries:
            raise ValueError(f"runtime source directory is unavailable: {name}")
        paths.extend(entries)
    for name in _ADDITIONAL_FILES + (() if legacy_v1 else _V2_ADDITIONAL_FILES):
        candidate = package / name
        if not candidate.is_file():
            raise ValueError(f"runtime source is unavailable: {name}")
        paths.append(candidate)
    arena = root / "fixtures" / "maps" / "arena_mvp_v1.json"
    if not arena.is_file():
        raise ValueError("runtime map fixture is unavailable")
    paths.append(arena)
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    return {
        "format": "player-runtime-provenance-v1" if legacy_v1 else "player-runtime-provenance-v2",
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "gymnasium",
                "numpy",
                "safetensors",
                "sb3-contrib",
                "stable-baselines3",
                "torch",
            )
        },
        "files": files,
    }


def provenance_sha256(value: dict[str, object]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def trusted_previous_runtime(
    previous: dict[str, object], current: dict[str, object], *, repository: Path | None = None
) -> bool:
    """Only allow archived runtime identities with the same core and policy stack."""
    location = os.environ.get("DINORL_PREVIOUS_RUNTIME")
    if not location:
        return False
    try:
        recorded = json.loads(Path(location).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, list) or previous not in recorded:
        return False
    old_files, new_files = previous.get("files"), current.get("files")
    if not isinstance(old_files, dict) or not isinstance(new_files, dict):
        return False
    prefixes = ("src/dinorl_engine/core/", "src/dinorl_engine/rl/policies/", "fixtures/maps/")
    old_core = {k: v for k, v in old_files.items() if k.startswith(prefixes)}
    new_core = {k: v for k, v in new_files.items() if k.startswith(prefixes)}
    if (
        previous.get("python") != current.get("python")
        or previous.get("packages") != current.get("packages")
        or not old_core
        or old_core.keys() != new_core.keys()
    ):
        return False
    root = Path(__file__).resolve().parents[4] if repository is None else repository
    for path, digest in new_core.items():
        if digest == old_core[path]:
            continue
        # A Git archive and a working tree can differ only by checkout EOL settings.
        try:
            data = (root / path).read_bytes()
        except OSError:
            return False
        lf = data.replace(b"\r\n", b"\n")
        original_newlines = (lf, lf.replace(b"\n", b"\r\n"))
        if hashlib.sha256(data).hexdigest() != digest or old_core[path] not in {
            hashlib.sha256(content).hexdigest() for content in original_newlines
        }:
            return False
    return True
