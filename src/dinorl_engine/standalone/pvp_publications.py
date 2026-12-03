"""Score-free beta publication backed by verified, immutable inference artifacts."""

import hashlib
import json
import logging
import re
import sqlite3
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dinorl_engine.rl.artifacts.snapshots import _policy_weights, runtime_contract_hashes
from dinorl_engine.rl.orchestration.database import OrchestrationError, OrchestrationStore
from dinorl_engine.rl.orchestration.player_ppo import (
    PPORecoveryBridge,
    compatible_player_config_hash,
    player_metadata,
)
from dinorl_engine.rl.policies.local_mlp_v2 import (
    DinoRLCompactMLPV2FeaturesExtractor,
    LocalMLPV2Architecture,
)
from dinorl_engine.rl.s6_config import S6Config
from dinorl_engine.standalone.checkpoint_evaluations import list_checkpoint_evaluations
from dinorl_engine.standalone.training_requests import (
    RequestConflict,
    TrainingRequests,
    load_player_config,
)
from dinorl_engine.standalone.training_summary import checkpoint_catalog_digest, ranking_key

if TYPE_CHECKING:
    from sb3_contrib import MaskablePPO

    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv

LOGGER = logging.getLogger(__name__)


def initialize(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS pvp_publications (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, agent_id TEXT NOT NULL,
                run_id TEXT NOT NULL, unit INTEGER NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','published','failed')),
                weights_sha256 TEXT, legacy_evaluation_sha256 TEXT,
                contract_sha256 TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS pvp_publications_agent ON pvp_publications(agent_id, status);
            CREATE TABLE IF NOT EXISTS pvp_legacy_rejected (id TEXT PRIMARY KEY);
        """)


class Publications:
    def __init__(
        self,
        requests: TrainingRequests,
        scheduler: OrchestrationStore,
        root: Path,
        config: S6Config,
    ) -> None:
        self.requests = requests
        self.scheduler = scheduler
        self.root = root
        self.config = config
        self.path = requests.path

    def runs(self, owner: str, agent_id: str) -> list[sqlite3.Row] | None:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            if not db.execute(
                "SELECT 1 FROM player_agents WHERE id=? AND owner=?", (agent_id, owner)
            ).fetchone():
                return None
            return db.execute(
                "SELECT *, COALESCE(parent_unit,0) AS base FROM player_training_requests "
                "WHERE owner=? AND agent_id=? AND scheduler_job IS NOT NULL ORDER BY rowid DESC",
                (owner, agent_id),
            ).fetchall()

    def validated(self, run: sqlite3.Row) -> int:
        if not compatible_player_config_hash(self.config, run["config_sha256"]):
            raise RequestConflict("Configuration du checkpoint incompatible.")
        try:
            state = self.scheduler.status(run["scheduler_job"])
        except OrchestrationError as error:
            raise RequestConflict("Entraînement indisponible.") from error
        count = state.get("validated_units")
        if (
            state.get("owner_id") != run["owner"]
            or state.get("run_id") != run["run_id"]
            or type(count) is not int
            or not 0 <= count <= run["units"]
        ):
            raise RequestConflict("Validation du checkpoint indisponible.")
        return count

    def catalog(
        self, owner: str, agent_id: str
    ) -> tuple[list[dict[str, object]], dict[str, object] | None]:
        runs = self.runs(owner, agent_id)
        if runs is None:
            raise LookupError("Agent introuvable.")
        candidates: list[dict[str, object]] = []
        ranked: list[tuple[tuple[int, float, float, int, int], dict[str, object]]] = []
        for index, run in enumerate(runs):
            run_id = run["run_id"]
            if re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None:
                continue
            try:
                count = self.validated(run)
                if count:
                    self.verify_runtime(run_id)
            except RequestConflict:
                continue
            records = {
                row["unit"]: row for row in list_checkpoint_evaluations(self.path, run_id=run_id)
            }
            for unit in range(run["base"] + count, run["base"], -1):
                directory = self.root / run_id / "recovery" / "units" / f"unit-{unit}"
                digest = checkpoint_catalog_digest(directory, unit)
                if digest is None:
                    continue
                candidate = dict(run_id=run_id, unit=unit, sha256=digest, date=run["budget_day"])
                candidates.append(candidate)
                record = records.get(unit)
                if record is None or record.get("checkpoint_sha256") != digest:
                    continue
                key = ranking_key(record)
                if key is not None:
                    ranked.append(((*key, -index), candidate))
        default = (
            max(ranked, key=lambda item: item[0])[1] if ranked else next(iter(candidates), None)
        )
        return candidates, dict(default, ranked=bool(ranked)) if default else None

    def verify_runtime(self, run_id: str) -> None:
        provenance = self.requests.runtime_provenance(run_id)
        if provenance is None or provenance.get("lineage_verified") is not True:
            raise RequestConflict("Provenance du checkpoint non vérifiée.")
        files = provenance.get("files")
        repository = Path(__file__).resolve().parents[3]
        inference_globs = (
            "src/dinorl_engine/core/*.py",
            "src/dinorl_engine/rl/policies/*.py",
            "src/dinorl_engine/rl/env/canonical.py",
            "src/dinorl_engine/rl/env/observation.py",
            "fixtures/maps/arena_mvp_v1.json",
        )
        if not isinstance(files, dict) or any(
            files.get(path.relative_to(repository).as_posix())
            != hashlib.sha256(path.read_bytes()).hexdigest()
            for pattern in inference_globs
            for path in repository.glob(pattern)
        ):
            raise RequestConflict(
                "Le moteur ou le format d’observation du checkpoint est incompatible."
            )

    def verify(
        self, owner: str, agent_id: str, run_id: str, unit: int, digest: str
    ) -> tuple[Path, int]:
        if (
            re.fullmatch(r"run-[0-9a-f]{32}", run_id) is None
            or unit <= 0
            or re.fullmatch(r"[a-f0-9]{64}", digest) is None
        ):
            raise RequestConflict("Identité du checkpoint invalide.")
        runs = self.runs(owner, agent_id)
        run = next((row for row in runs or [] if row["run_id"] == run_id), None)
        if run is None or not run["base"] < unit <= run["base"] + self.validated(run):
            raise RequestConflict("Checkpoint indisponible pour cet agent.")
        self.verify_runtime(run_id)
        recovery = self.root / run_id / "recovery"
        if not (recovery / "units").is_dir():
            raise RequestConflict("Checkpoint indisponible.")
        bridge = PPORecoveryBridge(
            self.root / run_id,
            run_id=run_id,
            units=run["units"],
            base_unit=run["base"],
            metadata=player_metadata(
                self.config,
                seed=run["seed"],
                player_config=load_player_config(
                    run["player_config_json"], run["player_config_sha256"]
                ),
                config_sha256=run["config_sha256"],
            ),
        )
        directory = bridge.units_path / f"unit-{unit}"
        record = bridge.recovery._read_record(directory)
        if (
            record is None
            or record.sequence != unit
            or record.state.get("run_id") != run_id
            or record.state.get("metadata") != bridge.metadata
            or not self.requests.checkpoint_runtime_matches(run_id, record.state)
            or record.files.get("model.zip") != digest
            or not bridge.ledger.has_debit(run_id=run_id, unit_id=f"unit-{unit}")
        ):
            raise RequestConflict("Intégrité du checkpoint non vérifiée.")
        return directory / "model.zip", cast(int, run["seed"])

    def submit(self, owner: str, agent_id: str, run_id: str, unit: int, digest: str) -> str:
        if self.runs(owner, agent_id) is None:
            raise LookupError("Agent introuvable.")
        with sqlite3.connect(self.path) as db:
            existing = self.existing(db, owner, agent_id, run_id, unit, digest)
        if existing and existing[1] != "failed":
            return str(existing[0])
        self.verify(owner, agent_id, run_id, unit, digest)
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = self.existing(db, owner, agent_id, run_id, unit, digest)
            if existing is not None:
                db.execute(
                    "UPDATE pvp_publications SET status='pending',attempts=0 "
                    "WHERE id=? AND status='failed'",
                    (existing[0],),
                )
                return str(existing[0])
            publication = "snapshot-" + uuid.uuid4().hex
            db.execute(
                "INSERT INTO pvp_publications "
                "(id,owner,agent_id,run_id,unit,checkpoint_sha256,status)"
                " VALUES (?,?,?,?,?,?,'pending')",
                (publication, owner, agent_id, run_id, unit, digest),
            )
        return publication

    @staticmethod
    def existing(
        db: sqlite3.Connection, owner: str, agent_id: str, run_id: str, unit: int, digest: str
    ) -> tuple[object, ...] | None:
        return cast(
            tuple[object, ...] | None,
            db.execute(
                "SELECT id,status FROM pvp_publications "
                "WHERE owner=? AND agent_id=? AND run_id=? AND unit=? AND checkpoint_sha256=? "
                "ORDER BY (status='published') DESC, rowid LIMIT 1",
                (owner, agent_id, run_id, unit, digest),
            ).fetchone(),
        )

    def process(self) -> str | None:
        import torch
        from safetensors.torch import load

        from dinorl_engine.rl.training.unit import load_maskable_ppo

        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT * FROM pvp_publications WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        try:
            path, seed = self.verify(
                row["owner"], row["agent_id"], row["run_id"], row["unit"], row["checkpoint_sha256"]
            )
            from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv

            environment = DinoRLSingleAgentEnv(seed=seed)
            try:
                policy = load_maskable_ppo(path, environment)
                if not isinstance(
                    policy.policy.features_extractor, DinoRLCompactMLPV2FeaturesExtractor
                ):
                    raise ValueError("Unsupported PvP architecture")
                weights = _policy_weights(policy)
            finally:
                environment.close()
            digest = hashlib.sha256(weights).hexdigest()
            destination = weights_path(self.root, row["id"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                stored = destination.read_bytes()
                old_tensors, new_tensors = load(stored), load(weights)
                if old_tensors.keys() != new_tensors.keys() or any(
                    not torch.equal(tensor, new_tensors[name])
                    for name, tensor in old_tensors.items()
                ):
                    raise ValueError("PvP export differs from staged checkpoint")
                digest = hashlib.sha256(stored).hexdigest()
                check_environment, _ = load_weights(destination, digest, seed)
                check_environment.close()
            else:
                with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
                    staged = Path(temporary) / destination.name
                    staged.write_bytes(weights)
                    check_environment, _ = load_weights(staged, digest, seed)
                    check_environment.close()
                    staged.replace(destination)
            with sqlite3.connect(self.path) as db:
                db.execute(
                    "UPDATE pvp_publications "
                    "SET status='published',weights_sha256=?,contract_sha256=? "
                    "WHERE id=?",
                    (digest, contract_digest(), row["id"]),
                )
        except Exception as error:
            LOGGER.warning("PvP export %s failed (%s)", row["id"], type(error).__name__)
            status = "pending" if isinstance(error, OSError) and row["attempts"] < 2 else "failed"
            with sqlite3.connect(self.path) as db:
                db.execute(
                    "UPDATE pvp_publications SET status=?,attempts=attempts+1 WHERE id=?",
                    (status, row["id"]),
                )
        return cast(str, row["id"])

    def import_legacy(self) -> str | None:
        from dinorl_engine.standalone.private_matches import load_owned_snapshot

        with sqlite3.connect(self.path) as db:
            row = db.execute(
                "SELECT s.snapshot_id,s.owner,r.agent_id,s.run_id,s.unit,e.checkpoint_sha256,"
                "s.evaluation_sha256,r.seed,s.created_at "
                "FROM player_snapshot_requests s "
                "JOIN player_training_requests r ON r.run_id=s.run_id AND r.owner=s.owner "
                "JOIN player_agents a ON a.id=r.agent_id AND a.owner=s.owner "
                "JOIN player_publication_evaluations e ON e.run_id=s.run_id AND e.unit=s.unit "
                "AND e.owner=s.owner AND e.status='completed' "
                "WHERE s.status='completed' "
                "AND NOT EXISTS (SELECT 1 FROM pvp_publications WHERE id=s.snapshot_id) "
                "AND NOT EXISTS (SELECT 1 FROM pvp_legacy_rejected WHERE id=s.snapshot_id) "
                "ORDER BY s.rowid LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        identity, owner, agent, run, unit, checkpoint, evidence, seed, created = row
        try:
            from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv

            environment, _, manifest, _ = load_owned_snapshot(
                self.root,
                snapshot_id=identity,
                owner=owner,
                run_id=run,
                unit=unit,
                checkpoint_sha256=checkpoint,
                evaluation_sha256=evidence,
                seed=seed,
            )
            cast(DinoRLSingleAgentEnv, environment).close()
            digest = cast(dict[str, str], manifest["files"])["weights.safetensors"]
        except Exception as error:
            LOGGER.warning("Legacy PvP snapshot %s rejected (%s)", identity, type(error).__name__)
            with sqlite3.connect(self.path) as db:
                db.execute("INSERT OR IGNORE INTO pvp_legacy_rejected VALUES (?)", (identity,))
            return str(identity)
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT OR IGNORE INTO pvp_publications "
                "(id,owner,agent_id,run_id,unit,checkpoint_sha256,status,weights_sha256,"
                "legacy_evaluation_sha256,contract_sha256,created_at) "
                "VALUES (?,?,?,?,?,?,'published',?,?,?,?)",
                (
                    identity,
                    owner,
                    agent,
                    run,
                    unit,
                    checkpoint,
                    digest,
                    evidence,
                    contract_digest(),
                    created,
                ),
            )
        return str(identity)


def weights_path(root: Path, publication: str) -> Path:
    if re.fullmatch(r"snapshot-[0-9a-f]{32}", publication) is None:
        raise ValueError("Invalid publication identity")
    return root / "pvp-publications" / f"{publication}.safetensors"


def contract_digest() -> str:
    content = json.dumps(runtime_contract_hashes(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def load_weights(
    path: Path, digest: str, seed: int
) -> tuple["DinoRLSingleAgentEnv", "MaskablePPO"]:
    from safetensors.torch import load

    from dinorl_engine.rl.env.single_agent import DinoRLSingleAgentEnv
    from dinorl_engine.rl.training.unit import create_maskable_ppo

    weights = path.read_bytes()
    if hashlib.sha256(weights).hexdigest() != digest:
        raise ValueError("PvP weights failed integrity verification")
    environment = DinoRLSingleAgentEnv(seed=seed)
    try:
        model = create_maskable_ppo(
            environment, seed=seed, architecture=LocalMLPV2Architecture.COMPACT
        )
        model.policy.load_state_dict(load(weights), strict=True)
    except Exception:
        environment.close()
        raise
    return environment, model
