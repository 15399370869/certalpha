"""Compare-and-swap publication of verified replay evidence ledgers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .replay_package import (ReplayPackageError, inspect_zip_content_tree,
                             sha256_file, verify_package)
from .run_identity import canonical_json_sha256, validate_run_identity


class ReplayPublicationError(ValueError):
    pass


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _render_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n").encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayPublicationError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayPublicationError(f"JSON root must be an object: {path}")
    return value


@dataclass(frozen=True)
class ReturnAttestation:
    schema: str
    fold: int
    protocol_sha256: str
    protocol_short_id: str
    directory_id: str
    run_id: str
    legacy_trial_id: str
    package_zip_sha256: str
    package_content_tree_sha256: str
    package_manifest_sha256: str
    source_snapshot_sha256: str
    source_snapshot_bytes: int
    source_snapshot_content_tree_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attest_return_package(
    zip_path: Path, manifest_path: Path, *,
    expected_zip_sha256: str | None = None,
    staging_parent: Path | None = None,
) -> ReturnAttestation:
    """Fully verify a v7 return and bind its nested source snapshot."""
    manifest_path = Path(manifest_path)
    try:
        manifest_raw = manifest_path.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayPublicationError(f"cannot parse manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ReplayPublicationError("manifest root must be an object")
    if manifest.get("schema") != "replay-package-manifest-v2":
        raise ReplayPublicationError("publication accepts only replay-package-manifest-v2")
    required_meta = ("protocol_sha256", "protocol_short_id", "directory_id",
                     "run_id", "legacy_trial_id", "fold")
    missing = [x for x in required_meta if x not in manifest]
    if missing:
        raise ReplayPublicationError(f"manifest identity fields missing: {missing}")
    try:
        fold = int(manifest["fold"])
    except (TypeError, ValueError) as exc:
        raise ReplayPublicationError("manifest fold must be an integer") from exc
    if fold not in (1, 2, 3):
        raise ReplayPublicationError("manifest fold must be 1, 2, or 3")

    parent = Path(staging_parent) if staging_parent else Path(zip_path).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".replay-attest-", dir=parent) as temp:
        stage = Path(temp)
        report = verify_package(
            Path(zip_path), manifest,
            expected_zip_sha256=expected_zip_sha256,
            extract_to=stage,
        )
        mandatory = {
            "protocol_manifest.json", "nested_score_once.jsonl", "environment.json",
            "batch_data_manifest.json", "source_snapshot.zip", "launch_receipt.json",
            f"fold{fold}/outer_result.json",
            f"fold{fold}/fold_summary.json",
            f"fold{fold}/.score_lock",
        }
        members = {x.rel for x in report.files}
        absent = sorted(mandatory - members)
        if absent:
            raise ReplayPublicationError(f"v7 return evidence missing: {absent}")
        protocol = _read_json(stage / "protocol_manifest.json")
        protocol_sha = canonical_json_sha256(protocol)
        if protocol_sha != manifest["protocol_sha256"]:
            raise ReplayPublicationError("manifest protocol digest mismatch")
        if (manifest["protocol_short_id"] != protocol_sha[:12]
                or manifest["directory_id"] != protocol_sha[:12]):
            raise ReplayPublicationError("v7 directory/protocol short id mismatch")
        outer = _read_json(stage / f"fold{fold}/outer_result.json")
        summary = _read_json(stage / f"fold{fold}/fold_summary.json")
        if outer.get("nested_k") != fold or outer.get("score_once") is not True:
            raise ReplayPublicationError("outer result fold/score-once markers are invalid")
        if summary.get("nested_k") != fold or summary.get("batch_hash") != protocol_sha:
            raise ReplayPublicationError("fold summary does not bind protocol/fold")
        identity = _read_json(stage / "launch_receipt.json")
        identity = identity.get("identity", identity)
        try:
            validate_run_identity(identity)
        except ValueError as exc:
            raise ReplayPublicationError(f"invalid launch identity: {exc}") from exc
        for key in ("protocol_sha256", "protocol_short_id", "directory_id",
                    "run_id", "legacy_trial_id"):
            if identity.get(key) != manifest.get(key):
                raise ReplayPublicationError(f"launch receipt/manifest mismatch: {key}")

        snapshot = stage / "source_snapshot.zip"
        records, snapshot_tree = inspect_zip_content_tree(snapshot)
        snapshot_files = {x.rel: x for x in records}
        code = protocol.get("code") or {}
        if not isinstance(code, Mapping) or not code:
            raise ReplayPublicationError("protocol code manifest missing/empty")
        for rel, digest in code.items():
            rec = snapshot_files.get(str(rel))
            if rec is None or rec.sha256 != digest:
                raise ReplayPublicationError(f"source snapshot does not bind protocol code: {rel}")
        return ReturnAttestation(
            schema="replay-return-attestation-v1",
            fold=fold,
            protocol_sha256=protocol_sha,
            protocol_short_id=str(manifest["protocol_short_id"]),
            directory_id=str(manifest["directory_id"]),
            run_id=str(manifest["run_id"]),
            legacy_trial_id=str(manifest["legacy_trial_id"]),
            package_zip_sha256=report.zip_sha256,
            package_content_tree_sha256=report.content_tree_sha256,
            package_manifest_sha256=_sha_bytes(manifest_raw),
            source_snapshot_sha256=sha256_file(snapshot),
            source_snapshot_bytes=snapshot.stat().st_size,
            source_snapshot_content_tree_sha256=snapshot_tree,
        )


def _plan_hash(plan: Mapping[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    return _sha_bytes(_canonical_bytes(body))


def verify_publication_plan(plan: Mapping[str, Any]) -> None:
    if plan.get("schema") != "snapshot-ledger-publication-plan-v1":
        raise ReplayPublicationError("unsupported publication plan schema")
    if plan.get("action") not in {"ADD", "NOOP"}:
        raise ReplayPublicationError("invalid publication action")
    if plan.get("plan_sha256") != _plan_hash(plan):
        raise ReplayPublicationError("publication plan hash mismatch")
    candidate = plan.get("candidate_ledger")
    if not isinstance(candidate, dict):
        raise ReplayPublicationError("candidate_ledger must be an object")
    if plan.get("candidate_semantic_sha256") != _sha_bytes(_canonical_bytes(candidate)):
        raise ReplayPublicationError("candidate ledger semantic hash mismatch")
    if plan.get("candidate_file_sha256") != _sha_bytes(_render_json(candidate)):
        raise ReplayPublicationError("candidate ledger file hash mismatch")


def plan_snapshot_ledger_update(
    batch_directory: Path, attestation: ReturnAttestation
) -> dict[str, Any]:
    batch = Path(batch_directory).resolve()
    if batch.name != attestation.directory_id:
        raise ReplayPublicationError("attestation directory id does not match batch directory")
    protocol = _read_json(batch / "protocol_manifest.json")
    if canonical_json_sha256(protocol) != attestation.protocol_sha256:
        raise ReplayPublicationError("attestation protocol does not match canonical batch")
    ledger_path = batch / "snapshot_sha_ledger.json"
    ledger = _read_json(ledger_path) if ledger_path.is_file() else {}
    if ledger_path.is_symlink():
        raise ReplayPublicationError("snapshot ledger may not be a symlink")
    expected_sha = sha256_file(ledger_path) if ledger_path.is_file() else None
    key = f"fold{attestation.fold}"
    existing_fold_entries = {
        name: value for name, value in ledger.items()
        if name.startswith("fold") and isinstance(value, dict)
    }
    legacy = [name for name, value in existing_fold_entries.items()
              if not value.get("content_tree_sha256")
              or value.get("content_tree_algorithm") != "records-json-v1"]
    if legacy:
        raise ReplayPublicationError(
            f"legacy snapshot ledger requires whole-ledger migration before publication: {legacy}")
    prior_trees = {str(value["content_tree_sha256"])
                   for name, value in existing_fold_entries.items() if name != key}
    if prior_trees and prior_trees != {attestation.source_snapshot_content_tree_sha256}:
        raise ReplayPublicationError("verified source snapshot differs from prior v2 folds")
    entry = {
        "sha256": attestation.source_snapshot_sha256,
        "bytes": attestation.source_snapshot_bytes,
        "zip_sha256": attestation.package_zip_sha256,
        "content_tree_sha256": attestation.source_snapshot_content_tree_sha256,
        "content_tree_algorithm": "records-json-v1",
        "package_content_tree_sha256": attestation.package_content_tree_sha256,
        "manifest_sha256": attestation.package_manifest_sha256,
        "run_id": attestation.run_id,
        "source": "verified-return-v7",
    }
    existing = ledger.get(key)
    if existing is not None:
        if not isinstance(existing, dict):
            raise ReplayPublicationError(f"existing {key} snapshot entry is not an object")
        overlap = {k: existing.get(k) for k in entry if k in existing}
        expected_overlap = {k: entry[k] for k in overlap}
        if overlap != expected_overlap:
            raise ReplayPublicationError(f"existing {key} snapshot entry conflicts with attestation")
        action = "NOOP"
        candidate = ledger
    else:
        action = "ADD"
        candidate = {**ledger, key: entry}
    plan: dict[str, Any] = {
        "schema": "snapshot-ledger-publication-plan-v1",
        "action": action,
        "directory_id": attestation.directory_id,
        "protocol_sha256": attestation.protocol_sha256,
        "fold": attestation.fold,
        "target": "snapshot_sha_ledger.json",
        "expected_file_sha256": expected_sha,
        "candidate_file_sha256": _sha_bytes(_render_json(candidate)),
        "candidate_semantic_sha256": _sha_bytes(_canonical_bytes(candidate)),
        "candidate_ledger": candidate,
        "attestation": attestation.to_dict(),
    }
    plan["plan_sha256"] = _plan_hash(plan)
    verify_publication_plan(plan)
    return plan


def apply_snapshot_ledger_plan(
    batch_directory: Path, plan: Mapping[str, Any], attestation: ReturnAttestation
) -> str:
    """Apply an authenticated plan under an exclusive lock and fresh CAS check."""
    verify_publication_plan(plan)
    batch = Path(batch_directory).resolve()
    ledger_path = batch / "snapshot_sha_ledger.json"
    lock_path = batch / ".snapshot_sha_ledger.update.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ReplayPublicationError(f"publication lock already exists: {lock_path}") from exc
    tmp: Path | None = None
    try:
        with os.fdopen(lock_fd, "w", encoding="utf-8") as lock:
            lock.write(str(plan["plan_sha256"]) + "\n")
            lock.flush()
            os.fsync(lock.fileno())
        fresh = plan_snapshot_ledger_update(batch, attestation)
        if dict(plan) != fresh:
            raise ReplayPublicationError("publication plan is stale or does not match verified return")
        if plan["action"] == "NOOP":
            return "NOOP"
        payload = _render_json(plan["candidate_ledger"])
        tmp = ledger_path.with_name(f".{ledger_path.name}.tmp-{uuid.uuid4().hex}")
        with tmp.open("xb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if _sha_bytes(payload) != plan["candidate_file_sha256"]:
            raise ReplayPublicationError("candidate bytes changed before publication")
        os.replace(tmp, ledger_path)
        try:
            dir_fd = os.open(batch, os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            except OSError:
                pass
            finally:
                os.close(dir_fd)
        if sha256_file(ledger_path) != plan["candidate_file_sha256"]:
            raise ReplayPublicationError("published ledger hash verification failed")
        return "APPLIED"
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)
