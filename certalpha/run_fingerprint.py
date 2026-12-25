"""Cryptographic run identity for code, data and research protocol.

This module deliberately does not trust a digest stored in a project manifest.
Code and data roots are rebuilt from the bytes currently on disk.  The protocol
root is rebuilt from a strict canonical JSON representation.  A run root binds
all three roots, so changing any one of them creates a different experiment.

The certificate is an unsigned integrity certificate, not an authenticity
signature.  Publish/store its certificate_sha256 independently if replacement
of both the files and the certificate is in scope for the threat model.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import stat
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evidence_integrity import (
    IntegrityManifestError,
    build_manifest,
    verify_manifest,
)

SCHEMA = "certalpha-run-fingerprint-v1"
CANONICAL_SCHEMA = "certalpha-canonical-json-v1"
DOMAIN_FILESET = b"certalpha/fileset/v1\x00"
DOMAIN_PROTOCOL = b"certalpha/protocol/v1\x00"
DOMAIN_RUN = b"certalpha/run/v1\x00"
DOMAIN_CERTIFICATE = b"certalpha/certificate/v1\x00"


class FingerprintError(ValueError):
    """Fingerprint input or certificate is invalid."""


def _normalize(value: Any, path: str = "$") -> Any:
    """Convert supported values to deterministic JSON values, failing closed."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize(dataclasses.asdict(value), path)
    if isinstance(value, Enum):
        return _normalize(value.value, path)
    if isinstance(value, Path):
        # Protocols must be portable.  Absolute machine paths are runtime
        # locations, not research semantics, and must be supplied separately.
        if value.is_absolute():
            raise FingerprintError(f"absolute path is not portable at {path}")
        return value.as_posix()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FingerprintError(f"non-finite float is forbidden at {path}")
        # JSON's -0.0 and 0.0 are semantically the same for protocol controls.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise FingerprintError(f"mapping key is not a string at {path}")
            if key in out:
                raise FingerprintError(f"duplicate mapping key at {path}.{key}")
            out[key] = _normalize(item, f"{path}.{key}")
        return {key: out[key] for key in sorted(out)}
    if isinstance(value, (list, tuple)):
        return [_normalize(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, (set, frozenset)):
        items = [_normalize(item, f"{path}[]") for item in value]
        return sorted(items, key=lambda item: canonical_json_bytes(item))
    raise FingerprintError(f"unsupported protocol value {type(value).__name__} at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    """RFC-8259-compatible deterministic UTF-8 representation."""
    normalized = _normalize(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _domain_hash(domain: bytes, value: Any) -> str:
    return hashlib.sha256(domain + canonical_json_bytes(value)).hexdigest()


def _section_root(section: str, section_manifest: Mapping[str, Any]) -> str:
    payload = {
        "canonical_schema": CANONICAL_SCHEMA,
        "section": section,
        "directory_link_policy": section_manifest.get("directory_link_policy", "forbid"),
        "scopes": section_manifest["scopes"],
        "files": section_manifest["files"],
    }
    return _domain_hash(DOMAIN_FILESET, payload)


def _existing_patterns(root: Path, candidates: Sequence[str]) -> list[str]:
    patterns: list[str] = []
    for pattern in candidates:
        if any(item.is_file() for item in root.glob(pattern)):
            patterns.append(pattern)
    return patterns


def default_code_scopes(repo_root: str | os.PathLike[str]) -> list[str]:
    """Runtime code/config surface; generated artifacts and caches are excluded."""
    root = Path(repo_root)
    patterns = _existing_patterns(root, (
        "certalpha/**/*.py",
        "scripts/*.py",
        "tests/**/*.py",
        "streamlit_app.py",
        "webapp-ui/src/**/*.ts",
        "webapp-ui/src/**/*.tsx",
        "webapp-ui/src/**/*.js",
        "webapp-ui/src/**/*.jsx",
        "webapp-ui/src/**/*.css",
        "pyproject.toml",
        "requirements.lock",
        "uv.lock",
        "profiles/**/*.json",
        "docs/pit_field_contract_v1.json",
    ))
    if not patterns:
        raise FingerprintError("default code scope contains no files")
    return patterns


def default_data_scopes(data_root: str | os.PathLike[str]) -> list[str]:
    """All recognized source-data bytes below a dedicated data root."""
    root = Path(data_root)
    candidates = (
        "**/*.parquet", "**/*.csv", "**/*.feather", "**/*.arrow",
        "**/*.json", "**/*.xls", "**/*.xlsx",
    )
    patterns = _existing_patterns(root, candidates)
    if not patterns:
        raise FingerprintError("default data scope contains no recognized files")
    return patterns


def build_fileset_fingerprint(
    root: str | os.PathLike[str], *, section: str, scopes: Sequence[str],
    follow_directory_links: bool = False,
) -> dict[str, Any]:
    """Hash real file bytes in explicit scopes and return a portable file list."""
    if section not in {"code", "data", "config", "artifact"}:
        raise FingerprintError(f"unsupported file section: {section}")
    if follow_directory_links:
        value = _build_following_directory_links(root, scopes)
    else:
        manifest = build_manifest(root, {section: list(scopes)})
        value = manifest["sections"][section]
        value["directory_link_policy"] = "forbid"
    return {
        "section": section,
        "root_sha256": _section_root(section, value),
        "n_files": len(value["files"]),
        "n_bytes": sum(item["size_bytes"] for item in value["files"]),
        "directory_link_policy": value["directory_link_policy"],
        "scopes": value["scopes"],
        "files": value["files"],
    }


def build_protocol_fingerprint(protocol: Any) -> dict[str, Any]:
    payload = _normalize(protocol)
    return {
        "canonical_schema": CANONICAL_SCHEMA,
        "root_sha256": _domain_hash(DOMAIN_PROTOCOL, payload),
        "payload": payload,
    }


def protocol_payload_from_config(cfg: Any, *, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Capture every dataclass field except the machine-local output directory."""
    if not dataclasses.is_dataclass(cfg):
        raise FingerprintError("cfg must be a dataclass instance")
    values = dataclasses.asdict(cfg)
    values.pop("workdir", None)
    payload: dict[str, Any] = {
        "schema": "certalpha-research-protocol-v1",
        "config_class": type(cfg).__name__,
        "config": values,
    }
    if extra:
        payload["execution"] = dict(extra)
    return _normalize(payload)


def _run_root(code_root: str, data_root: str, protocol_root: str) -> str:
    return _domain_hash(DOMAIN_RUN, {
        "schema": SCHEMA,
        "code_root_sha256": code_root,
        "data_root_sha256": data_root,
        "protocol_root_sha256": protocol_root,
    })


def _certificate_hash(certificate: Mapping[str, Any]) -> str:
    unsigned = dict(certificate)
    unsigned.pop("certificate_sha256", None)
    return _domain_hash(DOMAIN_CERTIFICATE, unsigned)


def build_run_certificate(
    repo_root: str | os.PathLike[str],
    data_root: str | os.PathLike[str],
    protocol: Any,
    *,
    code_scopes: Sequence[str] | None = None,
    data_scopes: Sequence[str] | None = None,
    follow_data_directory_links: bool = False,
) -> dict[str, Any]:
    """Build a certificate from current bytes; no stored source digest is trusted."""
    code_scopes = list(code_scopes or default_code_scopes(repo_root))
    data_scopes = list(data_scopes or default_data_scopes(data_root))
    code = build_fileset_fingerprint(repo_root, section="code", scopes=code_scopes)
    data = build_fileset_fingerprint(
        data_root,
        section="data",
        scopes=data_scopes,
        follow_directory_links=follow_data_directory_links,
    )
    proto = build_protocol_fingerprint(protocol)
    certificate: dict[str, Any] = {
        "schema": SCHEMA,
        "algorithm": "sha256",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "roots_are_portable": True,
        "code": code,
        "data": data,
        "protocol": proto,
        "run_root_sha256": _run_root(
            code["root_sha256"], data["root_sha256"], proto["root_sha256"]),
    }
    certificate["certificate_sha256"] = _certificate_hash(certificate)
    return certificate


def _as_integrity_manifest(certificate: Mapping[str, Any], section: str) -> dict[str, Any]:
    value = certificate[section]
    return {
        "schema": "certalpha-evidence-integrity-v1",
        "algorithm": "sha256",
        "sections": {section: {"scopes": value["scopes"], "files": value["files"]}},
        "n_files": value["n_files"],
    }


def _stable_digest_following(path: Path, relative: str) -> dict[str, Any]:
    """Hash a regular target while allowing junctions in parent directories."""
    if path.is_symlink():
        raise FingerprintError(f"file symlink is forbidden: {relative}")
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise FingerprintError(f"not a regular file: {relative}")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
            raise FingerprintError(f"file replaced while opening: {relative}")
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
        after = os.fstat(stream.fileno())
    current = path.stat()
    identities = {(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
                  for s in (before, opened, after, current)}
    if len(identities) != 1 or count != before.st_size:
        raise FingerprintError(f"file changed while hashing: {relative}")
    return {"path": relative, "size_bytes": count, "sha256": digest.hexdigest()}


def _discover_following(root: str | os.PathLike[str], scopes: Sequence[str]) -> list[tuple[str, Path]]:
    base = Path(os.path.abspath(root))
    if not base.is_dir() or base.is_symlink():
        raise FingerprintError("data root must be a real directory")
    found: dict[str, Path] = {}
    for pattern in scopes:
        if not isinstance(pattern, str) or not pattern or ".." in pattern.replace("\\", "/").split("/"):
            raise FingerprintError("invalid data scope")
        matched = False
        for path in base.glob(pattern):
            if path.is_file():
                relative = path.relative_to(base).as_posix()
                if relative.casefold() in (key.casefold() for key in found) and relative not in found:
                    raise FingerprintError("case-insensitive data path collision")
                found[relative] = path
                matched = True
        if not matched:
            raise FingerprintError(f"data scope matches no regular files: {pattern}")
    return sorted(found.items())


def _build_following_directory_links(
    root: str | os.PathLike[str], scopes: Sequence[str]
) -> dict[str, Any]:
    pairs = _discover_following(root, scopes)
    return {
        "directory_link_policy": "follow-content",
        "scopes": list(scopes),
        "files": [_stable_digest_following(path, relative) for relative, path in pairs],
    }


def _verify_following(root: str | os.PathLike[str], frozen: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"passed": False, "errors": [], "checked_files": 0,
                              "expected_files": frozen.get("n_files", 0)}
    try:
        actual_pairs = dict(_discover_following(root, frozen["scopes"]))
        expected = {item["path"]: item for item in frozen["files"]}
        for relative in sorted(set(expected) - set(actual_pairs)):
            result["errors"].append({"kind": "missing", "section": "data", "path": relative})
        for relative in sorted(set(actual_pairs) - set(expected)):
            result["errors"].append({"kind": "unexpected", "section": "data", "path": relative})
        for relative in sorted(set(expected) & set(actual_pairs)):
            actual = _stable_digest_following(actual_pairs[relative], relative)
            result["checked_files"] += 1
            if actual != expected[relative]:
                result["errors"].append({"kind": "modified", "section": "data",
                                         "path": relative, "expected": expected[relative],
                                         "actual": actual})
        result["passed"] = (not result["errors"] and
                            result["checked_files"] == result["expected_files"])
    except (FingerprintError, OSError, KeyError, TypeError, ValueError) as exc:
        result["errors"].append({"kind": "invalid_or_unreadable",
                                 "message": str(exc) if isinstance(exc, FingerprintError)
                                 else type(exc).__name__})
    return result


def verify_run_certificate(
    repo_root: str | os.PathLike[str],
    data_root: str | os.PathLike[str],
    certificate: Any,
    *,
    current_protocol: Any | None = None,
) -> dict[str, Any]:
    """Recompute bytes and protocol; never refresh or repair expected values."""
    result: dict[str, Any] = {"passed": False, "errors": [], "checks": {}}
    try:
        required = {
            "schema", "algorithm", "created_at_utc", "roots_are_portable",
            "code", "data", "protocol", "run_root_sha256", "certificate_sha256",
        }
        if not isinstance(certificate, dict) or set(certificate) != required:
            raise FingerprintError("unexpected or missing certificate fields")
        if certificate["schema"] != SCHEMA or certificate["algorithm"] != "sha256":
            raise FingerprintError("unsupported certificate schema or algorithm")

        expected_cert_hash = _certificate_hash(certificate)
        if certificate["certificate_sha256"] != expected_cert_hash:
            result["errors"].append({"kind": "certificate_tampered"})

        for section, root in (("code", repo_root), ("data", data_root)):
            policy = certificate[section].get("directory_link_policy", "forbid")
            if section == "data" and policy == "follow-content":
                check = _verify_following(root, certificate[section])
            elif policy == "forbid":
                check = verify_manifest(root, _as_integrity_manifest(certificate, section))
            else:
                raise FingerprintError(f"unsupported directory link policy: {policy}")
            result["checks"][section] = check
            if not check["passed"]:
                result["errors"].append({"kind": f"{section}_mismatch", "details": check["errors"]})
            actual_root = _section_root(section, {
                "directory_link_policy": policy,
                "scopes": certificate[section]["scopes"],
                "files": certificate[section]["files"],
            })
            if actual_root != certificate[section]["root_sha256"]:
                result["errors"].append({"kind": f"{section}_root_tampered"})

        frozen_proto = build_protocol_fingerprint(certificate["protocol"]["payload"])
        protocol_ok = frozen_proto["root_sha256"] == certificate["protocol"]["root_sha256"]
        if current_protocol is not None:
            current = build_protocol_fingerprint(current_protocol)
            protocol_ok = protocol_ok and current["root_sha256"] == frozen_proto["root_sha256"]
        result["checks"]["protocol"] = {"passed": protocol_ok}
        if not protocol_ok:
            result["errors"].append({"kind": "protocol_mismatch"})

        expected_run = _run_root(
            certificate["code"]["root_sha256"],
            certificate["data"]["root_sha256"],
            certificate["protocol"]["root_sha256"],
        )
        if expected_run != certificate["run_root_sha256"]:
            result["errors"].append({"kind": "run_root_tampered"})
        result["passed"] = not result["errors"]
    except (FingerprintError, IntegrityManifestError, KeyError, OSError, TypeError, ValueError) as exc:
        message = str(exc) if isinstance(exc, (FingerprintError, IntegrityManifestError)) else type(exc).__name__
        result["errors"].append({"kind": "invalid_or_unreadable", "message": message})
    return result


def summary(certificate: Mapping[str, Any]) -> dict[str, Any]:
    """Small result-safe view; full per-file evidence remains in the certificate."""
    return {
        "schema": certificate["schema"],
        "algorithm": certificate["algorithm"],
        "code": certificate["code"]["root_sha256"],
        "code_files": certificate["code"]["n_files"],
        "data": certificate["data"]["root_sha256"],
        "data_files": certificate["data"]["n_files"],
        "protocol": certificate["protocol"]["root_sha256"],
        "run": certificate["run_root_sha256"],
        "certificate": certificate["certificate_sha256"],
        "real_byte_verified": True,
    }
