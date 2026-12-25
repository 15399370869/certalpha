"""Replay run identity primitives.

The project historically used ``sha256(protocol_hash_text)[:12]`` as a value
called ``batch``.  That value is retained as ``legacy_trial_id`` only.  New
code must keep the protocol digest, directory name, and independently minted
run id in separate fields.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import asdict, dataclass
from typing import Any, Mapping

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{7,63}$")


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def legacy_trial_id(protocol_hash_text: str) -> str:
    """Return the legacy double-hash id; never use it as a protocol digest."""
    return hashlib.sha256(protocol_hash_text.encode("utf-8")).hexdigest()[:12]


def new_run_id() -> str:
    """Mint an id independent of protocol contents and directory layout."""
    return "run-" + secrets.token_hex(12)


@dataclass(frozen=True)
class RunIdentity:
    protocol_sha256: str
    protocol_short_id: str
    run_id: str
    directory_id: str
    legacy_trial_id: str
    schema: str = "replay-run-identity-v1"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def make_run_identity(
    protocol: Mapping[str, Any], *, run_id: str | None = None,
    directory_id: str | None = None,
) -> RunIdentity:
    full = canonical_json_sha256(protocol)
    short = full[:12]
    rid = run_id or new_run_id()
    did = directory_id or short
    obj = RunIdentity(
        protocol_sha256=full,
        protocol_short_id=short,
        run_id=rid,
        directory_id=did,
        legacy_trial_id=legacy_trial_id(full),
    )
    validate_run_identity(obj)
    return obj


def validate_run_identity(value: RunIdentity | Mapping[str, Any]) -> None:
    v = value.to_dict() if isinstance(value, RunIdentity) else dict(value)
    full = str(v.get("protocol_sha256", ""))
    short = str(v.get("protocol_short_id", ""))
    rid = str(v.get("run_id", ""))
    did = str(v.get("directory_id", ""))
    legacy = str(v.get("legacy_trial_id", ""))
    if not _HEX64.fullmatch(full):
        raise ValueError("protocol_sha256 must be 64 lowercase hex characters")
    if short != full[:12]:
        raise ValueError("protocol_short_id must equal protocol_sha256[:12]")
    if legacy != legacy_trial_id(full):
        raise ValueError("legacy_trial_id must equal sha256(protocol hash text)[:12]")
    if not _ID.fullmatch(rid):
        raise ValueError("run_id has an invalid form")
    if not _ID.fullmatch(did):
        raise ValueError("directory_id has an invalid form")
    if rid in {full, short, legacy, did}:
        raise ValueError("run_id must be independent from protocol and directory ids")
