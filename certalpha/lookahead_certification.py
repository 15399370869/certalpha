"""Fail-closed admission for project/model/data no-lookahead claims."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "profiles/pku_certalpha/lookahead_certification_policy_v1.json"


class LookaheadCertificationError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LookaheadCertificationError(f"invalid JSON object: {path}")
    return value


def verify_inventory(path: str | Path) -> dict[str, Any]:
    inventory = _read(Path(path))
    cited = inventory.get("inventory_sha256")
    body = {k: v for k, v in inventory.items() if k != "inventory_sha256"}
    calculated = hashlib.sha256(json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    if cited != calculated:
        raise LookaheadCertificationError("project inventory self-hash mismatch")
    if inventory.get("schema") != "certalpha.project-lookahead-certification-inventory/v1":
        raise LookaheadCertificationError("unsupported project inventory schema")
    return inventory


def admission(path: str | Path, policy_path: str | Path = POLICY) -> dict[str, Any]:
    inventory = verify_inventory(path)
    policy = _read(Path(policy_path))
    reasons: list[str] = []
    by_chain = {row.get("chain"): row for row in inventory.get("model_chains", [])}
    for chain in policy.get("required_model_chains", []):
        row = by_chain.get(chain)
        if row is None:
            reasons.append(f"model chain missing: {chain}")
        elif row.get("status") != "CERTIFIED":
            reasons.append(f"model chain not certified: {chain} ({row.get('status')})")
    datasets = inventory.get("datasets", [])
    if not datasets:
        reasons.append("no data versions enumerated")
    for row in datasets:
        name = row.get("manifest", "<unknown>")
        if row.get("content_integrity") != "MATCH":
            reasons.append(f"data bytes not verified: {name}")
        if row.get("vintage_certification") != "CERTIFIED":
            reasons.append(f"historical vintage not certified: {name}")
        if row.get("no_lookahead_certified") is not True:
            reasons.append(f"data lookahead status not certified: {name}")
    if inventory.get("missing_manifests"):
        reasons.append("some data directories lack manifests")
    if inventory.get("scope", {}).get("outside_scope"):
        reasons.append("inventory retains unclosed outside-scope inputs")
    if inventory.get("status") != "CERTIFIED" or inventory.get(
            "all_project_no_lookahead_certified") is not True:
        reasons.append("inventory does not assert project certification")
    return {
        "schema": "certalpha.lookahead-certification-admission/v1",
        "policy_id": policy.get("policy_id"),
        "inventory_sha256": inventory["inventory_sha256"],
        "status": "CERTIFIED" if not reasons else "BLOCKED",
        "authorized_claim": not reasons,
        "reasons": reasons,
        "claim_boundary": policy.get("claim_boundary"),
    }


def require_certified(path: str | Path, *, model_chain: str | None = None) -> dict[str, Any]:
    result = admission(path)
    if not result["authorized_claim"]:
        raise LookaheadCertificationError(
            "NO_LOOKAHEAD_CLAIM_BLOCKED: " + "; ".join(result["reasons"][:8]))
    if model_chain:
        inventory = verify_inventory(path)
        row = next((x for x in inventory["model_chains"] if x["chain"] == model_chain), None)
        if row is None or row.get("status") != "CERTIFIED":
            raise LookaheadCertificationError(f"model chain not certified: {model_chain}")
    return result
