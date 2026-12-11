from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from certalpha.lookahead_certification import (
    LookaheadCertificationError, admission, require_certified, verify_inventory,
)

ROOT = Path(__file__).resolve().parents[1]


def seal(value):
    value["inventory_sha256"] = hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    return value


def inventory(tmp_path, *, status="NOT_CERTIFIED"):
    policy = json.loads((
        ROOT / "profiles/pku_certalpha/lookahead_certification_policy_v1.json"
    ).read_text(encoding="utf-8"))
    value = {"schema": "certalpha.project-lookahead-certification-inventory/v1",
             "status": status, "all_project_no_lookahead_certified": status == "CERTIFIED",
             "scope": {"outside_scope": []}, "missing_manifests": [],
             "model_chains": [{"chain": x, "status": status} for x in policy["required_model_chains"]],
             "datasets": [{"manifest": "d.json", "content_integrity": "MATCH",
                            "vintage_certification": status,
                            "no_lookahead_certified": status == "CERTIFIED"}]}
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(seal(value)), encoding="utf-8")
    return path


@pytest.mark.history
def test_current_inventory_blocks_blanket_claim():
    path = ROOT / "certalpha_runs/project_lookahead_certification_20261023/v6/inventory.json"
    result = admission(path)
    assert result["status"] == "BLOCKED"
    assert not result["authorized_claim"]
    assert any("historical vintage" in x for x in result["reasons"])
    with pytest.raises(LookaheadCertificationError, match="CLAIM_BLOCKED"):
        require_certified(path)


def test_tampering_fails_closed(tmp_path):
    path = inventory(tmp_path)
    value = json.loads(path.read_text())
    value["status"] = "CERTIFIED"
    path.write_text(json.dumps(value))
    with pytest.raises(LookaheadCertificationError, match="self-hash"):
        verify_inventory(path)


def test_complete_bound_fixture_is_admitted(tmp_path):
    path = inventory(tmp_path, status="CERTIFIED")
    assert require_certified(path, model_chain="formula_confirmation")["authorized_claim"]


def test_one_missing_chain_blocks(tmp_path):
    path = inventory(tmp_path, status="CERTIFIED")
    value = json.loads(path.read_text())
    value["model_chains"].pop()
    path.write_text(json.dumps(seal({k: v for k, v in value.items() if k != "inventory_sha256"})))
    assert admission(path)["status"] == "BLOCKED"
