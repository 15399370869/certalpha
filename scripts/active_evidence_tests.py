from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

# 独立 P0 自检：有意不进入 tests/test_inventory.json。正式纳入封存回归须先
# 完成全量 GREEN，再由 tests/run_all.py --refresh-inventory 重封用例数和哈希。
from certalpha.active_evidence import (
    EvidenceRegistryError,
    REQUIRED_ENTRY_FIELDS,
    confirmation_evidence,
    load_registry,
    registry_summary,
)


def _write_registry(tmp_path: Path, *, status: str = "ACTIVE") -> Path:
    from certalpha.evidence_binding import canonical
    def write(name, value):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value), encoding="utf-8")
        return hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "code").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "code/model.py").write_bytes(b"version = 1\n")
    (tmp_path / "data/raw.csv").write_bytes(b"1,2\n")
    code_leaf = hashlib.sha256((tmp_path / "code/model.py").read_bytes()).hexdigest()
    code_sha = write("code_manifest.json", {
        "schema": "certalpha.evidence-code-snapshot/v1",
        "files": [{"rel": "model.py", "bytes": 12, "sha256": code_leaf}]})
    data = {"files": [{"rel": "raw.csv", "bytes": 4,
                       "sha256": hashlib.sha256(b"1,2\n").hexdigest()}]}
    data_sha = hashlib.sha256(canonical(data)).hexdigest()
    data_file_sha = write("data_manifest.json", {**data, "manifest_sha256": data_sha})
    protocol_sha = write("protocol.json", {"version": 1})
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"ok": True, "code": code_leaf,
                                   "data": data_sha, "protocol": protocol_sha}), encoding="utf-8")
    artifact_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    links_sha = write("links.json", {
        "schema": "certalpha.evidence-artifact-links/v1", "evidence_id": "evidence-1",
        "artifact_path": "artifact.json", "artifact_sha256": artifact_sha,
        "code_sha256": code_sha, "data_sha256": data_sha, "protocol_ref": "protocol@1",
        "protocol_sha256": protocol_sha, "relations": [
            {"source": "artifact.json", "pointer": "/code", "target": {"kind": "code", "rel": "model.py"}},
            {"source": "artifact.json", "pointer": "/data", "target": {"kind": "data"}},
            {"source": "artifact.json", "pointer": "/protocol", "target": {"kind": "protocol"}}]})
    payload = {
        "schema_version": "1.0.0",
        "registry_id": "test-evidence",
        "registry_version": "1.0.0",
        "updated_at": "2026-10-21T00:00:00+08:00",
        "entries": [{
            "evidence_id": "evidence-1",
            "evidence_kind": "TEST",
            "title": "test",
            "status": status,
            "data_source": "csmar",
            "protocol_ref": "protocol@1",
            "code_sha256": code_sha if status == "ACTIVE" else None,
            "data_sha256": data_sha if status == "ACTIVE" else None,
            "artifact_sha256": artifact_sha,
            "artifact_path": "artifact.json",
            "claim_boundary": "test only",
            "superseded_by": None,
            "counts_toward_completion": status == "ACTIVE",
            "include_in_model_leaderboard": status == "ACTIVE",
            "include_in_homepage": status == "ACTIVE",
            "include_in_defense": status == "ACTIVE",
            "display": {"completion_state": "COMPLETED"},
        }],
    }
    if status == "ACTIVE":
        payload["entries"][0]["integrity_binding"] = {
            "schema": "certalpha.evidence-input-binding/v1",
            "code_manifest_path": "code_manifest.json", "code_root_path": "code",
            "data_manifest_path": "data_manifest.json", "data_root_path": "data",
            "data_manifest_sha256": data_file_sha,
            "protocol_snapshot_path": "protocol.json", "protocol_sha256": protocol_sha,
            "links_manifest_path": "links.json", "links_manifest_sha256": links_sha}
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_project_registry_excludes_retired_evidence_and_legacy_teachers():
    registry = load_registry()
    by_kind = {row["evidence_kind"]: row for row in registry["entries"]}
    for row in registry["entries"]:
        assert REQUIRED_ENTRY_FIELDS.issubset(row)
    for kind in ("D2_TEACHER_MODEL", "D3_EXPLANATORY_DISTILLATION"):
        if kind in by_kind:
            assert by_kind[kind]["status"] == "REVOKED"
            assert by_kind[kind]["data_source"] == "retired_task5"
    row = by_kind["MODEL_ISOLATION_VALIDATION"]
    assert row["status"] == "HISTORICAL" and row["counts_toward_completion"] is False
    assert row["retirement_reason"]


def test_revoked_records_stay_excluded_and_isolation_evidence_is_not_published_as_effect():
    summary = registry_summary()
    assert summary["eligible_evidence_ids"] == []
    assert summary["status_counts"]["ACTIVE"] == 0
    assert summary["status_counts"]["HISTORICAL"] == 1
    assert summary["model_leaderboard_evidence_ids"] == []
    assert summary["homepage_evidence_ids"] == []
    assert summary["defense_evidence_ids"] == []
    assert summary["completion"] == {
        "active_completed": 0,
        "active_total": 0,
        "rate": None,
        "excluded_non_active": len(summary["entries"]),
    }
    assert summary["notices"] == [{
        "level": "critical",
        "code": "CSMAR_D2_D3_NOT_REBUILT",
        "message": "旧 Task5 版本已撤销；CSMAR 新链尚未重新形成教师模型与解释蒸馏证据。",
    }]


def test_confirmation_contract_rejects_revoked_and_unknown_evidence():
    with pytest.raises(EvidenceRegistryError, match="INELIGIBLE_EVIDENCE"):
        confirmation_evidence({"evidence_refs": ["csmar-dual-isolation-ridge-v2"]})
    with pytest.raises(EvidenceRegistryError, match="INELIGIBLE_EVIDENCE|UNKNOWN_EVIDENCE"):
        confirmation_evidence({"evidence_refs": ["legacy-task5-d2-teacher-v1"]})
    with pytest.raises(EvidenceRegistryError, match="UNKNOWN_EVIDENCE"):
        confirmation_evidence({"evidence_refs": ["does-not-exist"]})


def test_only_active_evidence_can_reach_current_outputs(tmp_path: Path):
    registry = _write_registry(tmp_path, status="ACTIVE")
    summary = registry_summary(registry, project_root=tmp_path)
    assert summary["eligible_evidence_ids"] == ["evidence-1"]
    assert summary["model_leaderboard_evidence_ids"] == ["evidence-1"]
    assert summary["homepage_evidence_ids"] == ["evidence-1"]
    assert summary["defense_evidence_ids"] == ["evidence-1"]
    assert summary["completion"]["rate"] == 1.0
    resolved = confirmation_evidence(
        {"evidence_refs": ["evidence-1"]}, path=registry,
        project_root=tmp_path,
    )
    assert [row["evidence_id"] for row in resolved] == ["evidence-1"]


def test_registry_fails_closed_when_retained_artifact_bytes_change(tmp_path: Path):
    registry = _write_registry(tmp_path, status="ACTIVE")
    (tmp_path / "artifact.json").write_text('{"ok":false}\n', encoding="utf-8")
    with pytest.raises(EvidenceRegistryError, match="实际字节不符"):
        load_registry(registry, project_root=tmp_path)


def test_non_active_record_cannot_enable_publication_flags(tmp_path: Path):
    registry = _write_registry(tmp_path, status="REVOKED")
    payload = json.loads(registry.read_text(encoding="utf-8"))
    payload["entries"][0]["include_in_defense"] = True
    registry.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceRegistryError, match="非 ACTIVE 证据禁止"):
        load_registry(registry, project_root=tmp_path)


@pytest.mark.parametrize("key,value", [
    ("evidence_id", "csmar-dual-isolation-ridge-v2"),
    ("protocol_ref", "profiles/pku_certalpha/dual_isolation_model_protocol_v1_1.json"),
    ("protocol_ref", "profiles/pku_certalpha/candidate_isolation_campaign_v1.json"),
])
def test_retired_protocol_cannot_be_reactivated(tmp_path, key, value):
    path = _write_registry(tmp_path)
    data = json.loads(path.read_bytes())
    data["entries"][0][key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(EvidenceRegistryError, match="DUAL_ISOLATION_RETIRED"):
        load_registry(path, project_root=tmp_path)
