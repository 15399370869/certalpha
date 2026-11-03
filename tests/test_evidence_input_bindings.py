from __future__ import annotations

import hashlib
import json

import pytest

from certalpha.active_evidence import EvidenceRegistryError, load_registry, confirmation_evidence
from scripts.active_evidence_tests import _write_registry


@pytest.mark.parametrize("field", ["code_sha256", "data_sha256"])
def test_formatted_but_forged_digest_is_rejected(tmp_path, field):
    path = _write_registry(tmp_path)
    doc = json.loads(path.read_text())
    doc["entries"][0][field] = "0" * 64
    path.write_text(json.dumps(doc))
    with pytest.raises(EvidenceRegistryError, match="输入绑定核验失败"):
        load_registry(path, project_root=tmp_path)


@pytest.mark.parametrize("file", ["code/model.py", "data/raw.csv", "protocol.json", "code_manifest.json", "data_manifest.json", "links.json"])
def test_changed_bound_bytes_revoke_eligibility(tmp_path, file):
    path = _write_registry(tmp_path)
    assert load_registry(path, project_root=tmp_path)
    target = tmp_path / file
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(EvidenceRegistryError):
        confirmation_evidence({"evidence_refs": ["evidence-1"]}, path=path, project_root=tmp_path)


@pytest.mark.parametrize("file", ["code_manifest.json", "data_manifest.json", "code/model.py", "data/raw.csv"])
def test_missing_binding_file_fails_closed(tmp_path, file):
    path = _write_registry(tmp_path)
    (tmp_path / file).unlink()
    with pytest.raises(EvidenceRegistryError):
        load_registry(path, project_root=tmp_path)


def test_protocol_mismatch_fails_even_when_new_file_hash_is_registered(tmp_path):
    path = _write_registry(tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_text('{"version":2}')
    new_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    doc = json.loads(path.read_text())
    entry = doc["entries"][0]
    entry["integrity_binding"]["protocol_sha256"] = new_hash
    links_path = tmp_path / "links.json"
    links = json.loads(links_path.read_text())
    links["protocol_sha256"] = new_hash
    links_path.write_text(json.dumps(links))
    entry["integrity_binding"]["links_manifest_sha256"] = hashlib.sha256(links_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(doc))
    with pytest.raises(EvidenceRegistryError, match="artifact relation mismatch"):
        load_registry(path, project_root=tmp_path)


def test_development_code_change_does_not_rewrite_historical_binding(tmp_path):
    path = _write_registry(tmp_path)
    (tmp_path / "live_model.py").write_text("version = 2")
    assert load_registry(path, project_root=tmp_path)


def test_active_evidence_cannot_skip_hash_checks(tmp_path):
    path = _write_registry(tmp_path)
    with pytest.raises(EvidenceRegistryError, match="禁止跳过"):
        load_registry(path, project_root=tmp_path, verify_artifacts=False)


def test_old_active_entry_without_manifests_is_rejected(tmp_path):
    path = _write_registry(tmp_path)
    doc = json.loads(path.read_text())
    del doc["entries"][0]["integrity_binding"]
    path.write_text(json.dumps(doc))
    with pytest.raises(EvidenceRegistryError, match="integrity_binding"):
        load_registry(path, project_root=tmp_path)


def test_rehashed_code_manifest_cannot_replace_certificate_bound_code(tmp_path):
    path = _write_registry(tmp_path)
    (tmp_path / "code/model.py").write_bytes(b"version = 2\n")
    manifest_path = tmp_path / "code_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["sha256"] = hashlib.sha256(b"version = 2\n").hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    doc = json.loads(path.read_text())
    entry = doc["entries"][0]
    entry["code_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    links_path = tmp_path / "links.json"
    links = json.loads(links_path.read_text())
    links["code_sha256"] = entry["code_sha256"]
    links_path.write_text(json.dumps(links))
    entry["integrity_binding"]["links_manifest_sha256"] = hashlib.sha256(links_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(doc))
    with pytest.raises(EvidenceRegistryError, match="artifact relation mismatch"):
        load_registry(path, project_root=tmp_path)


def test_binding_paths_cannot_escape_project(tmp_path):
    path = _write_registry(tmp_path)
    doc = json.loads(path.read_text())
    doc["entries"][0]["integrity_binding"]["code_root_path"] = "../outside"
    path.write_text(json.dumps(doc))
    with pytest.raises(EvidenceRegistryError, match="traversal"):
        load_registry(path, project_root=tmp_path)
