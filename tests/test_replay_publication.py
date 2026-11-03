from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest

from certalpha.replay_package import ReplayPackageError
from certalpha.replay_publish import (ReplayPublicationError,
                                      apply_snapshot_ledger_plan,
                                      attest_return_package,
                                      plan_snapshot_ledger_update,
                                      verify_publication_plan)
from certalpha.run_identity import make_run_identity
from scripts.replay_cloud.collect_replay_v7 import collect


def _future_return(tmp_path: Path, fold: int = 2) -> tuple[Path, Path, Path]:
    code = b"print('frozen')\n"
    protocol = {
        "code": {"code.py": hashlib.sha256(code).hexdigest()},
        "nested_k_all": [{"nested_k": k} for k in (1, 2, 3)],
    }
    identity = make_run_identity(protocol, run_id="run-publication-0001")
    batch = tmp_path / identity.directory_id
    (batch / f"fold{fold}").mkdir(parents=True)
    (batch / "protocol_manifest.json").write_text(
        json.dumps(protocol, sort_keys=True), encoding="utf-8")
    (batch / "nested_score_once.jsonl").write_text("{}\n", encoding="utf-8")
    (batch / "environment.json").write_text("{}", encoding="utf-8")
    (batch / "batch_data_manifest.json").write_text("{}", encoding="utf-8")
    with zipfile.ZipFile(batch / "source_snapshot.zip", "w") as zf:
        zf.writestr("code.py", code)
        zf.writestr("requirements.lock", b"x==1\n")
    (batch / "launch_receipt.json").write_text(
        json.dumps({"identity": identity.to_dict()}), encoding="utf-8")
    (batch / f"fold{fold}/outer_result.json").write_text(json.dumps({
        "nested_k": fold, "score_once": True}), encoding="utf-8")
    (batch / f"fold{fold}/fold_summary.json").write_text(json.dumps({
        "nested_k": fold, "batch_hash": identity.protocol_sha256}), encoding="utf-8")
    (batch / f"fold{fold}/.score_lock").write_text("locked\n", encoding="utf-8")
    # A future v7 batch has one already-published entry using the same explicit
    # content-tree algorithm.  The exact digest is filled from the snapshot.
    from certalpha.replay_package import inspect_zip_content_tree
    _, tree = inspect_zip_content_tree(batch / "source_snapshot.zip")
    (batch / "snapshot_sha_ledger.json").write_text(json.dumps({
        "fold1": {"sha256": "1" * 64, "bytes": 10, "zip_sha256": "2" * 64,
                  "content_tree_sha256": tree,
                  "content_tree_algorithm": "records-json-v1"}
    }), encoding="utf-8")
    zip_path, manifest = collect(batch, fold, tmp_path / "return")
    return batch, zip_path, manifest


def _authority(manifest: Path) -> str:
    return json.loads(manifest.read_text(encoding="utf-8"))["zip_sha256"]


def test_plan_is_read_only_then_apply_is_atomic_and_idempotent(tmp_path: Path) -> None:
    batch, zip_path, manifest = _future_return(tmp_path)
    before = (batch / "snapshot_sha_ledger.json").read_bytes()
    att = attest_return_package(zip_path, manifest,
                                expected_zip_sha256=_authority(manifest),
                                staging_parent=tmp_path)
    plan = plan_snapshot_ledger_update(batch, att)
    assert plan["action"] == "ADD"
    assert (batch / "snapshot_sha_ledger.json").read_bytes() == before
    assert apply_snapshot_ledger_plan(batch, plan, att) == "APPLIED"
    ledger = json.loads((batch / "snapshot_sha_ledger.json").read_text())
    assert set(ledger) == {"fold1", "fold2"}
    assert ledger["fold2"]["sha256"] == att.source_snapshot_sha256
    assert ledger["fold2"]["content_tree_sha256"] == att.source_snapshot_content_tree_sha256
    noop = plan_snapshot_ledger_update(batch, att)
    assert noop["action"] == "NOOP"
    assert apply_snapshot_ledger_plan(batch, noop, att) == "NOOP"


def test_compare_and_swap_rejects_concurrent_change(tmp_path: Path) -> None:
    batch, zip_path, manifest = _future_return(tmp_path)
    att = attest_return_package(zip_path, manifest,
                                expected_zip_sha256=_authority(manifest),
                                staging_parent=tmp_path)
    plan = plan_snapshot_ledger_update(batch, att)
    ledger_path = batch / "snapshot_sha_ledger.json"
    concurrent = json.loads(ledger_path.read_text())
    concurrent["external"] = {"sha256": "e" * 64}
    ledger_path.write_text(json.dumps(concurrent), encoding="utf-8")
    with pytest.raises(ReplayPublicationError, match="stale"):
        apply_snapshot_ledger_plan(batch, plan, att)
    after = json.loads(ledger_path.read_text())
    assert "external" in after and "fold2" not in after
    assert not (batch / ".snapshot_sha_ledger.update.lock").exists()


def test_tampered_plan_and_conflicting_existing_entry_are_rejected(tmp_path: Path) -> None:
    batch, zip_path, manifest = _future_return(tmp_path)
    att = attest_return_package(zip_path, manifest,
                                expected_zip_sha256=_authority(manifest),
                                staging_parent=tmp_path)
    plan = plan_snapshot_ledger_update(batch, att)
    plan["candidate_ledger"]["fold2"]["bytes"] += 1
    with pytest.raises(ReplayPublicationError, match="plan hash"):
        verify_publication_plan(plan)
    ledger_path = batch / "snapshot_sha_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["fold2"] = {"sha256": "0" * 64,
                       "content_tree_sha256": "0" * 64,
                       "content_tree_algorithm": "records-json-v1"}
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    with pytest.raises(ReplayPublicationError, match="conflicts"):
        plan_snapshot_ledger_update(batch, att)


def test_attestation_rejects_manifest_receipt_identity_mismatch(tmp_path: Path) -> None:
    _, zip_path, manifest_path = _future_return(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_id"] = "run-different-0002"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ReplayPublicationError, match="launch receipt/manifest mismatch"):
        attest_return_package(zip_path, manifest_path,
                              expected_zip_sha256=_authority(manifest_path),
                              staging_parent=tmp_path)


def test_attestation_rejects_snapshot_that_does_not_bind_protocol(tmp_path: Path) -> None:
    batch, _, _ = _future_return(tmp_path)
    with zipfile.ZipFile(batch / "source_snapshot.zip", "w") as zf:
        zf.writestr("code.py", b"tampered\n")
    out = tmp_path / "return-bad"
    zip_path, manifest = collect(batch, 2, out)
    with pytest.raises(ReplayPublicationError, match="does not bind protocol code"):
        attest_return_package(zip_path, manifest,
                              expected_zip_sha256=_authority(manifest),
                              staging_parent=tmp_path)


def test_legacy_ledger_requires_whole_ledger_migration(tmp_path: Path) -> None:
    batch, zip_path, manifest = _future_return(tmp_path)
    ledger = json.loads((batch / "snapshot_sha_ledger.json").read_text())
    ledger["fold1"].pop("content_tree_sha256")
    ledger["fold1"].pop("content_tree_algorithm")
    (batch / "snapshot_sha_ledger.json").write_text(json.dumps(ledger))
    manifest_obj = json.loads(manifest.read_text(encoding="utf-8"))
    att = attest_return_package(
        zip_path, manifest, expected_zip_sha256=manifest_obj["zip_sha256"],
        staging_parent=tmp_path)
    with pytest.raises(ReplayPublicationError, match="whole-ledger migration"):
        plan_snapshot_ledger_update(batch, att)


def test_collector_rejects_symlinked_fold_member(tmp_path: Path) -> None:
    batch, _, _ = _future_return(tmp_path)
    outer = batch / "fold2/outer_result.json"
    external = tmp_path / "external-secret.json"
    external.write_text('{"nested_k":2,"score_once":true}', encoding="utf-8")
    made = None
    outer.unlink()
    try:
        os.symlink(external, outer)
        made = "symlink"
    except OSError:
        # 替代覆盖 (R23-C): Windows 无 Developer Mode 特权时 symlink 造不出;
        # 目录 junction (mklink /J, 无需特权) 同为 reparse point, 走 collector
        # 同一 _unsafe_link 拒绝路径。恢复 outer 使错误面落在 junction 而非缺件。
        outer.write_text('{"nested_k":2,"score_once":true}', encoding="utf-8")
        import subprocess
        link = batch / "fold2" / "escape-junction"
        r = subprocess.run(f'mklink /J "{link}" "{external.parent}"',
                           shell=True, capture_output=True)
        if r.returncode == 0 and link.exists():
            made = "junction"
    if made is None:
        pytest.skip("symlink 与 junction 均不可用 (非 Windows 或无特权主机)")
    with pytest.raises(ReplayPackageError, match="symlink|reparse|regular"):
        collect(batch, 2, tmp_path / "symlink-return")
    assert not (tmp_path / "symlink-return").exists()


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = self.skipped = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
            if report.when in ("setup", "call") and report.skipped:
                self.skipped += 1
    counter = _Counter()
    _rc = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                      plugins=[counter])
    import json as _json
    print(_json.dumps({
        "passed": counter.passed, "total": counter.total,
        "skipped": counter.skipped, "static_only": False,
        "status": "pass" if (_rc == 0 and counter.passed == counter.total
                             and counter.skipped == 0) else "fail"}))
    raise SystemExit(0 if _rc == 0 and counter.skipped == 0 else 1)
