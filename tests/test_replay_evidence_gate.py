from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from certalpha.replay_evidence import (ReplayEvidenceError,
                                       build_evidence_matrix,
                                       load_numerical_evidence,
                                       load_r20_archive_numerical_evidence)
from certalpha.run_identity import canonical_json_sha256


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_batch(tmp_path: Path) -> Path:
    protocol = {
        "code": {"code.py": hashlib.sha256(b"print(1)\n").hexdigest()},
        "nested_k_all": [
            {"nested_k": k, "val_start": f"202{k}-01-01", "val_end": f"202{k}-12-31",
             "train_mine_end": "2020-01-01", "train_select_end": "2020-12-31"}
            for k in (1, 2, 3)
        ],
    }
    ph = canonical_json_sha256(protocol)
    batch = tmp_path / ph[:12]
    batch.mkdir()
    pm = batch / "protocol_manifest.json"
    pm.write_text(json.dumps(protocol, sort_keys=True), encoding="utf-8")
    (batch / "environment.json").write_text(json.dumps({
        "python": "3.12", "platform": "test", "packages": {"numpy": "x"}
    }), encoding="utf-8")
    (batch / "batch_data_manifest.json").write_text(json.dumps({
        "batch_hash": ph, "files": [{"rel": "data", "sha256": "0" * 64, "bytes": 0}]
    }), encoding="utf-8")
    with zipfile.ZipFile(batch / "source_snapshot.zip", "w") as zf:
        zf.writestr("code.py", b"print(1)\n")
    events = []
    ledger = {}
    for k in (1, 2, 3):
        fd = batch / f"fold{k}"
        fd.mkdir()
        (fd / ".score_lock").write_text("lock")
        window = f"202{k}-01-01~202{k}-12-31"
        pred = {"linear": hashlib.sha256(f"linear{k}".encode()).hexdigest(),
                "tree": hashlib.sha256(f"tree{k}".encode()).hexdigest()}
        outer = {
            "nested_k": k, "score_once": True, "window": window,
            "boundary": protocol["nested_k_all"][k - 1],
            "recipe": {"inner_protocol_hash": "a" * 64},
            "refit_prediction_sha256": pred,
            "metrics": {"final_score": 0.1 * k, "ic_mean": 0.01,
                        "annual_excess": 0.02, "mean_turnover": 0.03},
        }
        op = fd / "outer_result.json"
        op.write_text(json.dumps(outer), encoding="utf-8")
        summary = {
            "nested_k": k, "batch_hash": ph, "window": window,
            "protocol_manifest_sha256": _sha(pm), "outer_once": outer["metrics"],
        }
        (fd / "fold_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        events += [
            {"nested_k": k, "batch": ph[:12], "event": "authorized",
             "inner_protocol_hash": "a" * 64,
             "refit_prediction_sha256": {f"a{k}": pred["linear"], f"b{k}": pred["tree"]}},
            {"nested_k": k, "batch": ph[:12], "event": "scored", "result_hash": _sha(op)},
        ]
        ledger[f"fold{k}"] = {"content_tree_sha256": "f" * 64,
                              "content_tree_algorithm": "records-json-v1"}
    (batch / "nested_score_once.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")
    (batch / "snapshot_sha_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    return batch


def _numerical_evidence(tmp_path: Path, batch: Path, statuses: dict[int, str]):
    rows = {}
    for fold, status in statuses.items():
        artifact = tmp_path / f"fold{fold}.numerical.txt"
        artifact.write_text(f"fold={fold} status={status}\n", encoding="utf-8")
        rows[str(fold)] = {"status": status, "artifact": artifact.name,
                           "artifact_sha256": _sha(artifact)}
    protocol = json.loads((batch / "protocol_manifest.json").read_text())
    evidence = tmp_path / "numerical_evidence.json"
    evidence.write_text(json.dumps({
        "schema": "replay-numerical-evidence-v1",
        "protocol_sha256": canonical_json_sha256(protocol), "folds": rows,
    }), encoding="utf-8")
    return load_numerical_evidence(evidence, _sha(evidence))


def test_r20_divergence_is_permanent_even_when_other_folds_match(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    numerical = _numerical_evidence(
        tmp_path, batch, {1: "DIVERGED", 2: "BITWISE_MATCH", 3: "BITWISE_MATCH"})
    matrix = build_evidence_matrix(
        batch, absent_at_source=["launch_receipt.json"],
        numerical_evidence=numerical,
    )
    assert matrix.policy_verdict == "NUMERICAL_REPLAY_DIVERGED_EVIDENCE_INCOMPLETE"
    assert matrix.evidence_integrity_gate is False
    assert matrix.provenance.status == "PARTIAL"
    assert matrix.collection.status == "PASS"
    assert matrix.protocol.status == "PASS"
    assert matrix.score_once.status == "PASS"
    assert matrix.snapshot.status == "PASS"
    assert matrix.numerical_replay.status == "DIVERGED"


def test_score_once_tamper_is_detected(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    p = batch / "fold2/outer_result.json"
    obj = json.loads(p.read_text())
    obj["metrics"]["final_score"] = 99
    p.write_text(json.dumps(obj))
    matrix = build_evidence_matrix(batch, absent_at_source=["launch_receipt.json"])
    fold2 = next(x for x in matrix.folds if x.fold == 2)
    assert fold2.score_once.status == "FAIL"
    assert any("result_hash" in x for x in fold2.score_once.notes)
    assert matrix.policy_verdict == "EVIDENCE_INCOMPLETE"


def test_missing_snapshot_ledger_fold_is_partial_not_consistent(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    ledger = json.loads((batch / "snapshot_sha_ledger.json").read_text())
    del ledger["fold2"]
    (batch / "snapshot_sha_ledger.json").write_text(json.dumps(ledger))
    matrix = build_evidence_matrix(batch, absent_at_source=["launch_receipt.json"])
    assert matrix.snapshot.status == "PARTIAL"
    assert next(x for x in matrix.folds if x.fold == 2).snapshot.status == "PARTIAL"


def test_snapshot_gap_blocks_complete_even_if_all_numerical_folds_match(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    ledger = json.loads((batch / "snapshot_sha_ledger.json").read_text())
    del ledger["fold3"]
    (batch / "snapshot_sha_ledger.json").write_text(json.dumps(ledger))
    numerical = _numerical_evidence(
        tmp_path, batch, {1: "BITWISE_MATCH", 2: "BITWISE_MATCH", 3: "BITWISE_MATCH"})
    matrix = build_evidence_matrix(batch, absent_at_source=["launch_receipt.json"],
                                   numerical_evidence=numerical)
    assert matrix.policy_verdict == "EVIDENCE_INCOMPLETE"
    assert matrix.evidence_integrity_gate is False


def test_only_launch_receipt_may_be_declared_absent_at_source(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    with pytest.raises(ReplayEvidenceError, match="unsupported"):
        build_evidence_matrix(batch, absent_at_source=["environment.json"])


def test_numerical_evidence_requires_out_of_band_and_artifact_hashes(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    evidence = _numerical_evidence(tmp_path, batch, {1: "DIVERGED"})
    assert evidence.statuses[1] == "DIVERGED"
    path = tmp_path / "numerical_evidence.json"
    with pytest.raises(ReplayEvidenceError, match="file SHA mismatch"):
        load_numerical_evidence(path, "0" * 64)


def test_r20_archive_is_verified_as_one_hash_bound_numerical_set(tmp_path: Path) -> None:
    batch = _make_batch(tmp_path)
    protocol = canonical_json_sha256(json.loads(
        (batch / "protocol_manifest.json").read_text()))
    archive = tmp_path / "archive"
    archive.mkdir()
    statuses = {1: "DIVERGED", 2: "MATCH", 3: "MATCH"}
    for fold in (1, 2, 3):
        (archive / f"EVIDENCE_MATRIX_fold{fold}.json").write_text(json.dumps({
            "matrix": {"schema_version": "replay-evidence-matrix-v2",
                       "batch_hash": protocol[:12], "fold": fold, "problems": []}
        }), encoding="utf-8")
    (archive / "REPLAY_R20_VERDICT.json").write_text(json.dumps({
        "schema": "r20-replay-verdict-v1", "batch": protocol[:12],
        "verdict": {"collection_status": "COMPLETE_3_OF_3",
                    "score_once_status": "VALID", "source_snapshot_status": "CONSISTENT",
                    "numerical_replay_status_by_fold": {str(k): v for k, v in statuses.items()}},
    }), encoding="utf-8")
    registry = {}
    for p in archive.iterdir():
        registry[p.name] = {"bytes": p.stat().st_size, "sha256": _sha(p)}
    index = archive / "INDEX.json"
    index.write_text(json.dumps({"schema": "r20-replay-archive-index-v1",
                                 "batch": protocol[:12], "files": registry}), encoding="utf-8")
    evidence = load_r20_archive_numerical_evidence(index, _sha(index), protocol)
    assert evidence.statuses == {1: "DIVERGED", 2: "BITWISE_MATCH", 3: "BITWISE_MATCH"}
    p = archive / "EVIDENCE_MATRIX_fold2.json"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ReplayEvidenceError, match="hash/size mismatch"):
        load_r20_archive_numerical_evidence(index, _sha(index), protocol)


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = self.skipped = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
            if report.when == "setup" and report.skipped:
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
