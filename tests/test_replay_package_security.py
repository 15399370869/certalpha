from __future__ import annotations

import hashlib
import json
import stat
import warnings
import zipfile
from pathlib import Path

import pytest

from certalpha.replay_package import (PackageLimits, ReplayPackageError,
                                      content_tree_sha256, FileRecord,
                                      verify_and_publish, verify_package)
from certalpha.run_identity import make_run_identity
from scripts.replay_cloud.collect_replay_v7 import collect


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _authority(manifest: Path) -> str:
    return json.loads(manifest.read_text())["zip_sha256"]


def _write_package(tmp_path: Path, members: list[tuple[str, bytes]],
                   manifest_names: list[str] | None = None) -> tuple[Path, Path]:
    z = tmp_path / "return.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(z, "w") as out:
            for name, data in members:
                out.writestr(name, data)
    selected = members if manifest_names is None else [x for x in members if x[0] in manifest_names]
    records = [FileRecord(n, len(d), _sha(d)) for n, d in selected]
    man = {
        "schema": "replay-package-manifest-v2",
        "zip_sha256": _sha(z.read_bytes()),
        "content_tree_sha256": content_tree_sha256(records),
        "files": [{"rel": r.rel, "bytes": r.bytes, "sha256": r.sha256} for r in records],
    }
    mp = tmp_path / "return.MANIFEST.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    return z, mp


def test_valid_package_verifies_and_atomic_publish(tmp_path: Path) -> None:
    z, m = _write_package(tmp_path, [("batch/fold1/result.json", b"{}"),
                                     ("batch/protocol.json", b'{"v":1}')])
    report = verify_package(z, m, expected_zip_sha256=_authority(m))
    assert report.file_count == 2
    dest = tmp_path / "published"
    published = verify_and_publish(z, m, dest, expected_zip_sha256=_authority(m))
    assert published.published_to == str(dest.resolve())
    assert (dest / "batch/fold1/result.json").read_bytes() == b"{}"
    with pytest.raises(ReplayPackageError, match="already exists"):
        verify_and_publish(z, m, dest, expected_zip_sha256=_authority(m))


@pytest.mark.parametrize("bad_name", [
    "../escape", "/absolute", "C:/drive", "//server/share", "a\\b", "a/./b",
    "safe/file:ads", "NUL.txt", "folder./file", "bad\x01name",
])
def test_unsafe_paths_are_rejected(tmp_path: Path, bad_name: str) -> None:
    z, m = _write_package(tmp_path, [(bad_name, b"x")])
    with pytest.raises(ReplayPackageError):
        verify_package(z, m, expected_zip_sha256=_authority(m))


def test_extra_unmanifested_member_is_rejected(tmp_path: Path) -> None:
    z, m = _write_package(tmp_path, [("ok", b"1"), ("extra", b"2")], ["ok"])
    with pytest.raises(ReplayPackageError, match="set mismatch"):
        verify_package(z, m, expected_zip_sha256=_authority(m))


def test_duplicate_and_case_collision_are_rejected(tmp_path: Path) -> None:
    z, m = _write_package(tmp_path, [("same", b"1"), ("same", b"1")])
    with pytest.raises(ReplayPackageError, match="duplicate"):
        verify_package(z, m, expected_zip_sha256=_authority(m))
    other = tmp_path / "case"
    other.mkdir()
    z2, m2 = _write_package(other, [("A/file", b"1"), ("a/file", b"1")])
    with pytest.raises(ReplayPackageError, match="case-colliding"):
        verify_package(z2, m2, expected_zip_sha256=_authority(m2))


def test_unicode_and_file_directory_prefix_collisions_are_rejected(tmp_path: Path) -> None:
    u = tmp_path / "unicode"
    u.mkdir()
    z, m = _write_package(u, [("caf\N{LATIN SMALL LETTER E WITH ACUTE}", b"1"),
                              ("cafe\N{COMBINING ACUTE ACCENT}", b"1")])
    with pytest.raises(ReplayPackageError, match="case-colliding"):
        verify_package(z, m, expected_zip_sha256=_authority(m))
    p = tmp_path / "prefix"
    p.mkdir()
    z2, m2 = _write_package(p, [("node", b"1"), ("node/child", b"2")])
    with pytest.raises(ReplayPackageError, match="prefix collision"):
        verify_package(z2, m2, expected_zip_sha256=_authority(m2))


def test_symlink_member_is_rejected(tmp_path: Path) -> None:
    z = tmp_path / "return.zip"
    zi = zipfile.ZipInfo("link")
    zi.create_system = 3
    zi.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(z, "w") as out:
        out.writestr(zi, b"target")
    man = {"zip_sha256": _sha(z.read_bytes()), "files": [
        {"rel": "link", "bytes": 6, "sha256": _sha(b"target")}
    ]}
    with pytest.raises(ReplayPackageError, match="symlink/special"):
        verify_package(z, man, expected_zip_sha256=man["zip_sha256"])


def test_hash_failure_leaves_no_published_tree(tmp_path: Path) -> None:
    z, m = _write_package(tmp_path, [("ok", b"real")])
    man = json.loads(m.read_text())
    man["files"][0]["sha256"] = "0" * 64
    m.write_text(json.dumps(man))
    dest = tmp_path / "must-not-exist"
    with pytest.raises(ReplayPackageError, match="content mismatch"):
        verify_and_publish(z, m, dest, expected_zip_sha256=_authority(m))
    assert not dest.exists()
    assert not list(tmp_path.glob(".must-not-exist.staging-*"))


def test_zip_sha_is_mandatory_and_resource_limit_is_enforced(tmp_path: Path) -> None:
    z, m = _write_package(tmp_path, [("zeros", b"0" * 10_000)])
    man = json.loads(m.read_text())
    man.pop("zip_sha256")
    with pytest.raises(ReplayPackageError, match="authoritative"):
        verify_package(z, man)
    wrong_manifest = json.loads(m.read_text())
    wrong_manifest["zip_sha256"] = "f" * 64
    with pytest.raises(ReplayPackageError, match="disagrees"):
        verify_package(z, wrong_manifest, expected_zip_sha256=_authority(m))
    with pytest.raises(ReplayPackageError, match="compression ratio"):
        verify_package(z, m, expected_zip_sha256=_authority(m),
                       limits=PackageLimits(max_compression_ratio=0.5))


def test_v7_collector_happy_path_is_deterministic_and_self_verifying(tmp_path: Path) -> None:
    protocol = {"models": ["ridge"], "nested_k_all": [{"nested_k": 1}]}
    identity = make_run_identity(protocol, run_id="run-aaaaaaaa")
    batch = tmp_path / identity.directory_id
    (batch / "fold1").mkdir(parents=True)
    (batch / "protocol_manifest.json").write_text(json.dumps(protocol), encoding="utf-8")
    (batch / "nested_score_once.jsonl").write_text("{}\n", encoding="utf-8")
    (batch / "environment.json").write_text("{}", encoding="utf-8")
    (batch / "batch_data_manifest.json").write_text("{}", encoding="utf-8")
    (batch / "source_snapshot.zip").write_bytes(b"snapshot")
    (batch / "launch_receipt.json").write_text(
        json.dumps({"identity": identity.to_dict()}), encoding="utf-8")
    (batch / "fold1/outer_result.json").write_text("{}", encoding="utf-8")
    (batch / "fold1/fold_summary.json").write_text("{}", encoding="utf-8")
    (batch / "fold1/.score_lock").write_text("lock", encoding="utf-8")
    z1, m1 = collect(batch, 1, tmp_path / "out1")
    z2, m2 = collect(batch, 1, tmp_path / "out2")
    assert z1.read_bytes() == z2.read_bytes()
    assert verify_package(z1, m1, expected_zip_sha256=_authority(m1)).file_count == 9
    assert (verify_package(z2, m2, expected_zip_sha256=_authority(m2)).content_tree_sha256
            == verify_package(z1, m1, expected_zip_sha256=_authority(m1)).content_tree_sha256)


def test_v7_collector_refuses_missing_launch_receipt(tmp_path: Path) -> None:
    protocol = {"x": 1}
    identity = make_run_identity(protocol, run_id="run-aaaaaaaa")
    batch = tmp_path / identity.directory_id
    (batch / "fold1").mkdir(parents=True)
    for name in ("protocol_manifest.json", "nested_score_once.jsonl", "environment.json",
                 "batch_data_manifest.json", "source_snapshot.zip"):
        (batch / name).write_text(json.dumps(protocol) if name == "protocol_manifest.json" else "x")
    (batch / "fold1/outer_result.json").write_text("{}")
    (batch / "fold1/fold_summary.json").write_text("{}")
    (batch / "fold1/.score_lock").write_text("lock")
    with pytest.raises(ReplayPackageError, match="launch_receipt"):
        collect(batch, 1, tmp_path / "out")
    assert not (tmp_path / "out").exists()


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
