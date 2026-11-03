"""Real-byte verification, declared scope and fail-closed schema regression."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.evidence_integrity import IntegrityManifestError, build_manifest, verify_manifest


@pytest.fixture
def bundle(tmp_path):
    for directory in ("code", "config", "data", "results"):
        (tmp_path / directory).mkdir()
    (tmp_path / "code/main.py").write_bytes(b"result = 1\n")
    (tmp_path / "config/protocol.json").write_bytes(b'{"version": 1}')
    (tmp_path / "data/prices.csv").write_bytes(b"date,close\n2020-01-01,10\n")
    (tmp_path / "results/metrics.json").write_bytes(b'{"rank_ic": 0.1}')
    scopes = {"code": ["code/**/*.py"], "config": ["config/*.json"],
              "data": ["data/*.csv"], "artifact": ["results/*.json"]}
    return tmp_path, scopes


def test_real_sha256_deterministic_portable_manifest(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    assert frozen == build_manifest(root, scopes)
    assert frozen["sections"]["code"]["files"][0]["sha256"] == hashlib.sha256(b"result = 1\n").hexdigest()
    assert str(root) not in json.dumps(frozen)
    assert verify_manifest(root, frozen) == {"passed": True, "errors": [], "checked_files": 4, "expected_files": 4}


def test_same_length_tamper_never_refreshes_manifest(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    original = copy.deepcopy(frozen)
    (root / "data/prices.csv").write_bytes(b"date,close\n2020-01-01,99\n")
    result = verify_manifest(root, frozen)
    assert not result["passed"]
    assert any(e["kind"] == "modified" and e["path"] == "data/prices.csv" for e in result["errors"])
    assert frozen == original


def test_missing_file(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    (root / "code/main.py").unlink()
    result = verify_manifest(root, frozen)
    assert not result["passed"]
    assert {"kind": "missing", "section": "code", "path": "code/main.py"} in result["errors"]


def test_added_scoped_file_in_nested_directory(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    (root / "code/nested").mkdir()
    (root / "code/nested/new.py").write_bytes(b"extra")
    result = verify_manifest(root, frozen)
    assert not result["passed"]
    assert {"kind": "unexpected", "section": "code", "path": "code/nested/new.py"} in result["errors"]


def test_out_of_scope_files_not_claimed_as_verified(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    (root / "README.md").write_bytes(b"outside declared scope")
    result = verify_manifest(root, frozen)
    assert result["passed"] and result["checked_files"] == 4


def test_forged_well_formed_hash_is_rejected(bundle):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    frozen["sections"]["data"]["files"][0]["sha256"] = "0" * 64
    result = verify_manifest(root, frozen)
    assert not result["passed"]
    assert any(e["kind"] == "modified" for e in result["errors"])


@pytest.mark.parametrize("bad", [None, {}, [], {"schema": "made-up"}])
def test_invalid_manifest(bundle, bad):
    assert not verify_manifest(bundle[0], bad)["passed"]


@pytest.mark.parametrize("mutate", [
    lambda m: m.update(extra=True),
    lambda m: m.update(n_files=True),
    lambda m: m.update(n_files=0),
    lambda m: m.update(sections={}),
    lambda m: m["sections"]["data"].update(files=[]),
    lambda m: m["sections"]["data"]["files"][0].update(size_bytes=True),
    lambda m: m["sections"]["data"]["files"][0].update(sha256="abc"),
    lambda m: m["sections"]["data"]["files"][0].update(path="../prices.csv"),
    lambda m: m["sections"]["data"]["files"][0].update(path="other/prices.csv"),
    lambda m: m["sections"]["data"]["files"].append(copy.deepcopy(m["sections"]["data"]["files"][0])),
    lambda m: m["sections"]["data"].update(scopes=["data/*.csv", "empty/*.csv"]),
])
def test_schema_tampering(bundle, mutate):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    mutate(frozen)
    assert not verify_manifest(root, frozen)["passed"]


@pytest.mark.parametrize("pattern", ["../*.py", "/tmp/*", "C:/temp/*", "code\\*.py", "code//*.py", "code/./*.py", "NUL", "code/**x.py"])
def test_unsafe_build_paths(bundle, pattern):
    with pytest.raises(IntegrityManifestError):
        build_manifest(bundle[0], {"code": [pattern]})


def test_empty_and_overlapping_scopes(bundle):
    root, _ = bundle
    with pytest.raises(IntegrityManifestError):
        build_manifest(root, {"code": ["not-found/*.py"]})
    with pytest.raises(IntegrityManifestError):
        build_manifest(root, {"code": ["code/*.py"], "data": ["code/*.py"]})


def test_explicit_file_list(bundle):
    root, _ = bundle
    frozen = build_manifest(root, {"code": ["code/main.py"]})
    assert verify_manifest(root, frozen)["passed"]


def test_symlink_refused_before_reading_external_target(bundle, tmp_path):
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    outside = tmp_path.parent / (tmp_path.name + "_outside")
    outside.mkdir(exist_ok=True)
    (outside / "secret.py").write_bytes(b"secret = 1")
    made = None
    try:
        os.symlink(outside / "secret.py", root / "code/link.py")
        made = "symlink"
    except OSError:
        # 无 symlink 特权主机 (Windows WinError 1314): 目录 junction
        # (mklink /J, 无需特权) 同为 reparse point, 经 _safe_path 走同一
        # "link/reparse" 拒绝路径 (与 test_replay_publication 的 R23-C
        # 替代覆盖同款)。Release 回归不许 skip, 两法皆不可用则 fail。
        import subprocess
        jlink = root / "code/lnkdir"
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(jlink), str(outside)],
                              capture_output=True, errors="replace")
        if proc.returncode == 0 and jlink.is_dir():
            made = "junction"
    if made is None:
        pytest.fail("symlink 与 junction 均不可用: 无法构造 reparse 拒绝反例")
    result = verify_manifest(root, frozen)
    assert not result["passed"]
    assert any("link/reparse" in e.get("message", "") for e in result["errors"])


def test_bundle_can_move_without_changing_manifest(bundle, tmp_path):
    import shutil
    root, scopes = bundle
    frozen = build_manifest(root, scopes)
    moved = tmp_path.parent / (tmp_path.name + "_moved")
    shutil.copytree(root, moved)
    assert verify_manifest(moved, frozen)["passed"]


def test_reparse_attribute_detection_without_symlink_privilege():
    from types import SimpleNamespace
    from certalpha.evidence_integrity import _is_link
    assert _is_link(SimpleNamespace(st_mode=0o100644, st_file_attributes=0x400))
    assert _is_link(SimpleNamespace(st_mode=0o120777, st_file_attributes=0))
    assert not _is_link(SimpleNamespace(st_mode=0o100644, st_file_attributes=0))


def test_cli_pinned_manifest_and_wrong_pin(bundle, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("integrity_cli", Path(__file__).resolve().parents[1] / "scripts/verify_evidence_bundle.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    root, scopes = bundle
    raw = json.dumps(build_manifest(root, scopes), ensure_ascii=True).encode("utf-8")
    frozen_path = root / "frozen_manifest.json"
    frozen_path.write_bytes(raw)
    correct = hashlib.sha256(raw).hexdigest()
    assert cli.main(["--root", str(root), "--manifest", str(frozen_path), "--manifest-sha256", correct]) == 0
    good = json.loads(capsys.readouterr().out)
    assert good["passed"] and good["manifest_hash_pinned"]
    assert cli.main(["--root", str(root), "--manifest", str(frozen_path), "--manifest-sha256", "0" * 64]) == 2
    assert not json.loads(capsys.readouterr().out)["passed"]
    assert frozen_path.read_bytes() == raw


def test_cli_rejects_duplicate_json_keys(bundle, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("integrity_cli_dupe", Path(__file__).resolve().parents[1] / "scripts/verify_evidence_bundle.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    root, _ = bundle
    frozen_path = root / "bad_manifest.json"
    frozen_path.write_text('{"schema":"old","schema":"new"}', encoding="utf-8")
    assert cli.main(["--root", str(root), "--manifest", str(frozen_path)]) == 2
    assert "duplicate JSON field" in capsys.readouterr().out


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

