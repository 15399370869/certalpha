# -*- coding: utf-8 -*-
"""C2 清单隔离验收 (closeout §6): 并发独立写 / 跨 checkout 拒收 / ``..`` 拒收 /
formal 无 env 拒收 / 默认隔离根非共享 / 读侧身份漂移与 legacy 拒收 / schema 完整。

纪律: 全程 tmp_path 合成根 + 本 checkout 真根只读断言; 不触生产 data/manifests
(共享 legacy 件只断言 resolve 路径不相等, 不读写)。
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha import test_manifest as tmf  # noqa: E402

REQUIRED = {"schema_version", "repo_root_hash", "worktree_id", "head_sha",
            "dirty", "started_at", "ended_at", "command"}


def _mk_root(base: Path, name: str) -> Path:
    r = base / name
    r.mkdir(parents=True)
    return r


# ---- 1. 默认目录 = 本 checkout .runtime 隔离根, 永不落共享 data/manifests ----
def test_default_dir_isolated_not_shared(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(tmf.ENV_DIR, raising=False)
    monkeypatch.delenv(tmf.ENV_MODE, raising=False)
    root = _mk_root(tmp_path, "coA")
    d = tmf.resolve_dir(root=root)
    assert d.is_dir()
    rel = Path(d).relative_to(root)
    assert rel.parts[:2] == tuple(tmf.REL_DEFAULT.parts), f"默认目录不在 .runtime 下: {d}"
    shared = root.parent.parent / "data" / "manifests"  # 模拟共享位
    assert Path(d) != shared


# ---- 2. 三根并发写: 路径互异 + 身份互异 + 各自可回读校验 ----
def test_concurrent_three_roots_no_crosswrite(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(tmf.ENV_DIR, raising=False)
    monkeypatch.delenv(tmf.ENV_MODE, raising=False)
    roots = [_mk_root(tmp_path, n) for n in ("coA", "coB", "coC")]
    written: dict[str, Path] = {}
    errors: list[str] = []
    barrier = threading.Barrier(len(roots))

    def worker(rt: Path) -> None:
        try:
            barrier.wait(timeout=15)
            mp = tmf.manifest_path(root=rt, create=True)
            base = {"generated_at": "t0", "files": 1, "passed": 1, "total": 1,
                    "skipped": 0, "failed_files": [], "inventory_sha256": "i" * 64}
            payload = tmf.build_payload(base, root=rt, started="t0",
                                        command="pytest-x")
            tmp = mp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(mp)
            written[rt.name] = mp
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rt.name}: {exc}")

    threads = [threading.Thread(target=worker, args=(r,)) for r in roots]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert len(written) == 3
    assert len(set(str(p) for p in written.values())) == 3, "清单路径互异"
    hashes = set()
    for rt in roots:
        _, issues = tmf.validate(written[rt.name], root=rt)
        assert not issues, f"{rt.name} 回读校验失败: {issues}"
        hashes.add(json.loads(written[rt.name].read_text(encoding="utf-8"))
                   ["repo_root_hash"])
    assert len(hashes) == 3, "三 checkout 身份必须互异"


# ---- 3. 真实两 checkout (主库 + wt_r20) 身份/路径互异 ----
def test_real_two_checkouts_distinct(tmp_path, monkeypatch) -> None:
    # The runner's own output directory is bound to the main checkout.  This
    # case exercises each checkout's default path, so isolate it from inherited
    # overrides; cross-checkout overrides are covered by the following test.
    monkeypatch.delenv(tmf.ENV_DIR, raising=False)
    monkeypatch.delenv(tmf.ENV_MODE, raising=False)
    main_root = Path(__file__).resolve().parents[1]
    wt_root = main_root.parent / "wt_r20"
    assert wt_root.is_dir(), "缺 wt_r20 worktree (fixture 预设)"
    id_m = tmf.repo_identity(main_root)
    id_w = tmf.repo_identity(wt_root)
    assert id_m["repo_root_hash"] != id_w["repo_root_hash"], "两 checkout 身份须互异"
    d_m = tmf.resolve_dir(root=main_root, create=False)
    d_w = tmf.resolve_dir(root=wt_root, create=False)
    assert d_m != d_w, "两 checkout 清单目录须互异"


# ---- 4. 跨 checkout env 目录 = 拒收 (fail-closed) ----
def test_cross_checkout_env_rejected(tmp_path, monkeypatch) -> None:
    root_a = _mk_root(tmp_path, "coA")
    root_b = _mk_root(tmp_path, "coB")
    other = root_a / ".runtime" / "test-manifests" / "x"
    other.mkdir(parents=True)
    monkeypatch.setenv(tmf.ENV_DIR, str(other))
    try:
        tmf.resolve_dir(root=root_b, create=False)
    except tmf.TestManifestError as exc:
        assert "批准运行时根" in str(exc) or "跨 checkout" in str(exc)
    else:
        raise AssertionError("跨 checkout 目录未被拒收")


# ---- 5. .. 穿越 = 拒收 ----
def test_dotdot_traversal_rejected(tmp_path, monkeypatch) -> None:
    root = _mk_root(tmp_path, "coA")
    monkeypatch.setenv(tmf.ENV_DIR, str(root / ".runtime" / ".." / "evil"))
    try:
        tmf.resolve_dir(root=root, create=False)
    except tmf.TestManifestError as exc:
        assert ".." in str(exc)
    else:
        raise AssertionError(".. 穿越未被拒收")


# ---- 6. formal/ci/replay/preflight 模式无 env = fail-closed; 显式 env 通过 ----
def test_formal_mode_requires_explicit_env(tmp_path, monkeypatch) -> None:
    root = _mk_root(tmp_path, "coA")
    for m in sorted(tmf.FORMAL_MODES):
        monkeypatch.delenv(tmf.ENV_DIR, raising=False)
        try:
            tmf.resolve_dir(root=root, mode=m, create=False)
        except tmf.TestManifestError as exc:
            assert tmf.ENV_DIR in str(exc)
        else:
            raise AssertionError(f"mode={m} 未设 env 却放行")
    explicit = root / ".runtime" / "ci-manifests"
    monkeypatch.setenv(tmf.ENV_DIR, str(explicit))
    got = tmf.resolve_dir(root=root, mode="ci", create=True)
    assert got == Path(explicit).resolve() or got == explicit


# ---- 7. 读侧: 身份漂移 (另一 checkout 的证据) = 拒收 ----
def test_validate_rejects_foreign_identity(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(tmf.ENV_DIR, raising=False)
    root_a = _mk_root(tmp_path, "coA")
    root_b = _mk_root(tmp_path, "coB")
    mp = tmf.manifest_path(root=root_a, create=True)
    payload = tmf.build_payload({"files": 1, "passed": 1, "total": 1},
                                root=root_a, started="t0", command="x")
    mp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _, issues_b = tmf.validate(mp, root=root_b)
    assert any("repo_root_hash" in s for s in issues_b), issues_b
    _, issues_a = tmf.validate(mp, root=root_a)
    assert not issues_a, issues_a


# ---- 8. 读侧: legacy 形 (无 schema) fail-closed ----
def test_validate_rejects_legacy_shape(tmp_path) -> None:
    p = tmp_path / "legacy_test_count.json"
    p.write_text(json.dumps({"generated_at": "x", "files": 2, "passed": 1371,
                             "total": 1371, "failed_files": []}), encoding="utf-8")
    _, issues = tmf.validate(p)
    assert issues and any("schema_version" in s for s in issues), issues


# ---- 9. build_payload schema 完整 (6.2 必填全到位, base 字段透传) ----
def test_payload_schema_completeness() -> None:
    base = {"files": 3, "passed": 65, "total": 1371, "failed_files": [],
            "inventory_sha256": "z" * 64, "log_sha256": "l" * 64}
    p = tmf.build_payload(base, started="2026-09-27T00:00:00Z",
                          command="python tests/run_all.py --refresh-inventory")
    missing = REQUIRED - set(p)
    assert not missing, f"schema 缺字段: {missing}"
    assert p["schema_version"] == tmf.SCHEMA_VERSION
    assert p["files"] == 3 and p["total"] == 1371  # base 透传
    assert p["command"].startswith("python tests/run_all.py")
    assert p["started_at"] and p["ended_at"]


def test_head_tolerance_binding_identity():
    """注册提交容忍: head 漂移但代码+登记双绑定同 → 不作漂移; 任一不同 → 照常报。"""
    import os
    import subprocess
    import tempfile
    from certalpha.manifests import code_manifest_hash
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "tests").mkdir(parents=True)
        (root / "tests" / "test_inventory.json").write_text(
            '{"expected_file_count": 1}', encoding="utf-8")
        # 合成 git 仓 (identity 需真实 head)
        for cmd in (["init"], ["-c", "user.email=t@t", "-c", "user.name=t",
                               "commit", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", "-C", str(root), *cmd], check=True,
                           capture_output=True)
        ident = tmf.repo_identity(root)
        assert ident["head_sha"], "合成仓须有 HEAD"
        base = {
            "schema_version": "test-manifest-v1",
            "repo_root_hash": ident["repo_root_hash"],
            "worktree_id": ident.get("worktree_id"),
            "head_sha": "deadbeef" * 5,
            "code_manifest_hash": code_manifest_hash(),
            "inventory_sha256": tmf._inventory_sha(root),
        }
        p = root / ".runtime/test-manifests/hx/hx/test_count.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(base), encoding="utf-8")
        _, issues = tmf.validate(p, root=root, strict_head=True)
        assert issues == [], f"双绑定同应容忍: {issues}"
        # (a) 登记被改 → 漂移照报
        base["inventory_sha256"] = "0" * 64
        p.write_text(json.dumps(base), encoding="utf-8")
        _, issues = tmf.validate(p, root=root, strict_head=True)
        assert any("head_sha 漂移" in i for i in issues), issues
        # (b) 代码被改 → 漂移照报
        base["inventory_sha256"] = tmf._inventory_sha(root)
        base["code_manifest_hash"] = "0" * 64
        p.write_text(json.dumps(base), encoding="utf-8")
        _, issues = tmf.validate(p, root=root, strict_head=True)
        assert any("head_sha 漂移" in i for i in issues), issues
        del os  # utime 备用, 保持 import 对称


def test_find_latest_manifest():
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert tmf.find_latest_manifest(root) is None
        a = root / ".runtime/test-manifests/h1/h1/test_count.json"
        b = root / ".runtime/test-manifests/h2/h2/test_count.json"
        for p, ts in ((a, 1000), (b, 2000)):
            p.parent.mkdir(parents=True)
            p.write_text("{}", encoding="utf-8")
            os.utime(p, (ts, ts))
        got = tmf.find_latest_manifest(root)
        assert got == b, f"应取 mtime 最新: {got}"


if __name__ == "__main__":
    import pytest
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
