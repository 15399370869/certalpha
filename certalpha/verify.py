"""verify — 一键复现校验入口 (R6 修复).

用法:
    python -m certalpha.verify

自动完成:
  1. 依赖校验: numpy/pandas/scipy/xlrd 可导入且版本符合 pyproject 锁定。
  2. manifest 校验: code/data/test_count 三者存在且 hash 交叉一致。
  3. 测试复跑: 以子进程跑 tests/run_all.py, 汇总通过/失败。

退出码: 0=全过, 1=有失败。这是"测试通过 → 真实可复现承诺"的落地。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ._paths import (PKG_DIR, CACHE_DIR, CODE_MANIFEST_DIR,
                     CODE_MANIFEST_LATEST)


def _check_deps() -> list[str]:
    """依赖可导入性校验, 返回问题列表。"""
    problems = []
    expected = {
        "numpy": "2.5.2", "pandas": "3.0.5",
        "scipy": "1.18.1", "xlrd": "2.0.2",
    }
    for mod, ver in expected.items():
        try:
            m = __import__(mod)
            actual = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            problems.append(f"依赖 {mod} 不可导入: {e}")
            continue
        if ver and str(actual) != ver:
            problems.append(f"依赖 {mod} 版本 {actual} != 锁定 {ver}")
    return problems


def _check_manifests() -> list[str]:
    """manifest 存在性 + hash 交叉一致校验。"""
    problems = []
    code_p = Path(CODE_MANIFEST_LATEST)
    data_p = Path(CACHE_DIR) / "MANIFEST.json"
    tc_p = Path(CODE_MANIFEST_DIR) / "test_count.json"
    # C1: 隔离清单优先; 共享 legacy 仅兜底读且显式记问题 (不作复现证明)。
    try:
        from .test_manifest import manifest_path as _mp
        _iso = _mp(create=False)
        if _iso.is_file():
            tc_p = _iso
        elif tc_p.is_file():
            problems.append(f"仅存 legacy 共享 test_count (隔离清单未生成): {_iso}")
    except Exception:  # noqa: BLE001
        pass
    if not code_p.exists():
        problems.append(f"缺 code manifest: {code_p}")
    if not data_p.exists():
        problems.append(f"缺 data manifest: {data_p}")
    if not tc_p.exists():
        problems.append(f"缺 test_count.json: {tc_p}")
        return problems
    try:
        tc = json.loads(tc_p.read_text(encoding="utf-8"))
        code_h = tc.get("code_manifest_hash", "")
        data_h = tc.get("data_manifest_hash", "")
        if code_p.exists():
            cur = json.loads(code_p.read_text(encoding="utf-8")).get("hash", "")
            if code_h and cur and code_h != cur:
                problems.append("code_manifest_hash 与 test_count.json 不一致")
        if data_p.exists():
            from .manifests import data_manifest_hash
            cur_data = data_manifest_hash(CACHE_DIR)
            if data_h and cur_data and data_h != cur_data:
                problems.append("data_manifest_hash 与 test_count.json 不一致")
    except Exception as e:  # noqa: BLE001
        problems.append(f"test_count.json 解析失败: {e}")
    return problems


def main() -> int:
    print("=" * 60)
    print("CertAlpha 复现校验 (verify)")
    print("=" * 60)

    dep_problems = _check_deps()
    print(f"[1/3] 依赖校验: {'OK' if not dep_problems else 'FAIL'}")
    for p in dep_problems:
        print(f"    - {p}")

    mf_problems = _check_manifests()
    print(f"[2/3] manifest 校验: {'OK' if not mf_problems else 'FAIL'}")
    for p in mf_problems:
        print(f"    - {p}")

    print("[3/3] 测试复跑 (tests/run_all.py) ...")
    tests_dir = Path(PKG_DIR) / "tests"
    r = subprocess.run([sys.executable, "run_all.py"],
                       cwd=str(tests_dir), capture_output=True, text=True)
    tail = (r.stdout or r.stderr).strip().splitlines()[-6:]
    print("\n".join(tail))
    if r.returncode != 0:
        print("测试失败: 复现未通过")
        return 1

    ok = not dep_problems and not mf_problems
    print("\n" + "=" * 60)
    print(f"复现校验: {'全部通过 ✓' if ok else '有警告(依赖/manifest 不一致)'}")
    print("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
