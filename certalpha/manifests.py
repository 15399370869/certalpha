"""不可覆盖 manifest 辅助 (P0 任务 4)."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from ._paths import (CODE_MANIFEST_DIR, CODE_MANIFEST_EXEC_LATEST,
                       CODE_MANIFEST_LATEST, LOCKS_DIR,
                       SEED_LEDGER_FILE)


def _hash_files(file_paths):
    h = hashlib.sha256()
    for fp in sorted(file_paths, key=lambda p: str(p)):
        h.update(fp.name.encode("utf-8"))
        with open(fp, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def code_manifest_hash():
    os.makedirs(CODE_MANIFEST_DIR, exist_ok=True)
    p = Path(CODE_MANIFEST_LATEST)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return str(d.get("hash", ""))
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def code_hash_live(pkg_dir=None) -> str:
    """**现场**重算 legacy 口径 (certalpha/*.py) 的代码哈希 —— 不读缓存。

    code_manifest_hash() 读的是 data/manifests 下的 latest 指针, 它只在
    make_code_manifest.py / ensure_code_manifest() 被调用时才刷新; 于是"改了代码但
    没刷缓存"时, 缓存值与本函数值会不一致 —— 消费方 (生产审计 P9) 据此可判出
    「代码绑定建立在陈旧缓存上」, 避免拿旧指纹冒充当前代码身份。
    """
    pkg = Path(pkg_dir) if pkg_dir else (Path(__file__).resolve().parent)
    return _hash_files(sorted(p for p in pkg.glob("*.py") if p.is_file()))


# --------------------------------------------------------------------------- #
# 审计 P1-04 (批七): 生产执行证据的 code manifest —— **覆盖入口脚本**
#
# 既有 code_manifest_hash() 只哈希 certalpha/*.py (包内平铺), 于是改 scripts/ 下
# 的入口脚本 (终版构建器 / 生产审计器 / 候选包构建器等) **不会**改变任何代码指纹;
# 生产执行证据据此声称的"代码身份"盖不到真正决定产出的入口。
#
# 取舍: 不替换、不扩面既有函数 —— 它的值参与 run identity (orchestrator 的
# protocol|code|data 串)、trial ledger 的 DSR 候选分组、holdout seal 的代码绑定,
# 改口径会让全部历史条目落到"另一版代码"上 (账本分组被平移 = 统计不连续)。
# 故另起一槽 (CODE_MANIFEST_EXEC_LATEST) 只服务执行证据, 并同时记录 pkg-only 值,
# 两条口径可并列核验。
# --------------------------------------------------------------------------- #
EXEC_CODE_SCOPE = ("certalpha/**/*.py", "scripts/*.py", "tests/run_all.py")


def _hash_files_rel(pairs):
    """相对路径感知的代码哈希。

    旧 _hash_files 只把 ``fp.name`` 写进哈希 —— 不同目录下的同名文件会互撞
    (如两处 ``__init__.py``)。这里把仓库相对路径一并入哈希, 消歧。
    """
    h = hashlib.sha256()
    for rel, fp in sorted(pairs, key=lambda t: t[0]):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        with open(fp, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def exec_code_files(repo_root):
    """执行证据覆盖集: certalpha/** + scripts/*.py + tests/run_all.py (入口)。"""
    rr = Path(repo_root)
    pairs = []
    pkg = rr / "certalpha"
    if pkg.is_dir():
        for p in sorted(pkg.rglob("*.py")):
            if p.is_file():
                pairs.append((p.relative_to(rr).as_posix(), p))
    scr = rr / "scripts"
    if scr.is_dir():
        for p in sorted(scr.glob("*.py")):
            if p.is_file():
                pairs.append((p.relative_to(rr).as_posix(), p))
    runner = rr / "tests" / "run_all.py"
    if runner.is_file():
        pairs.append((runner.relative_to(rr).as_posix(), runner))
    return pairs


def execution_code_manifest(repo_root):
    """计算 (不写盘) 执行证据 code manifest。哈希只由文件内容+相对路径决定 (确定性)。"""
    rr = Path(repo_root)
    pairs = exec_code_files(rr)
    h = _hash_files_rel(pairs)
    n_entry = sum(1 for rel, _ in pairs if rel.startswith(("scripts/", "tests/")))
    return {
        "schema": "exec-code-manifest-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repo_root": "<repo>",          # 占位: 受跟踪证据禁真实盘路径 (CP-7)
        "scope": list(EXEC_CODE_SCOPE),
        "hash": h,
        "n_files": len(pairs),
        "n_pkg": len(pairs) - n_entry,
        "n_entry": n_entry,
        "pkg_only_hash": code_manifest_hash(),
        "files": [{"path": rel, "size": fp.stat().st_size,
                   "sha256": _sha256_file(fp)} for rel, fp in pairs],
    }


def ensure_execution_code_manifest(repo_root, write=True):
    """算并 (默认) 落盘: data/manifests/exec_code_<hash16>.json + 单列 latest 指针。"""
    payload = execution_code_manifest(repo_root)
    if write:
        os.makedirs(CODE_MANIFEST_DIR, exist_ok=True)
        out = Path(CODE_MANIFEST_DIR) / f"exec_code_{payload['hash'][:16]}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        Path(CODE_MANIFEST_EXEC_LATEST).write_text(json.dumps(
            {"hash": payload["hash"], "path": str(out),
             "n_files": payload["n_files"], "n_entry": payload["n_entry"],
             "generated_at": payload["generated_at"]},
            ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


def ensure_code_manifest(pkg_dir):
    os.makedirs(CODE_MANIFEST_DIR, exist_ok=True)
    pkg = Path(pkg_dir)
    files = sorted([p for p in pkg.glob("*.py") if p.is_file()])
    h = _hash_files(files)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pkg_dir": str(pkg),
        "hash": h,
        "n_files": len(files),
        "files": [
            {"name": fp.name, "size": fp.stat().st_size,
             "lines": sum(1 for _ in open(fp, encoding="utf-8", errors="replace"))}
            for fp in files
        ],
    }
    out = Path(CODE_MANIFEST_DIR) / f"code_{h[:16]}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(CODE_MANIFEST_LATEST).write_text(
        json.dumps({"hash": h, "path": str(out),
                    "generated_at": payload["generated_at"]},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


def _sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def data_manifest_hash(cache_dir):
    """E-09 修正: 数据 manifest 必须 hash 文件内容(防内容替换), 而非仅文件名。

    返回聚合 hash: 对 cache_dir 下所有数据文件(原始 .csv/.parquet/.xls + membership
    cache)逐个算 sha256(content), 再按 (相对路径, 内容hash) 聚合。内容被篡改→ hash 变。
    """
    p = Path(cache_dir) / "MANIFEST.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return str(d.get("manifest_hash", ""))
        except (json.JSONDecodeError, OSError):
            pass
    cache = Path(cache_dir)
    if not cache.exists():
        return ""
    exts = (".csv", ".parquet", ".xls", ".xlsx", ".json")
    files = sorted(
        [fp for fp in cache.rglob("*") if fp.is_file() and fp.suffix.lower() in exts
         and fp.name not in ("test_count.json", "MANIFEST.json")],
        key=lambda x: str(x))
    if not files:
        return ""
    agg = hashlib.sha256()
    for fp in files:
        rel = str(fp.relative_to(cache))
        agg.update(rel.encode("utf-8"))
        agg.update(_sha256_file(fp).encode("utf-8"))
    return agg.hexdigest()


def _workdir_hash(workdir):
    return hashlib.sha1(str(workdir).encode("utf-8")).hexdigest()[:16]


def write_config_snapshot(cfg, workdir):
    """F8 修复: config 快照 append-only —— 文件名含 run_id + UTC, 同路径重跑不覆盖。

    旧实现 config_<workdir_hash>.json 会被同 workdir 后续运行覆盖, 丢失历史。
    现改为 config_<run_id>_<utc>.json, 每次启动唯一, 不可覆盖。
    """
    os.makedirs(LOCKS_DIR, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    snap = {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "captured_at_utc": utc,
        "run_id": run_id,
        "workdir": str(workdir),
        "workdir_hash": _workdir_hash(workdir),
        "config": asdict(cfg),
        "code_manifest_hash": code_manifest_hash(),
    }
    out = Path(LOCKS_DIR) / f"config_{run_id}_{utc}.json"
    out.write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def append_seed_ledger(workdir, seed, factor_id="", stage="process"):
    os.makedirs(LOCKS_DIR, exist_ok=True)
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workdir": str(workdir),
        "workdir_hash": _workdir_hash(workdir),
        "seed": seed,
        "factor_id": factor_id,
        "stage": stage,
    }
    with open(SEED_LEDGER_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
