#!/usr/bin/env python
"""把哈希范围扩至全仓代码和全部原始行情。

双清单（新增件，不改既有 make_code_manifest / make_data_manifest 及其消费链）：
  fullcode : certalpha 仓库工作树全量（排除依赖/运行产物/数据目录，data 由 rawdata 覆盖）
  rawdata  : 全部原始行情与数据输入库（仓内 data/ + data_csmar + 工作区 data/ +
             beijing/01_raw + qlib cn_data，逐库带 kind 标签）

输出（certalpha/data/manifests/）：
  fullcode_latest.json / fullcode_<hash16>.json
  rawdata_latest.json  / rawdata_<hash16>.json
  .full_manifest_journal.jsonl   断点续传日志（key,size,mtime_ns 复用）
  .full_manifest_status.json     进度（供看门狗/人工轮询）

hash：逐文件 sha256；清单 hash = sha256("\n".join(f"{sha} {key}" 已排序))。
"""
from __future__ import annotations
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail


import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(_ca_repo(''))
WS = Path(_ca_path('CERTALPHA_WS_ROOT', r"'ai挖掘因子'"))
MANIFEST_DIR = REPO / "data" / "manifests"
JOURNAL = MANIFEST_DIR / ".full_manifest_journal.jsonl"
STATUS = MANIFEST_DIR / ".full_manifest_status.json"

FULLCODE_EXCLUDE_DIRS = {
    ".git", ".venv", "node_modules", "__pycache__", ".runtime",
    "certalpha_runs", "data", "data_csmar",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "_locks_sandbox",  # 测试沙盒（tests/_locks_sandbox）：每次跑测试重建的时间戳件+账本，属运行产物
}
FULLCODE_EXCLUDE_EXTS = {".pyc", ".pyo"}

# (label, root, kind, exclude_dirs)
RAWDATA_ROOTS = [
    ("repo_data", REPO / "data", "行情原始+衍生缓存(仓内)", {"manifests"}),
    ("repo_data_csmar", REPO / "data_csmar", "CSMAR原始导出(仓内)", set()),
    ("repo_dt_cache", REPO / "dt_cache", "交易日历缓存", set()),
    ("ws_data", WS / "data", "行情/面板/缓存(工作区)", {"manifests"}),
    ("ws_beijing_01_raw", WS / "beijing_fin_ai_2026" / "01_raw", "北京赛原始输入", set()),
    ("qlib_cn_data", Path.home() / ".qlib" / "qlib_data" / "cn_data", "qlib A股日线bin", set()),
]

_lock = threading.Lock()
_journal_fh = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _win_long(p: Path) -> str:
    s = str(p)
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def _strip_long(s: str) -> str:
    return s[4:] if s.startswith("\\\\?\\") else s


def _load_journal() -> dict:
    j: dict = {}
    if JOURNAL.exists():
        with open(JOURNAL, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                j[rec["k"]] = rec
    return j


def _journal_append(rec: dict) -> None:
    global _journal_fh
    with _lock:
        if _journal_fh is None:
            _journal_fh = open(JOURNAL, "a", encoding="utf-8")
        _journal_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _journal_fh.flush()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(_win_long(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_fullcode():
    root = REPO
    for dirpath, dirnames, filenames in os.walk(_win_long(root)):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in FULLCODE_EXCLUDE_DIRS and not d.endswith(".egg-info")
        )
        for fn in sorted(filenames):
            if Path(fn).suffix.lower() in FULLCODE_EXCLUDE_EXTS:
                continue
            if fn in {"Thumbs.db", ".DS_Store"}:
                continue
            full = Path(_strip_long(os.path.join(dirpath, fn)))
            rel = full.relative_to(root).as_posix()
            yield "fullcode", rel, full


def iter_rawdata():
    for label, root, _kind, excl in RAWDATA_ROOTS:
        if not root.exists():
            print(f"[warn] missing root: {label} {root}", flush=True)
            continue
        for dirpath, dirnames, filenames in os.walk(_win_long(root)):
            dirnames[:] = sorted(d for d in dirnames if d not in excl)
            for fn in sorted(filenames):
                full = Path(_strip_long(os.path.join(dirpath, fn)))
                key = f"{label}:{full.relative_to(root).as_posix()}"
                yield "rawdata", key, full


def iter_ws():
    """整个 ai挖掘因子 工作区快照（排除本清单输出目录自身，防自引用）。"""
    out_resolved = str(MANIFEST_DIR).lower()
    for dirpath, dirnames, filenames in os.walk(_win_long(WS)):
        real_dir = _strip_long(dirpath)
        if os.path.normcase(os.path.abspath(real_dir)) == os.path.normcase(os.path.abspath(str(MANIFEST_DIR))):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(dirnames)
        for fn in sorted(filenames):
            full = Path(os.path.join(real_dir, fn))
            rel = full.relative_to(WS).as_posix()
            yield "workspace", f"ws:{rel}", full


def process(item, journal, stats):
    scope, key, path = item
    try:
        st = os.stat(_win_long(path))
    except OSError as e:
        return {"scope": scope, "key": key, "error": f"stat:{e}"}
    cached = journal.get(key)
    if cached and cached.get("size") == st.st_size and cached.get("mtime_ns") == st.st_mtime_ns:
        sha = cached["sha256"]
        reused = True
    else:
        try:
            sha = _sha256(path)
        except OSError as e:
            return {"scope": scope, "key": key, "error": f"read:{e}"}
        reused = False
        _journal_append({"k": key, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha})
    entry = {"key": key, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
    with _lock:
        stats["files"] += 1
        stats["bytes"] += st.st_size
        if reused:
            stats["reused"] += 1
        if stats["files"] % 250 == 0:
            _write_status(stats, "hashing")
    return {"scope": scope, "entry": entry}


def _write_status(stats, phase, note=""):
    elapsed = max(time.time() - stats["t0"], 1e-6)
    done_bytes = stats["bytes"]
    total_bytes = stats["total_bytes"]
    mbps = done_bytes / 1e6 / elapsed
    remain = max(total_bytes - done_bytes, 0)
    eta = remain / (done_bytes / elapsed) if done_bytes else None
    payload = {
        "phase": phase,
        "scope": stats["scope"],
        "files_done": stats["files"],
        "files_total": stats["total_files"],
        "bytes_done": done_bytes,
        "bytes_total": total_bytes,
        "reused_from_journal": stats["reused"],
        "elapsed_s": round(elapsed, 1),
        "mbps": round(mbps, 1),
        "eta_s": round(eta, 1) if eta is not None else None,
        "errors": stats["errors"],
        "note": note,
        "updated_at": _now(),
    }
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS)


def scan_only(items):
    total_files = len(items)
    total_bytes = 0
    for _s, _k, p in items:
        try:
            total_bytes += os.stat(_win_long(p)).st_size
        except OSError:
            pass
    return total_files, total_bytes


def run_scope(scope: str, args, journal: dict, gen_factory=None) -> dict:
    _GEN = {"fullcode": iter_fullcode, "rawdata": iter_rawdata, "workspace": iter_ws}
    gen = gen_factory() if gen_factory is not None else _GEN[scope]()
    items = list(gen)
    tf, tb = scan_only(items)
    stats = {"t0": time.time(), "scope": scope, "files": 0, "bytes": 0, "reused": 0,
             "errors": 0, "total_files": tf, "total_bytes": tb}
    print(f"[{scope}] files={tf} bytes={tb/1e9:.3f}GB journal_hits={sum(1 for i in items if journal.get(i[1]))}", flush=True)
    _write_status(stats, "hashing")
    entries = []
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(lambda it: process(it, journal, stats), items):
            if "error" in res:
                stats["errors"] += 1
                errors.append({"key": res["key"], "error": res["error"]})
            else:
                entries.append(res["entry"])
    entries.sort(key=lambda e: e["key"])
    h = hashlib.sha256("\n".join(f"{e['sha256']} {e['key']}" for e in entries).encode("utf-8")).hexdigest()
    payload = {
        "scope": scope,
        "generated_at": _now(),
        "generator": "scripts/make_full_manifest.py",
        "roots": (
            [{"root": str(REPO), "excludes": sorted(FULLCODE_EXCLUDE_DIRS | FULLCODE_EXCLUDE_EXTS)}]
            if scope == "fullcode"
            else ([{"root": str(WS), "excludes": [str(MANIFEST_DIR) + " (自引用)"],
                    "note": "全工作区快照；运行时目录会随使用漂移，复跑仅统计变化件"}]
                  if scope == "workspace"
                  else [{"label": lb, "root": str(rt), "kind": kd, "excludes": sorted(ex)}
                        for lb, rt, kd, ex in RAWDATA_ROOTS])
        ),
        "algorithm": "sha256(file bytes); manifest_hash = sha256(sorted '<file_sha> <key>' lines)",
        "n_files": len(entries),
        "total_bytes": sum(e["size"] for e in entries),
        "manifest_hash": h,
        "errors": errors,
        "entries": entries,
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for name in (f"{scope}_latest.json", f"{scope}_{h[:16]}.json"):
        (MANIFEST_DIR / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_status(stats, "done")
    print(f"[{scope}] DONE files={len(entries)} errors={len(errors)} hash={h[:16]} "
          f"elapsed={time.time()-stats['t0']:.1f}s mbps={stats['bytes']/1e6/max(time.time()-stats['t0'],1e-9):.0f}", flush=True)
    return {"scope": scope, "n_files": len(entries), "total_bytes": payload["total_bytes"],
            "manifest_hash": h, "errors": len(errors)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scopes", default="fullcode,rawdata")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="sanity: only first N files per scope")
    args = ap.parse_args()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    journal = _load_journal()
    print(f"journal entries={len(journal)} at {JOURNAL}", flush=True)
    results = []
    for scope in [s.strip() for s in args.scopes.split(",") if s.strip()]:
        if args.limit:
            base = iter_fullcode if scope == "fullcode" else iter_rawdata
            def limited(_orig=base, _n=args.limit):
                for i, x in enumerate(_orig()):
                    if i >= _n:
                        break
                    yield x
            results.append(run_scope(scope, args, journal, gen_factory=limited))
        else:
            results.append(run_scope(scope, args, journal))
        journal = _load_journal()  # 下一 scope 看到上一 scope 的 journal 记录
    summary = {"ok": all(r["errors"] == 0 for r in results), "results": results, "finished_at": _now()}
    (MANIFEST_DIR / "full_manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
