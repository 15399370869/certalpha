#!/usr/bin/env python
"""限时测绘整个 ai挖掘因子 工作区：分顶层目录计时，统计文件数/字节数。

输出：
  $TMPDIR/ws_walk_status.json   进度（每 1000 件刷新）
  data/manifests/.ws_walk_stats.json  最终结果（per_top 分项 + 总计 + 各顶层耗时）

只读，不跳过任何目录（含 .git/.venv/node_modules/runs）。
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


import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WS = Path(_ca_path('CERTALPHA_WS_ROOT', r"'ai挖掘因子'"))
OUT = Path(__file__).resolve().parent.parent / "data" / "manifests" / ".ws_walk_stats.json"
STATUS = Path(os.environ.get("TMPDIR", ".")) / "ws_walk_status.json"


def win(p: str) -> str:
    return p if p.startswith("\\\\?\\") else "\\\\?\\" + p


def walk_one(root: Path) -> tuple[int, int]:
    files = bytes_ = 0
    for dirpath, dirnames, filenames in os.walk(win(str(root))):
        for fn in filenames:
            files += 1
            try:
                bytes_ += os.lstat(os.path.join(dirpath, fn)).st_size
            except OSError:
                pass
    return files, bytes_


def main() -> int:
    t_all = time.time()
    entries = sorted(os.listdir(str(WS)), key=str.lower)
    per_top = {}
    root_files = root_bytes = 0
    print(f"top-level entries: {len(entries)}", flush=True)
    for i, name in enumerate(entries):
        p = WS / name
        t0 = time.time()
        if p.is_dir():
            try:
                f, b = walk_one(p)
            except OSError as e:
                per_top[name] = {"error": str(e)}
                print(f"[{i+1}/{len(entries)}] {name}: ERROR {e}", flush=True)
                continue
        else:
            try:
                f, b = 1, p.stat().st_size
            except OSError:
                f, b = 0, 0
            root_files += f
            root_bytes += b
        dt = time.time() - t0
        per_top[name] = {"files": f, "bytes": b, "walk_s": round(dt, 1),
                         "files_per_s": round(f / dt, 1) if dt > 0 else None}
        print(f"[{i+1}/{len(entries)}] {name}: {f} files, {b/1e9:.3f}GB, {dt:.1f}s", flush=True)
        STATUS.write_text(json.dumps({
            "phase": "walking", "done": i + 1, "total": len(entries), "current": name,
            "elapsed_s": round(time.time() - t_all, 1),
            "files_so_far": sum(v.get("files", 0) for v in per_top.values()) + root_files,
            "bytes_so_far": sum(v.get("bytes", 0) for v in per_top.values()) + root_bytes,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False), encoding="utf-8")
    total_f = sum(v.get("files", 0) for v in per_top.values()) + root_files
    total_b = sum(v.get("bytes", 0) for v in per_top.values()) + root_bytes
    result = {
        "root": str(WS),
        "walked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t_all, 1),
        "total_files": total_f,
        "total_bytes": total_b,
        "root_level_files": root_files,
        "root_level_bytes": root_bytes,
        "per_top": per_top,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    STATUS.write_text(json.dumps({"phase": "done", **{k: result[k] for k in
                     ("elapsed_s", "total_files", "total_bytes")}}, ensure_ascii=False), encoding="utf-8")
    print(f"WALK DONE files={total_f} bytes={total_b/1e9:.3f}GB elapsed={result['elapsed_s']}s -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
