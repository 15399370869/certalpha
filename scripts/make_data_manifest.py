"""生成数据版本清单 (P0-9) — 让 HS300 快照可被审计/可复现.

扫描 exp_data 目录, 输出 MANIFEST.json:
    generated_at, cache_dir, file_count, total_bytes,
    date_min, date_max, per_file[{code,size_bytes,rows,date_min,date_max}],
    manifest_hash (对 文件名:大小 的稳定哈希, 改任一文件即变)

用法:
    python scripts/make_data_manifest.py
    python scripts/make_data_manifest.py --cache-dir /path/to/exp_data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha._paths import CACHE_DIR

META_FILES = {"csi300_codes.csv", "fetch_status.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    args = ap.parse_args()
    cache = Path(args.cache_dir)
    if not cache.exists():
        print(f"缓存目录不存在: {cache}")
        sys.exit(2)

    per_file = []
    total_bytes = 0
    g_min, g_max = None, None
    pd = __import__("pandas")
    for fp in sorted(cache.glob("*.csv")):
        if fp.name in META_FILES:
            continue
        # 双 schema: 新浪源列名 "date", EM 源列名 "日期"
        df = None
        for col in ("date", "日期"):
            try:
                df = pd.read_csv(fp, usecols=[col])
                break
            except Exception:
                continue
        if df is None or df.empty:
            continue
        dcol = df.columns[0]
        total_bytes += fp.stat().st_size
        dmin = str(df[dcol].min())
        dmax = str(df[dcol].max())
        per_file.append({
            "code": fp.stem,
            "size_bytes": fp.stat().st_size,
            "rows": int(len(df)),
            "date_min": dmin,
            "date_max": dmax,
        })
        g_min = dmin if g_min is None else min(g_min, dmin)
        g_max = dmax if g_max is None else max(g_max, dmax)

    manifest_hash, content_hashes = _aggregate_content_hash(cache, per_file)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cache_dir": str(cache),
        "file_count": len(per_file),
        "total_bytes": total_bytes,
        "date_min": g_min,
        "date_max": g_max,
        "manifest_hash": manifest_hash,
        "per_file": per_file,
        "content_hashes": content_hashes,
    }
    out = cache / "MANIFEST.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已生成 {out}")
    print(f"  文件数={manifest['file_count']} 总字节={manifest['total_bytes']:,} "
          f"区间={g_min}~{g_max} hash={manifest_hash[:16]}")


def _aggregate_content_hash(cache: Path, per_file: list[dict]) -> tuple[str, dict]:
    """E-09 修正: 对每个数据文件 sha256(文件内容), 再按 (相对路径, 内容hash) 聚合。

    旧实现只 hash code:size:rows —— 内容被替换(同大小同行数)可绕过。
    返回 (聚合hash, {code: content_sha256})。
    """
    agg = hashlib.sha256()
    content_hashes: dict[str, str] = {}
    for pf in per_file:
        fp = cache / f"{pf['code']}.csv"
        if not fp.exists():
            continue
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        content_hashes[pf["code"]] = h.hexdigest()
        agg.update(f"{pf['code']}:{h.hexdigest()}\n".encode())
    return agg.hexdigest(), content_hashes


if __name__ == "__main__":
    main()
