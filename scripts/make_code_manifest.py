"""生成代码 manifest (P0 任务 4) — certalpha/*.py 的不可覆盖指纹.

产出:
  data/manifests/code_<hash16>.json   完整文件清单 + sha256
  data/manifests/code_manifest_latest.json   指针(最新一次)

用法:
    python scripts/make_code_manifest.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.manifests import ensure_code_manifest, code_manifest_hash
from certalpha._paths import CODE_MANIFEST_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", default=str(Path(__file__).resolve().parents[1] / "certalpha"))
    args = ap.parse_args()
    pkg = Path(args.pkg_dir)
    if not pkg.exists():
        print(f"包目录不存在: {pkg}")
        sys.exit(2)
    payload = ensure_code_manifest(pkg)
    h = code_manifest_hash()
    print(f"已生成 code manifest → {CODE_MANIFEST_DIR}/code_{h[:16]}.json")
    print(f"  文件数={payload['n_files']} hash={h}")


if __name__ == "__main__":
    main()
