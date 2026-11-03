#!/usr/bin/env python3
"""build_campaign_bundle.py — 打包 v2 因子挖掘全量跑批脚本。

输出: 自包含 zip, 上传云平台后解压到 certalpha 项目根即可运行。

用法:
  .venv\\Scripts\\python.exe scripts/build_campaign_bundle.py --out bundle.zip
"""

import argparse
import hashlib
import os
import zipfile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # certalpha 项目根

MANIFEST = [
    # 管线脚本
    ("scripts/v2_campaign_chain.py", True),
    ("scripts/v2_search_compare.py", True),
    ("scripts/go_v2_campaign.sh", False),
    # 协议文件
    ("profiles/pku_certalpha/factor_lab_validation_protocol_v2.json", True),
    ("profiles/pku_certalpha/factor_lab_protocol_v1.json", True),
    # 依赖
    ("certalpha/factor_search/v2_runner.py", True),
    ("certalpha/factor_search/static_checks.py", True),
]


def build_bundle(out_path: str) -> str:
    sha = hashlib.sha256()
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_path, check_hash in MANIFEST:
            src = os.path.join(BASE, rel_path)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Missing required file: {src}")
            with open(src, "rb") as f:
                data = f.read()
            if check_hash:
                sha.update(data)
            zf.writestr(rel_path, data)
            print(f"  + {rel_path} ({len(data)} bytes)")

    sha_hex = sha.hexdigest()[:16]
    manifest_path = out_path.replace(".zip", "_manifest.json")
    import json
    with open(manifest_path, "w") as f:
        json.dump({
            "bundle": os.path.basename(out_path),
            "files": [r for r, _ in MANIFEST],
            "sha16": sha_hex,
            "size": os.path.getsize(out_path),
        }, f, indent=2)
    print(f"\n  bundle sha16={sha_hex}")
    print(f"  manifest: {manifest_path}")
    return sha_hex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="v2_campaign_bundle.zip")
    args = ap.parse_args()
    build_bundle(args.out)
    print(f"\nDone: {args.out}")


if __name__ == "__main__":
    main()