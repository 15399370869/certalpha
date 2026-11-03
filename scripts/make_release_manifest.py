"""P2-3: 统一发布 manifest —— 一键生成 code/data/protocol/requirements 指纹 + 复现命令.

解决"代码包/数据包/文档包分离交付, 版本无法对应"的问题:
release_manifest.json 把四者指纹 + 复现命令钉在一起, 审阅者可据此
核对代码包 ↔ 数据包 ↔ 协议 ↔ 依赖的一致性, 并一键复现。

用法:
    python scripts/make_release_manifest.py
产出:
    data/manifests/release_manifest.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha._paths import CACHE_DIR, RUNS_DIR
from certalpha.manifests import code_manifest_hash, data_manifest_hash


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def latest_campaign_protocol() -> dict:
    """取最新严格 campaign summary 的 protocol_hash/campaign_id/certificate_title。"""
    s = Path(RUNS_DIR) / "d3_confirmation" / "summary.json"
    if not s.exists():
        return {}
    try:
        d = json.loads(s.read_text(encoding="utf-8"))
        return {k: d.get(k, "") for k in
                ("certificate_title", "profile", "protocol_hash",
                 "campaign_id", "code_manifest_hash", "data_manifest_hash",
                 "label_timing", "generated_at")}
    except Exception:  # noqa: BLE001
        return {}


def main() -> None:
    reqs = Path(__file__).resolve().parents[1] / "requirements.lock"
    campaign = latest_campaign_protocol()
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code_hash": code_manifest_hash() or "",
        "data_hash": data_manifest_hash(CACHE_DIR) or "",
        "protocol_hash": campaign.get("protocol_hash", ""),
        "python_version": sys.version.split()[0],
        "dependencies_hash": file_sha1(str(reqs)) if reqs.exists() else "",
        "command": (
            "python scripts/make_code_manifest.py && "
            "python tests/run_all.py"),
        # 兼容旧字段(向下兼容)
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code_manifest_hash": code_manifest_hash() or "",
        "data_manifest_hash": data_manifest_hash(CACHE_DIR) or "",
        "requirements_lock_hash": file_sha1(str(reqs)) if reqs.exists() else "",
        "campaign": campaign,
        "reproduce_command": (
            "python scripts/make_code_manifest.py && "
            "python tests/run_all.py"),
        "note": ("P2-3 统一发布指纹: 代码包/数据包/协议/依赖四者钉在一起; "
                 "command 只做公开回归。holdout 确证禁止写入一键复现命令，"
                 "必须经预注册合同、一次性授权和独立 worker。"),
    }
    out_dir = Path(CACHE_DIR).parent / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "release_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"release manifest → {out}")
    print(json.dumps(manifest, ensure_ascii=False, indent=1)[:800])


if __name__ == "__main__":
    main()
