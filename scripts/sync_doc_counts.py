"""sync_doc_counts — 从 manifest 自动渲染文档口径 (R5 修复).

从 code_manifest_latest.json / test_count.json / 数据 MANIFEST.json 读取
权威数字(模块数/测试文件数/断言数/code+data hash/生成时间), 用正则替换
各 markdown 文档中的计数口径, 消除 142/16 等手填残留。

用法:
    python scripts/sync_doc_counts.py

铁律: 文档中的测试数/模块数/hash 一律由 manifest 自动生成, 禁止手填。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha._paths import (PKG_DIR, CACHE_DIR, CODE_MANIFEST_DIR,
                              CODE_MANIFEST_LATEST, PROJECT_ROOT)

DOCS = [
    Path(PROJECT_ROOT) / "README.md",
    Path(PROJECT_ROOT) / "docs" / "SUBMISSION.md",
    Path(PROJECT_ROOT) / "docs" / "VERIFICATION.md",
    Path(PKG_DIR) / "SUBMISSION.md",
    Path(PROJECT_ROOT) / "certalpha_验收报告.md",
]


def _load_facts() -> dict:
    latest = json.loads(Path(CODE_MANIFEST_LATEST).read_text(encoding="utf-8"))
    # n_files 在具体 manifest 文件里(LATEST 只存 hash+path 指针)
    code_detail = {}
    code_path = latest.get("path")
    if code_path and Path(code_path).exists():
        code_detail = json.loads(Path(code_path).read_text(encoding="utf-8"))
    # C1: 隔离清单优先; 共享 legacy 兜底读且显式告警 (doc 计数须注明口径来源)。
    tc_p = Path(CODE_MANIFEST_DIR) / "test_count.json"
    try:
        from certalpha.test_manifest import manifest_path as _mp
        _iso = _mp(create=False)
        if _iso.is_file():
            tc_p = _iso
        elif tc_p.is_file():
            print(f"[warn] 仅 legacy 共享清单可用 (隔离未生成): {tc_p}")
    except Exception:  # noqa: BLE001
        pass
    tc = json.loads(tc_p.read_text(encoding="utf-8"))
    dm = json.loads((Path(CACHE_DIR) / "MANIFEST.json").read_text(encoding="utf-8"))
    return {
        "n_modules": code_detail.get("n_files", "?"),
        "code_hash": str(latest.get("hash", ""))[:12],
        "n_test_files": tc.get("files", "?"),
        "n_passed": tc.get("passed", "?"),
        "n_total": tc.get("total", "?"),
        "data_hash": str(tc.get("data_manifest_hash", ""))[:12],
        "generated_at": tc.get("generated_at", ""),
        "n_data_files": dm.get("file_count", "?"),
    }


# (正则, 替换模板). 按顺序应用, 覆盖所有计数口径措辞。
RULES = [
    (re.compile(r"\b\d+\s*个功能模块"), "{n_modules} 个功能模块"),
    (re.compile(r"\b\d+\s*个独立脚本测试"), "{n_total} 项独立脚本测试"),
    (re.compile(r"\b\d+\s*项独立脚本测试"), "{n_total} 项独立脚本测试"),
    (re.compile(r"\b\d+\s*项测试"), "{n_total} 项测试"),
    (re.compile(r"\b\d+\s*个独立脚本"), "{n_test_files} 个独立脚本"),
    (re.compile(r"全套\s*\d+/\d+\s*测试通过"), "全套 {n_passed}/{n_total} 测试通过"),
    (re.compile(r"\b\d+/\d+\s*(PASS|通过|全绿)"), "{n_passed}/{n_total}"),
]


def main() -> int:
    facts = _load_facts()
    print("manifest 事实:")
    for k, v in facts.items():
        print(f"  {k} = {v}")

    for doc in DOCS:
        if not doc.exists():
            print(f"  [skip] {doc} 不存在")
            continue
        text = doc.read_text(encoding="utf-8")
        orig = text
        for rx, tpl in RULES:
            text = rx.sub(tpl.format(**facts), text)
        if text != orig:
            doc.write_text(text, encoding="utf-8")
            print(f"  [更新] {doc.name}")
        else:
            print(f"  [不变] {doc.name}")
    print("\n同步完成。请人工复核语义(如'16 个功能模块'是否确应改为模块数)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
