# -*- coding: utf-8 -*-
"""kb_source_meta — 全库 KB 文档统一来源元数据生成器 (§12.3 第 1 项, 用户裁定 2026-10-10)。

输出 data/kb_source_meta.json, 每篇文档固定字段:

    doc / source_tier / source_status / source_url / local_origin /
    publisher / publication_date / document_sha256 / evidence_eligible

其中 ht_kb/gf_kb 等**无来源行、URL、发布机构、发布日期或原件哈希**的研究底稿:

    source_tier     = S4
    source_status   = LOCAL_UNVERIFIED_RESEARCH
    evidence_eligible = false

裁定口径 (能力边界):
    允许  RAG 检索 / 显式标注的探索性灵感上下文 / 生成 EXPLORATORY_IDEA_ONLY
    禁止  单独支撑可信理论 / 进 VERIFIED / 用于实证数字·结论·引文 / 作正式卡唯一理论依据
升级  只能由 data/kb_source_backfills.jsonl 的合法回填记录升
      S3 / INSTITUTIONAL_RESEARCH_VERIFIED (须 publisher + url 或 document_sha256)

用法:
    .venv/Scripts/python.exe scripts/kb_source_meta.py            # 生成并打印分布
    .venv/Scripts/python.exe scripts/kb_source_meta.py --check    # 只校验(不写盘)
exit 0=成功; 1=输入错误; 2=校验不通过 (--check)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from certalpha.kb_rag import META_NAME, build_source_meta  # noqa: E402
from certalpha._paths import NOTES_DIR  # noqa: E402

_REQUIRED = {"doc", "source_tier", "source_status", "source_url", "local_origin",
             "publisher", "publication_date", "document_sha256", "evidence_eligible"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KB 统一来源元数据生成")
    ap.add_argument("--notes-dir", default=NOTES_DIR)
    ap.add_argument("--out", default="", help="缺省 <notes-dir>/" + META_NAME)
    ap.add_argument("--check", action="store_true", help="只校验不写盘")
    args = ap.parse_args(argv)

    try:
        meta = build_source_meta(args.notes_dir)
    except OSError as e:
        print(f"[kb_source_meta] 输入错误 fail-closed: {e}", file=sys.stderr)
        return 1

    # 自校验: 字段齐全 / sha 64hex / evidence_eligible 与 tier 一致 / 兜底口径生效
    bad = []
    n_local = 0
    for doc, m in meta["docs"].items():
        miss = _REQUIRED - set(m)
        if miss:
            bad.append(f"{doc}: 缺字段 {sorted(miss)}")
        sha = m.get("document_sha256", "")
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            bad.append(f"{doc}: document_sha256 非法")
        if m["evidence_eligible"] != (m["source_tier"] in ("S1", "S2", "S3")):
            bad.append(f"{doc}: evidence_eligible 与 tier 不一致")
        if m["source_tier"] == "S4" and m["evidence_eligible"]:
            bad.append(f"{doc}: S4 不得 evidence_eligible=true")
        if m["source_status"] == "LOCAL_UNVERIFIED_RESEARCH" and m["source_tier"] != "S4":
            bad.append(f"{doc}: LOCAL_UNVERIFIED_RESEARCH 必须配 S4")
        if m["source_status"] == "SELF_GENERATED" and m["source_tier"]:
            bad.append(f"{doc}: SELF_GENERATED 不得带 S 级")

    print(f"[kb_source_meta] docs={meta['n_docs']} "
          f"backfills={meta['n_backfills']} "
          f"evidence_eligible={meta['n_evidence_eligible']}")
    print(f"[kb_source_meta] distribution={json.dumps(meta['distribution'], ensure_ascii=False)}")
    if bad:
        for b in bad[:20]:
            print(f"[kb_source_meta] ✗ {b}", file=sys.stderr)
        print(f"[kb_source_meta] 校验失败 {len(bad)} 项 fail-closed", file=sys.stderr)
        return 2

    if args.check:
        print("[kb_source_meta] 校验通过 (--check 未写盘)")
        return 0

    out = args.out or os.path.join(args.notes_dir, META_NAME)
    try:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
    except OSError as e:
        print(f"[kb_source_meta] 写盘失败: {e}", file=sys.stderr)
        return 1
    print(f"[kb_source_meta] 写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
