# -*- coding: utf-8 -*-
"""evidence_card_audit — 论文/网页证据卡逐字引用验证审计 (裁定顺序第 2 项, 零 LLM)。

对每条证据单元执行完整引用清单 (evidence_units.CITATION_CHECKS):

    quote 是原文连续子串      (quote_located + quote_verified: sha 锚 + 连续切片)
  + 页码或字符区间            (locator)
  + 原文文件 SHA              (source_sha, 64hex)
  + URL / DOI / arXiv / 本地来源 (source_url)
  + 市场 / 频率 / 样本期 / 股票池 (market, frequency, sample_period, population)
  + 主张类型与局限条件        (claim_type ∈ CLAIM_TYPES, limitations ≥1)
  + 来源级非 S5               (tier_eligible)

citation_status:
    machine_verified       全通过 → 可作正式理论证据 (仍受 source_tier 约束)
    needs_human_review     结构可定位但元数据缺项 → 按令文**只能作探索性上下文**
    failed                 quote 未落原文 / S5 / 主张类型非法 → 不得作证据

用法:
    .venv/Scripts/python.exe scripts/evidence_card_audit.py --evidence units.jsonl \\
        [--text-store texts.json]   # texts.json = {paper_id: 正文}, 用于 sha+切片复核
    .venv/Scripts/python.exe scripts/evidence_card_audit.py --evidence units.json
exit 0=全部 machine_verified; 2=存在非 machine_verified (fail-closed); 1=输入错误
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from certalpha.evidence_units import (CITATION_CHECKS, from_dict,  # noqa: E402
                                      read_jsonl, verify_citation)


def _load_units(path: str) -> list:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if path.endswith(".jsonl"):
        return read_jsonl(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("evidence 文件须为 dict 或 list[dict]")
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="证据卡逐字引用验证审计")
    ap.add_argument("--evidence", required=True, help="证据单元 JSON/JSONL")
    ap.add_argument("--text-store", default="", help="{paper_id: 正文} 用于逐字复核")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    try:
        units = _load_units(args.evidence)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"[evidence_card_audit] 输入错误: {e}", file=sys.stderr)
        return 1

    texts: dict = {}
    if args.text_store:
        try:
            with open(args.text_store, encoding="utf-8") as f:
                texts = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[evidence_card_audit] text-store 错误: {e}", file=sys.stderr)
            return 1

    dist = {"machine_verified": 0, "needs_human_review": 0, "failed": 0}
    rows = []
    for i, raw in enumerate(units):
        if not isinstance(raw, dict):
            dist["failed"] += 1
            rows.append({"i": i, "citation_status": "failed",
                         "failed": ["non_dict_row"], "quote_verify": ""})
            continue
        try:
            u = from_dict(raw)
        except TypeError as e:
            dist["failed"] += 1
            rows.append({"i": i, "citation_status": "failed",
                         "failed": [f"schema: {e}"], "quote_verify": ""})
            continue
        text = texts.get(u.paper_id) or texts.get(u.paper_id.split(":")[-1]) or ""
        rep = verify_citation(u, text or None)
        dist[rep["citation_status"]] += 1
        rows.append({"i": i, "evidence_id": u.evidence_id,
                     "paper_id": u.paper_id, "source_tier": u.source_tier,
                     "claim_type": u.claim_type,
                     "citation_status": rep["citation_status"],
                     "failed": rep["failed"], "quote_verify": u.quote_verify})

    n = len(rows)
    bad = dist["needs_human_review"] + dist["failed"]
    if not args.quiet:
        for r in rows:
            mark = {"machine_verified": "OK  ", "needs_human_review": "REVIEW",
                    "failed": "FAIL"}[r["citation_status"]]
            print(f"[{mark}] #{r['i']} {r.get('evidence_id') or '-'} "
                  f"tier={r.get('source_tier', '?')} "
                  f"claim={r.get('claim_type', '?')} "
                  f"failed={','.join(r['failed']) or '-'}")
    print(f"[evidence_card_audit] n={n} machine_verified="
          f"{dist['machine_verified']} needs_human_review={dist['needs_human_review']} "
          f"failed={dist['failed']}")
    if n and not dist["machine_verified"] and bad == n:
        print("[evidence_card_audit] 无任何条目通过引用验证 → 全部只能作探索性上下文")
    # 汇总 JSON (供 CI/下游读取)
    print(json.dumps({"n": n, "checks": list(CITATION_CHECKS), **dist},
                     ensure_ascii=False))
    if n == 0:
        print("[evidence_card_audit] 空输入 fail-closed", file=sys.stderr)
        return 1
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
