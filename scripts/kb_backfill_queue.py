# -*- coding: utf-8 -*-
"""kb_backfill_queue — ht_kb/gf_kb 来源回填与升级队列 (裁定顺序第 4 项, 零 LLM)。

裁定口径: 不一次性人工补完全部材料, 按使用频率排序优先补:
    被高频检索 → 被 LLM 多次引用 → 已生成候选 → 候选在 mine/select 表现较好 → 优先人工补来源
回填成功后才允许 `S4 → S3 (INSTITUTIONAL_RESEARCH_VERIFIED)`; 回填记录写
`data/kb_source_backfills.jsonl`, 必须 publisher + (url 或 document_sha256) 才生效。

排序 = 上述优先级的**字典序**(先看检索频率, 并列才看引用, 再看候选、看表现),
不是加权和 —— 权重会被人调, 字典序不会偷偷改变裁定的先后次序。
信号缺数据时如实记 0 (不编造代理指标), 队列可随证据积累重复运行。

用法:
    .venv/Scripts/python.exe scripts/kb_backfill_queue.py                # 生成队列
    .venv/Scripts/python.exe scripts/kb_backfill_queue.py --verify      # 回填升级核验
    .venv/Scripts/python.exe scripts/kb_backfill_queue.py --usage-root DIR [--usage-root DIR2]
exit 0=成功; 1=输入错误; 2=--verify 发现非法回填记录(不生效的记录)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from certalpha._paths import NOTES_DIR  # noqa: E402
from certalpha.kb_rag import (BACKFILL_NAME, META_NAME, ST_LOCAL,  # noqa: E402
                              _valid_backfill, build_source_meta,
                              load_backfills)

DEFAULT_USAGE_ROOTS = (NOTES_DIR,
                       os.path.join(REPO, "certalpha_runs"))
QUEUE_NAME = "kb_backfill_queue.jsonl"
_REGISTRY_NAME = "hypothesis_registry.jsonl"
_USAGE_EXTS = (".md", ".txt", ".json", ".jsonl", ".log")


def _iter_usage_files(roots) -> list:
    out = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in (".git", "__pycache__", "rag_pdfs")]
            for fn in filenames:
                if fn.endswith(_USAGE_EXTS):
                    out.append(os.path.join(dirpath, fn))
    return out


def measure_usage(meta_docs: dict, roots) -> dict:
    """使用信号: digest 引用 `出处 <doc>::` = 被检索; 正文提及 <doc> = 被引用。
    无痕迹 → 0 (如实, 不造代理指标)。"""
    sig = {d: {"retrieval_hits": 0, "reference_mentions": 0} for d in meta_docs}
    doc_names = sorted(meta_docs, key=len, reverse=True)
    for path in _iter_usage_files(roots):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if "出处" not in text and "/" not in text:
            continue
        for d in doc_names:
            if f"出处 {d}::" in text:
                sig[d]["retrieval_hits"] += text.count(f"出处 {d}::")
            elif d in text:                      # 提及(非本文件)
                if os.path.basename(path) != os.path.basename(d):
                    sig[d]["reference_mentions"] += text.count(d)
    return sig


def measure_registry(meta_docs: dict, notes_dir: str) -> dict:
    """登记表信号: LLM 引用 / 已生成候选 / mine·select 表现。无表 → 全 0。"""
    out = {d: {"llm_citations": 0, "candidates_generated": 0,
               "mine_ok": 0, "select_ok": 0} for d in meta_docs}
    path = os.path.join(notes_dir, _REGISTRY_NAME)
    if not os.path.exists(path):
        return out
    titles = {d: (meta_docs[d].get("doc", "").rsplit("/", 1)[-1]) for d in meta_docs}
    try:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    except (OSError, json.JSONDecodeError):
        return out
    for row in rows:
        blob = " ".join(str(row.get(k, "")) for k in
                        ("url", "doc_title", "hypothesis_id"))
        for d, base in titles.items():
            hit = bool(blob) and (base in blob or d in blob
                                  or base.rsplit(".", 1)[0] in blob)
            if not hit:
                continue
            out[d]["llm_citations"] += 1
            if row.get("expression"):
                out[d]["candidates_generated"] += 1
            if row.get("evidence_status") == "VERIFIED_THEORY_CANDIDATE":
                out[d]["mine_ok"] += 1
            if row.get("theory_tier") in ("T4", "T5"):
                out[d]["select_ok"] += 1
    return out


def build_queue(meta: dict, roots, notes_dir: str) -> list:
    """候选 = S4/LOCAL_UNVERIFIED_RESEARCH (裁定兜底档); 按裁定优先级字典序排。"""
    usage = measure_usage(meta["docs"], roots)
    reg = measure_registry(meta["docs"], notes_dir)
    rows = []
    for d, m in meta["docs"].items():
        if m["source_status"] != ST_LOCAL:
            continue
        hints = m.get("backfill_hint") or {}
        ready = int(bool(hints.get("publisher_seen")))
        row = {"rank": 0, "doc": d,
               "source_tier": m["source_tier"],
               "source_status": m["source_status"],
               "evidence_eligible": m["evidence_eligible"],
               "document_sha256": m["document_sha256"],
               **usage.get(d, {}), **reg.get(d, {}),
               "backfill_ready": ready,
               "hint_publisher": hints.get("publisher_seen", ""),
               "hint_date": m.get("publication_date", ""),
               "hint_pdf": hints.get("pdf_or_source_file", ""),
               "hint_url": hints.get("url_seen", ""),
               "backfilled": bool(m.get("backfill"))}
        row["priority"] = [row["retrieval_hits"], row["llm_citations"],
                           row["candidates_generated"],
                           row["mine_ok"] + row["select_ok"],
                           row["reference_mentions"], row["backfill_ready"]]
        rows.append(row)
    # 裁定优先级字典序 (高在前), 同分按 doc 名保证确定性
    rows.sort(key=lambda r: (tuple(r["priority"]), r["doc"]), reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def verify_upgrades(meta: dict) -> tuple:
    """回填核验: 合法记录 → S4/S3 升级生效; 非法记录不生效 (fail-closed)。"""
    backfills = load_backfills(meta["notes_dir"])
    upgraded, invalid = [], []
    for doc, rec in sorted(backfills.items()):
        if _valid_backfill(rec):
            m = meta["docs"].get(doc)
            ok = m and m["source_status"] == "INSTITUTIONAL_RESEARCH_VERIFIED"
            upgraded.append({"doc": doc, "now_tier": (m or {}).get("source_tier"),
                             "now_status": (m or {}).get("source_status"),
                             "upgrade_effective": bool(ok)})
        else:
            invalid.append({"doc": doc, "record": rec,
                            "why": "缺 publisher 或 (url/document_sha256) 或 tier!=S3"})
    return upgraded, invalid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KB 来源回填队列")
    ap.add_argument("--notes-dir", default=NOTES_DIR)
    ap.add_argument("--usage-root", action="append", default=[],
                    help="使用痕迹扫描根 (可重复); 缺省=NOTES_DIR+certalpha_runs")
    ap.add_argument("--out", default="", help="缺省 <notes-dir>/" + QUEUE_NAME)
    ap.add_argument("--verify", action="store_true", help="回填升级核验模式")
    ap.add_argument("--top", type=int, default=15, help="打印前 N 名")
    args = ap.parse_args(argv)

    try:
        meta = build_source_meta(args.notes_dir)
    except OSError as e:
        print(f"[backfill_queue] 输入错误 fail-closed: {e}", file=sys.stderr)
        return 1

    if args.verify:
        upgraded, invalid = verify_upgrades(meta)
        n_s3 = sum(1 for m in meta["docs"].values()
                   if m["source_status"] == "INSTITUTIONAL_RESEARCH_VERIFIED")
        print(f"[backfill_queue] 回填记录={len(upgraded) + len(invalid)} "
              f"生效升级={len(upgraded)} 非法记录={len(invalid)} "
              f"全库 S3/已核验={n_s3}")
        for u in upgraded:
            print(f"  [UP] {u['doc']} → {u['now_tier']}/{u['now_status']} "
                  f"effective={u['upgrade_effective']}")
        for iv in invalid:
            print(f"  [REJECT] {iv['doc']}: {iv['why']}", file=sys.stderr)
        print(json.dumps({"backfills": len(upgraded) + len(invalid),
                          "upgraded": len(upgraded),
                          "invalid": len(invalid),
                          "s3_verified_total": n_s3}, ensure_ascii=False))
        return 2 if invalid else 0

    roots = args.usage_root or list(DEFAULT_USAGE_ROOTS)
    rows = build_queue(meta, roots, args.notes_dir)
    if not rows:
        print("[backfill_queue] 队列为空 (无 S4/LOCAL_UNVERIFIED_RESEARCH 文档)",
              file=sys.stderr)
        return 1
    out = args.out or os.path.join(args.notes_dir, QUEUE_NAME)
    try:
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[backfill_queue] 写盘失败: {e}", file=sys.stderr)
        return 1
    ready = sum(1 for r in rows if r["backfill_ready"])
    used = sum(1 for r in rows if r["priority"][0] or r["priority"][1])
    print(f"[backfill_queue] n={len(rows)} 有使用痕迹={used} "
          f"可低成本回填(已有机构线索)={ready} → {out}")
    print("[backfill_queue] 排序=裁定字典序(检索→引用→候选→表现→提及→线索)")
    for r in rows[:args.top]:
        print(f"  #{r['rank']:>3} {r['doc']}  pri={r['priority']} "
              f"hint=({r['hint_publisher'] or '-'},{r['hint_date'] or '-'})")
    print(json.dumps({"n": len(rows), "with_usage": used,
                      "backfill_ready": ready}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
