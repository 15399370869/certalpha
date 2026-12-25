"""Read-only replay of v4 archives, including optional portfolio recomputation."""
import argparse
from collections import Counter
from statistics import median

from certalpha import factor_choice_chat as chat
from certalpha.rag_phase4 import ROOT, rc, fingerprint
from certalpha.rag_phase4_report import build, verify
from scripts.evaluate_rag_phase3 import OUT


def verify_ranking():
    old = rc.read(OUT / "ranking.json")
    ranking = rc.read(ROOT / "ranking.json")
    cache = rc.read(ROOT / "cache_run.json")
    if (ranking["original"] != rc.digest(OUT / "ranking.json")
            or ranking["code"] != rc.digest(rc.ROOT / "certalpha/rag_neural.py")
            or ranking["models"] != old["models"] or ranking["corpus"] != old["corpus"]
            or cache["version"] != ranking["corpus"] or not cache["identical"]):
        raise ValueError("检索对照版本或向量记录不一致")
    rows = ranking["cases"]
    totals, hits = Counter(), Counter()
    for row, prior in zip(rows, old["cases"], strict=True):
        targets = prior["targets"]
        group = "refusal" if targets == [] else prior["group"]
        docs = row["docs"]
        hit = None if targets is None else bool(set(targets).intersection(docs)) if targets else not docs
        if (row["query"] != prior["query"] or row["group"] != group or row["targets"] != targets
                or row["hit"] != hit or len(docs) > 4 or docs[:1] != prior["discovery"]["docs"][:1]):
            raise ValueError("查询、命中或首位保护统计不符")
        totals[group] += 1
        hits[group] += int(bool(hit))
    summary = {k: dict(total=v, hits=None if k == "blind" else hits[k]) for k, v in totals.items()}
    summary.update(median_ms=median(r["ms"] for r in rows), reranked=sum(r["reranked"] for r in rows))
    if summary != ranking["summary"]:
        raise ValueError("检索汇总不一致")
    print("retrieval", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="重算历史持仓、成本和截面指标")
    args = parser.parse_args()
    verify()
    verify_ranking()
    plan, results = chat.records()
    if args.recompute and fingerprint(build()) != fingerprint(results):
        raise ValueError("逐日回算与存档不一致")
    counts = Counter()
    for slot, row in zip(plan["slots"], results["attempts"], strict=True):
        if row["id"] != slot["id"]:
            raise ValueError("提案错位")
        if not row["formula"]:
            counts[row["stage"]] += 1
            continue
        note = chat.intent_note(slot["topic"], row["terms"])
        counts[note or "符合新草稿的主方向与窗口"] += 1
        print(row["id"], row["formula"], note or "符合", row["refs"])
    print("事后检查", dict(counts))


if __name__ == "__main__":
    main()
