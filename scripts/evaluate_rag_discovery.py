"""Paired, local-only evidence retrieval probes. Run python -m scripts.evaluate_rag_discovery."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from certalpha._paths import NOTES_DIR
from certalpha.rag_discovery import VERSION, source_family
from certalpha.rag_evidence import get_index, build_evidence_packet

# Development probes written from report titles. Keep separate from regression labels.
PROBES = (
    ("time series cross-validation", "ht_kb/ht14.md"),
    ("genetic programming stock selection", "ht_kb/ht21.md"),
    ("backtest overfitting CSCV", "ht_kb/ht22.md"),
    ("causal inference", "ht_kb/ht30.md"),
    ("convolutional neural network stock selection", "ht_kb/ht15.md"),
    ("recurrent neural network", "ht_kb/ht09.md"),
    ("high frequency deep learning", "gf_kb/gf05.md"),
    ("基本面因子模型 深度学习增强", "gf_kb/gf02.md"),
    ("技术分析 真假序列识别", "ht_kb/ht24.md"),
    ("气象监测火星地表温度", ""),
    ("完全虚构星际能源采矿", ""),
)


def evaluate(index, cases):
    index_docs = {c.doc for c in index.chunks}
    rows = []
    for case in cases:
        expected = case["expected_docs"]
        if any(doc not in index_docs for doc in expected):
            raise ValueError(f"Target missing from snapshot: {expected}")
        row = dict(case)
        for method in ("fusion", "discovery"):
            start = perf_counter()
            packet = build_evidence_packet(case["query"], index, top_k=4, include_weak=True,
                                           fusion=True, discovery=method == "discovery")
            elapsed = round((perf_counter()-start)*1000, 2)
            docs = packet["retrieved_docs"]
            rank = next((i for i, doc in enumerate(docs, 1) if doc in expected), None)
            families = set(map(source_family, expected))
            for item in packet["entries"]:
                raw = (Path(index.notes_dir) / item["doc"]).read_bytes().decode("utf-8")
                for frag in item["fragments"]:
                    if raw[frag["char_start"]:frag["char_end"]] != frag["text"]:
                        raise ValueError(f"Quote mismatch: {item['doc']}")
                if item.get("caution_excerpt") and item["caution_excerpt"] not in raw:
                    raise ValueError(f"Caution not found: {item['doc']}")
            row[method] = dict(docs=docs, rank=rank, ms=elapsed,
                               family_hit=bool(families.intersection(map(source_family, docs))),
                               duplicates=len(docs)-len(set(map(source_family, docs))),
                               cautions=sum(bool(e.get("caution_excerpt")) for e in packet["entries"]))
        rows.append(row)
    metrics = {}
    for method in ("fusion", "discovery"):
        positives = [r[method] for r in rows if r["expected_docs"]]
        negatives = [r[method] for r in rows if not r["expected_docs"]]
        metrics[method] = dict(
            positives=len(positives), hits=sum(bool(p["rank"]) for p in positives),
            family_hits=sum(p["family_hit"] for p in positives),
            mrr4=round(mean(1/p["rank"] if p["rank"] else 0 for p in positives), 4) if positives else None,
            negatives=len(negatives), refused=sum(not p["docs"] for p in negatives),
            duplicates=sum(r[method]["duplicates"] for r in rows),
            cautions=sum(r[method]["cautions"] for r in rows),
            median_ms=median(r[method]["ms"] for r in rows))
    return dict(metrics=metrics, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=Path("certalpha_runs/rag_eval_v1/seed.jsonl"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seeds = [json.loads(s) for s in args.seed.read_text(encoding="utf-8").splitlines() if s.strip()]
    probes = [dict(query=q, expected_docs=[target] if target else []) for q, target in PROBES]
    ix = get_index(str(NOTES_DIR), literature_only=True)
    start = perf_counter()
    _ = ix.concept_index
    result = dict(version=VERSION, corpus_version=ix.corpus_version,
                  documents=len({c.doc for c in ix.chunks}), chunks=len(ix.chunks),
                  concept_build_ms=round((perf_counter()-start)*1000, 2),
                  top_k=4, regression=evaluate(ix, [s for s in seeds if s.get("labeled") is True]),
                  title_probes=evaluate(ix, probes))
    for name in ("regression", "title_probes"):
        print(name, result[name]["metrics"])
        for r in result[name]["cases"]:
            print(r["query"], r["fusion"]["rank"], r["discovery"]["rank"], r["discovery"]["docs"])
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
