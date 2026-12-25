"""Replay the frozen phase-three retrieval questions against the guarded route."""
from collections import Counter
from statistics import median
from time import perf_counter

from certalpha._paths import NOTES_DIR
from certalpha.rag_evidence import get_index
from certalpha.rag_neural import LocalSearch
from certalpha.rag_phase4 import ROOT, rc, save
from scripts.evaluate_rag_phase3 import OUT


class MeasuredSearch(LocalSearch):
    reranked = False

    def _rank(self, query, k):
        self.reranked = True
        return super()._rank(query, k)


def measure():
    import torch
    torch.set_num_threads(4)
    original = rc.read(OUT / "ranking.json")
    search = MeasuredSearch(get_index(str(NOTES_DIR)))
    if original["corpus"] != search.index.corpus_version or original["models"] != search.hashes:
        raise ValueError("语料或模型变化，请单独登记")
    cases = []
    for row in original["cases"]:
        search.reranked = False
        start = perf_counter()
        docs = search.guarded_documents(row["query"])
        elapsed = round((perf_counter() - start) * 1000, 1)
        if docs[:1] != row["discovery"]["docs"][:1]:
            raise ValueError("首位或拒答与原始基线不一致 " + row["query"])
        targets = row["targets"]
        group = "refusal" if targets == [] else row["group"]
        hit = (bool(set(docs).intersection(targets)) if targets else
               None if targets is None else not docs)
        cases.append(dict(group=group, query=row["query"], targets=targets, docs=docs,
                          ms=elapsed, hit=hit, reranked=search.reranked))
        print(len(cases), group, elapsed, hit, flush=True)
    summary = {group: dict(total=n, hits=sum(r["hit"] for r in cases if r["group"] == group)
                           if group != "blind" else None)
               for group, n in Counter(r["group"] for r in cases).items()}
    summary.update(median_ms=median(r["ms"] for r in cases),
                   reranked=sum(r["reranked"] for r in cases))
    return dict(original=rc.digest(OUT/"ranking.json"), corpus=search.index.corpus_version,
                code=rc.digest(rc.ROOT/"certalpha/rag_neural.py"), models=search.hashes,
                vectors=search.cache_stats, summary=summary, cases=cases)


if __name__ == "__main__":
    target = ROOT / "ranking.json"
    if target.exists():
        raise FileExistsError(target)
    data = measure()
    save(target, data)
    print(data["summary"])
