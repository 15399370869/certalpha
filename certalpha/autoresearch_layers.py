"""Independent diagnostics on completed studies only. Never consumed by search or admission."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd

from .bounded_factor_research import compare
from .factor_diagnostics import BUY, SELL, H, K, daily_rank_ic
from .factor_repair import Formula, execute, restore_formula
from .research_contract import GATE
from .search_evidence_journal import digest

SCHEMA = "certalpha.layers/v1"
WIDTHS = (K, 50)


def returns(score, z, width):
    """Same execution as factor_diagnostics.simulate, parametrized by basket size."""
    ranks = score.iloc[:-H:H].rank(axis=1, ascending=False, method="first")
    picks = ranks.le(width).to_numpy()
    d = z.test
    buy = (d["open"].gt(0) & d["is_tradable"].eq(1) & d["flag_limit_up"].eq(0))
    sell = d["is_tradable"].eq(1) & d["flag_limit_down"].eq(0)
    held = picks & buy.iloc[1:1+len(ranks)*H:H].fillna(False).to_numpy(dtype=bool)
    exit_ok = sell.iloc[H::H].fillna(False).to_numpy(dtype=bool)
    r = z.labels[H].iloc[:-H:H].to_numpy(dtype=float)
    valid = (picks.sum(axis=1) == width) & ~(held & (~exit_ok | ~np.isfinite(r))).any(axis=1)
    net = np.where(held, r - BUY - (1+r)*SELL, 0.).sum(axis=1) / width
    return pd.Series(net, index=z.schedule)[valid]


def evaluate(z, formula):
    raw = execute(formula, z.panel, z.eligible, z.data).loc[z.ix]
    result = {}
    for name, scores in (("single", raw), ("blend", (raw+z.base)/2)):
        ic = daily_rank_ic(scores, z.labels[H]).dropna()
        result[name] = {k: dict(schedule=z.schedule, ic=ic, net=returns(scores, z, k)) for k in WIDTHS}
    return result


def enough(n, total):
    return n >= max(GATE.min_pairs, math.ceil(GATE.min_coverage*total))


def contrast(root, parent, child):
    """Each layer has its own eligible dates. Estimate the effect on their intersection."""
    metrics = {}
    for name in ("single", "blend"):
        legs = [x[name] for x in (root, parent, child)]
        layer = {}
        for k in WIDTHS:
            status, reason, stats = compare(GATE, *(x[k] for x in legs))
            ic = child[name][k]["ic"]
            layer[str(k)] = dict(status=status, reason=reason, rank_ic=float(ic.mean()) if len(ic) else None,
                                 **stats)
        metrics[name] = layer
    if not root["single"][K]["schedule"].equals(root["blend"][K]["schedule"]):
        raise ValueError("unaligned execution schedules")
    metrics["matched"] = {}
    for k in WIDTHS:
        pairs = pd.concat([x[name][k]["net"] for name in ("single","blend")
                           for x in (root,child)], axis=1).dropna()
        n = len(pairs)
        total = len(root["single"][k]["schedule"])
        effect = dict(n_pairs=n, n_scheduled=total, enough=enough(n,total))
        if n:
            single = float((pairs.iloc[:,1]-pairs.iloc[:,0]).mean())
            blend = float((pairs.iloc[:,3]-pairs.iloc[:,2]).mean())
            effect.update(single=single, blend=blend, change=blend-single)
        metrics["matched"][str(k)] = effect
    return metrics


def check_path(series, ledger):
    if set(series.index) != set(ledger) or any(
        not math.isclose(float(v), ledger[d], abs_tol=1e-10, rel_tol=0) for d,v in series.items()
    ):
        raise ValueError("Top20 path differs from original journal")


def build(directory, summary, get_period):
    primary = "single" if summary["protocol"].get("contract_version")=="v2.13" else "blend"
    results, formulas, parents = {}, {}, {}
    with (directory/"events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            p = event["payload"]
            cid = p.get("candidate_id")
            if event["kind"] == "PROPOSAL" and p.get("formula"):
                f = restore_formula(p["formula"])
                if f.code() != p["code"]:
                    raise ValueError("formula mismatch")
                formulas[cid] = f
                parents[cid] = next(iter(p["parent_candidates"]), None)
            if event["kind"] == "RESULT" and p["status"] == "EVALUATED":
                if p["ast_hash"] != formulas[cid].identity:
                    raise ValueError("formula identity mismatch")
                results[cid] = p["net"]
    records = {}
    dev = get_period(summary["protocol"]["search"])
    calc = lru_cache(maxsize=None)(lambda f: evaluate(dev, f))
    for cid, ledger in results.items():
        f = formulas[cid]
        child = calc(f)
        check_path(child[primary][K]["net"], ledger)
        if cid.endswith("/0"):
            continue
        root = cid.split("/")[0]+"/0"
        pid = parents[cid]
        if pid not in results or root not in results or formulas[root] != Formula(f.family):
            raise ValueError("missing baseline or parent")
        records[cid] = dict(parent=pid, code=f.code(), ast=f.identity,
                            dev=contrast(calc(formulas[root]),calc(formulas[pid]),child))
    calc.cache_clear()
    audit = get_period(summary["audit"])
    hist = lru_cache(maxsize=None)(lambda f: evaluate(audit, f))
    for row in summary["rows"]:
        cid = row["candidate_id"]
        f = formulas[cid]
        if f != restore_formula(row["formula"]):
            raise ValueError("selection mismatch")
        root, chosen = hist(Formula(f.family)), hist(f)
        check_path(root[primary][K]["net"],row["baseline_net"])
        check_path(chosen[primary][K]["net"],row["net"])
        if not cid.endswith("/0"):
            records[cid]["audit"] = contrast(root,root,chosen)
    return dict(schema=SCHEMA, id=directory.name, tail=summary["tail"], rows=records,
                search=summary["protocol"]["search"], audit=summary["audit"],
                universe=summary["protocol"]["source"]["universe"], verified_paths=len(results)+2*len(summary["rows"]),
                scorer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def review_file(directory):
    return directory.parent/"autoresearch_layers"/(directory.name+".json")


def read_review(directory, tail):
    path = review_file(directory)
    if not path.exists():
        return None
    try:
        wrapper = json.loads(path.read_bytes())
        data = wrapper["data"]
        if (data["id"] == directory.name and data["tail"] == tail and data["schema"] == SCHEMA
                and digest(data) == wrapper["digest"]):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"error":"invalid_layer_evidence"}

