"""V2.13: standalone Top20 discovery; no trend or breadth diagnostics in search."""
from functools import lru_cache
import numpy as np
import pandas as pd

from .bounded_factor_research import compare
from .factor_diagnostics import H, simulate, daily_rank_ic, describe
from .factor_repair import Formula, execute, neutralize
from .research_contract import GATE
from .search_evidence_journal import digest

VERSION = "v2.13"
POLICY = dict(objective="single_top20", feedback="standalone_only", selection="last_keep",
              review="frozen_only", secondary=["single_top50","blend_top20","blend_top50"])
FALSIFIER = (f"单因子 Top20 相对父式与根式的五日扣费增量均须达到 {GATE.min_net_gain*10000:g} bp，"
             f"单式 RankIC 须为正且下降不超过 {GATE.max_ic_loss:g}。配对不足时不作结论。")


def judge(root, parent, child):
    status, reason, stats = compare(GATE, root, parent, child)
    if "parent_ic_delta" in stats:
        stats["ic_up_net_down"] = stats["parent_ic_delta"] > 0 > stats["parent_net_delta"]
    return dict(status=status, reason=reason, **stats)


class SinglePeriod:
    """Use the original point-in-time panel, eligibility, labels and execution simulator."""
    def __init__(self, period):
        self.start, self.end, self.neutral = period.start, period.end, period.neutral
        self._period = period
        self.evaluate = lru_cache(maxsize=256)(self._evaluate)

    def _evaluate(self, formula):
        p = self._period
        signal = execute(formula,p.panel,p.eligible,p.data).loc[p.ix]
        y = p.labels[H]
        curves = {str(h):daily_rank_ic(signal,label) for h,label in p.labels.items()}
        raw = curves[str(H)]
        ic = raw.dropna()
        if ic.empty or not np.isfinite(ic).all():
            raise ValueError("no usable signed IC")
        net, picks, trading = simulate(signal,p.test,y)
        groups = {name:{side:describe(daily_rank_ic(signal.where(mask),y))
                        for side,mask in (("low",ranks.le(.5)),("high",ranks.gt(.5)))}
                  for name,ranks in p.groups.items()}
        neutral = None
        if p.neutral:
            neutral = describe(daily_rank_ic(neutralize(signal,p.test["industry"],p.test["log_market_cap"]),y))
        diag = dict(horizons={k:describe(v) for k,v in curves.items()}, standalone=describe(raw),
                    early=describe(raw.iloc[:len(raw)//2]), late=describe(raw.iloc[len(raw)//2:]),
                    groups=groups, neutral_ic=neutral, trading=trading)
        return dict(ic=ic, net=net, schedule=p.schedule, diagnostics=diag, picks=picks,
                    single_schedule=list(p.schedule))


def audit_evidence(root, chosen):
    def series(leg):
        return {str(d.date()):float(x) for d,x in leg["ic"].items()}
    return dict(schedule=list(root["schedule"]), baseline_ic=series(root), chosen_ic=series(chosen))


def replay(events, protocol, rows):
    """Recompute every keep/discard, not just the chain of claims about decisions."""
    if (protocol.get("design") != POLICY or not protocol.get("stop_policy")
            or protocol["gate"] != {k:getattr(GATE,k) for k in
                                  ("min_pairs","min_coverage","min_net_gain","max_ic_loss")}
            or protocol["pool_admitted"] or protocol["independent_validation"]):
        raise ValueError("unrecognized standalone search policy")
    def leg(schedule, net, values):
        cal = pd.Index(schedule)
        if not cal.is_unique or not cal.is_monotonic_increasing:
            raise ValueError("invalid execution calendar")
        return dict(schedule=cal,net=pd.Series(net,dtype=float).sort_index(),
                    ic=pd.Series(values,dtype=float).sort_index())
    results, proposals = {}, {}
    selected = {r["task"]:r for r in rows}
    checked = 0
    for event in events:
        kind, p = event["kind"], event["payload"]
        cid = p.get("candidate_id")
        if kind == "PROPOSAL":
            proposals[cid] = p
        if kind == "RESULT" and p["status"]=="EVALUATED":
            task, index = cid.split("/")
            prop = proposals[cid]
            vals = {v["date"]:v["value"] for v in p["daily_ic"]}
            if (len(vals)!=len(p["daily_ic"]) or "composite" in p["diagnostics"]
                    or any(v["fold_id"]!="development" for v in p["daily_ic"])):
                raise ValueError("invalid standalone evidence")
            x = leg(p["single_schedule"],p["net"],vals)
            if index=="0":
                base = Formula(task.split("-")[0])
                if (base.identity!=p["ast_hash"] or base!=Formula(**prop["formula"])
                        or judge(x,x,x)["status"]=="insufficient"):
                    raise ValueError("invalid standalone baseline")
            else:
                expected = judge(results[task+"/0"],results[prop["parent_candidates"][0]],x)
                if digest(expected)!=digest(p["decision"]):
                    raise ValueError("standalone decision mismatch")
                checked += 1
            results[cid] = x
        if kind == "AUDIT":
            row = selected[p["task"]]
            a = p["single_evidence"]
            root = leg(a["schedule"],p["baseline_net"],a["baseline_ic"])
            chosen = leg(a["schedule"],p["net"],a["chosen_ic"])
            expected = judge(root,root,chosen)
            if cid.endswith("/0"):
                expected.update(status="unchanged" if expected["status"]!="insufficient" else "insufficient",
                                reason="no_child_retained")
            if digest(expected)!=digest(p["audit"]) or any(p[k]!=v for k,v in row.items()):
                raise ValueError("standalone audit mismatch")
    return dict(single_decisions=checked)

def contract(*args):
    from .research_contract import contract as base
    claim = base(*args)
    claim["expected"]["metric"] = "single_top20_net_delta"
    claim["falsifier"] = FALSIFIER
    return claim


def verify_contract(proposal, outcome, parent, child, lead, source, model, version):
    from .research_contract import verdict
    expected = contract(parent,child,proposal["edit"],lead,proposal["hypothesis"],source,model,version)
    if (digest(expected)!=digest(proposal.get("contract")) or proposal["code"]!=child.code()
            or proposal["falsifier"]!=FALSIFIER):
        raise ValueError("inconsistent standalone contract")
    if outcome["status"]=="EVALUATED" and (
            child.identity!=outcome["ast_hash"] or verdict(outcome["decision"])!=outcome.get("test")):
        raise ValueError("inconsistent standalone test")

