"""Development-only novelty checks. Frozen historical checks never update the search."""
from collections import Counter
from dataclasses import dataclass, replace
import math

import pandas as pd

from .economic_hypotheses import HYPOTHESES, context_expression
from .factor_diagnostics import H, K
from .factor_repair import CONDITIONS, Formula, execute
from .mechanism_stress import Tape, baskets, interval, portfolio
from .research_contract import GATE
from .research_v210 import overlap
from .research_v214 import Composer, POLICY as PREVIOUS
from .search_evidence_journal import digest


VERSION = "v2.15"
POLICY = dict(PREVIOUS, novelty="prior_roots_and_retained_single_or_blend_top20",
              controls="remove_one_rank_leg_or_condition_and_check_rank_sum", extra_bp=10, entries=[1,2],
              bootstrap=dict(block=4, draws=5000, seed=214, lower=.025),
              no_terminal_locks=True, feedback="defer_refuted_recipe_and_balance_sides")
FALSIFIER = ("开发期单式或合成 Top20 与根式或已保留版本平均重合达到 90% 即淘汰。"
             "交互及状态加权须在加费和加费延迟情景下，对每个单独成分均增加至少 5 bp。"
             "排名乘积还须以同一标准超过两项排名简单相加的结果。"
             "样本不足、期末未退出或增量区间下界未过零均暂缓。")
WEIGHTS = ("quiet", "active", "stable", "volatile")


@dataclass(frozen=True)
class _Control(Formula):
    """Only built from registered expressions. Use the interaction's PIT rank mask."""
    raw: str = ""
    mechanism = "interaction:control"

    def expression(self):
        return self.raw


def components(f):
    """Remove one input before smoothing. Keep downstream transforms and the trend blend."""
    key = getattr(f, "mechanism", "")
    result = {}
    if key.startswith("source_"):
        from .research_v218 import NEW
        raw = NEW[key].rival.format(w=f.window,lag=f.window+5)
        # Keep report coverage and warm-up identical where the rival needs fewer inputs.
        match = f"+0*({f.expression()})"
        result["simpler"] = _Control(f.family,f.window,f.smooth,f.condition,f.curve,raw+match)
        if "rpt_cnt_3m" in f.expression():
            second = ("-ts_mean(amount/(ts_mean(amount,20)+1),{w})" if key=="source_attention"
                      else "ts_mean(rpt_cnt_3m,{w})")
            result["other_leg"] = _Control(f.family,f.window,f.smooth,f.condition,f.curve,
                                           second.format(w=f.window)+match)
    if key.startswith("interaction:"):
        _, driver, context, side, *timing = key.split(":")
        left = HYPOTHESES[driver].expression.format(w=f.window, lag=f.window+5)
        right = context_expression(context, side, *timing)
        for name, expr in (("driver", left), ("context", right)):
            result[name] = _Control(f.family, f.window, f.smooth, f.condition, f.curve, f"rank({expr})")
        result["additive"] = _Control(f.family, f.window, f.smooth, f.condition, f.curve,
                                      f"rank({left})+rank({right})")
        if timing:
            result["static"] = replace(f, mechanism=key.rsplit(":",1)[0])
    if f.condition in WEIGHTS:
        # This modifier is applied AFTER smoothing. Test it on its own unsmoothed scale.
        expr = CONDITIONS[f.condition]
        if f.condition in ("quiet", "stable"):
            expr = f"-({expr})"
        result["unweighted"] = replace(f, condition="none")
        result["weight"] = _Control(f.family, curve=f.curve, raw=expr)
    return result


def _score(period, f):
    return execute(f, period.panel, period.eligible, period.data).loc[period.ix]


def single_targets(score):
    return {
        str(date.date()): sorted(map(str, row.nlargest(K).index))
        for date, row in score.iloc[:-H:H].iterrows() if row.count() >= K}


def measure(period, formula, *, historical=False, profile=None):
    """Record full matched paths for replay. No outcome-dependent control selection."""
    score = _score(period, formula)
    refs = components(formula)
    proof = dict(controls={k:f.code() for k,f in refs.items()}, paths={})
    if profile is not None:
        proof["exposure"] = profile(period, score)
    if not historical:
        proof["single"] = single_targets(score)
    if not refs:
        return proof
    tape = Tape.from_panel(period.test)
    for key, leg in {"joint":formula, **refs}.items():
        s = score if key == "joint" else _score(period, leg)
        if key in ("simpler", "other_leg"):
            # The price-only rival can lose listings that have no previous close.
            # A difference in investable names must not be credited to the new signal.
            mismatch = score.iloc[:-H:H].notna().ne(s.iloc[:-H:H].notna())
            if mismatch.any().any():
                proof["paths"][key] = None
                proof.setdefault("support_mismatch", {})[key] = int(mismatch.sum().sum())
                continue
        combo = (s + period.base)/2
        if (combo.iloc[:-H:H].count(axis=1) < K).any():
            proof["paths"][key] = None
            continue
        targets = baskets(combo, K)
        paths = {}
        for entry in POLICY["entries"]:
            nav = portfolio(tape, targets, entry=entry, extra_bp=POLICY["extra_bp"])
            paths[str(entry)] = dict(net=nav.net.to_dict(), locked=int(nav.locked.iloc[-1]))
        proof["paths"][key] = paths
    return proof


def comparisons(formula, schedule, proof):
    """Validate all legs, dates and locks, then recompute paired block intervals."""
    expected = {k:f.code() for k,f in components(formula).items()}
    paths = proof["paths"]
    if proof["controls"] != expected or set(paths) != ({"joint", *expected} if expected else set()):
        raise ValueError("incorrect ablation controls")
    mismatch = proof.get("support_mismatch", {})
    if not isinstance(mismatch,dict) or any(
            k not in ("simpler","other_leg") or k not in paths or paths[k] is not None
            or type(count) is not int or count<=0 for k,count in mismatch.items()):
        raise ValueError("invalid support mismatch")
    dates = list(schedule)
    entries = [str(e) for e in POLICY["entries"]]
    for leg in paths.values():
        if leg is None:
            continue
        if set(leg) != set(entries):
            raise ValueError("missing execution scenario")
        for item in leg.values():
            if (sorted(item["net"]) != dates or type(item["locked"]) is not int or item["locked"] < 0
                    or any(type(x) not in (int,float) or not math.isfinite(x) or x <= -1
                           for x in item["net"].values())):
                raise ValueError("invalid component evidence")
    rows = []
    for ref in expected:
        for entry in entries:
            row = dict(ref=ref, entry=int(entry), status="insufficient", reason="thin")
            if ref in mismatch:
                row.update(reason="stock_support_differs",unmatched=mismatch[ref])
            if len(dates)>=GATE.min_pairs and paths["joint"] is not None and paths[ref] is not None:
                a, b = paths["joint"][entry], paths[ref][entry]
                stats = interval([a["net"][d]-b["net"][d] for d in dates])
                row.update(**stats, locked=a["locked"]+b["locked"])
                if row["locked"]:
                    row.update(reason="locked")
                elif stats["mean_bp"] < GATE.min_net_gain*1e4:
                    row.update(status="discard", reason="below_minimum")
                elif stats["low_bp"] <= 0:
                    row.update(reason="uncertain")
                else:
                    row.update(status="keep", reason="supported")
            rows.append(row)
    return rows


def _path(targets, dates):
    if not set(targets) <= set(dates) or any(
            len(v)!=K or sorted(set(v))!=v for v in targets.values()):
        raise ValueError("invalid exposure fingerprint")
    return {d:frozenset(v) for d,v in targets.items()}


def decide(base, formula, schedule, proof, *, peers=None, blended=None):
    if base["status"] != "keep":
        if proof is not None:
            raise ValueError("unexpected novelty evidence")
        return base
    if not proof:
        raise ValueError("missing novelty evidence")
    checks = comparisons(formula, schedule, proof)
    nearest = {}
    unknown = False
    duplicate = False
    if peers is not None:
        for kind, targets in (("single",proof["single"]), ("blend",blended)):
            own = _path(targets, schedule)
            best = None
            for cid, pair in peers.items():
                rate = overlap(own, pair[kind], len(schedule))
                if rate is None:
                    unknown = True
                    continue
                duplicate |= rate*100 >= POLICY["similarity_pct"]
                if best is None or rate > best:
                    best = rate
                    nearest[kind] = dict(peer=cid, overlap=float(rate))
    result = dict(base, novelty=dict(nearest=nearest, checks=checks, incomplete=unknown))
    if duplicate:
        result.update(status="discard", reason="duplicate_exposure")
    elif any(c["status"]=="discard" for c in checks):
        result.update(status="discard", reason="component_not_beaten")
    elif unknown or any(c["status"]=="insufficient" for c in checks):
        result.update(status="insufficient", reason="novelty_inconclusive")
    return result


def audit_evidence(period, formula, root, chosen, decision, *, profile=None):
    def curves(item):
        return {k:{str(d.date()):float(x) for d,x in item[k].items()} for k in ("ic","composite_ic")}
    proof = measure(period, formula, historical=True, profile=profile) if decision["status"]=="keep" else None
    return dict(root=curves(root), chosen=curves(chosen), schedule=list(period.schedule), proof=proof,
                dates=[str(period.start.date()),str(period.end.date())])


def replay_audit(row, data, formula, dates, *, judge_proof=decide):
    from .autonomous_research import judge
    schedule = data["schedule"]
    if dates!=data["dates"] or not schedule or sorted(set(schedule)) != schedule:
        raise ValueError("invalid audit schedule")

    def restore(key, net):
        curves = data[key]
        if (set(curves)!={"ic","composite_ic"} or not set(net)<=set(schedule)
                or any(not dates[0]<=d<=dates[1] for d in [*schedule,*curves["ic"],*curves["composite_ic"]])):
            raise ValueError("invalid historical evidence")
        return dict(schedule=pd.Index(schedule), net=pd.Series(net,dtype=float),
                    **{k:pd.Series(v,dtype=float) for k,v in curves.items()})

    root = restore("root",row["baseline_net"])
    chosen = restore("chosen",row["net"])
    base = judge(root,root,chosen)
    expected = judge_proof(base,formula,schedule,data["proof"])
    if formula==Formula(formula.family):
        expected.update(status="unchanged" if base["status"]!="insufficient" else "insufficient",
                        reason="no_child_retained")
    if digest(expected)!=digest(row["audit"]):
        raise ValueError("historical novelty verdict mismatch")


class Falsifier(Composer):
    profile = None
    decide = staticmethod(decide)

    def __init__(self, tasks, budget):
        super().__init__(tasks,budget)
        self.peers = {}
        self.calendar215 = None
        self.refuted = set()
        self.context_count = Counter()
        self.screened = {}

    def register(self, cid, schedule, single, blend):
        dates = list(schedule)
        if self.calendar215 is None:
            self.calendar215 = dates
        if dates != self.calendar215:
            raise ValueError("inconsistent novelty calendar")
        self.peers[cid] = dict(single=_path(single, dates), blend=_path(blend, dates))

    def guard(self, base, child, schedule, proof, blended):
        if list(schedule) != self.calendar215:
            raise ValueError("inconsistent novelty calendar")
        return self.decide(base, child, schedule, proof, peers=self.peers, blended=blended)

    def recipe_priority(self, recipe, priority):
        # Prioritize less explored states. Do not regenerate a rejected recipe at another window.
        if recipe in self.refuted:
            return None
        return (self.context_count[recipe.split(":",2)[2]], *priority)

    def observe(self, task, proposal, result):
        super().observe(task,proposal,result)
        cid = result["candidate_id"]
        key = self.by_id.get(cid, "")
        if key.startswith("interaction:"):
            self.context_count[":".join(key.split(":")[2:4])] += 1
        decision = result.get("decision", {})
        if "novelty" not in decision:
            return
        self.screened[cid] = decision
        if decision["status"] == "keep":
            self.register(cid, result["schedule"], result["novelty_evidence"]["single"], result["targets"])
        elif (key.startswith("interaction:") and decision["status"] == "discard"
              and any(c["status"]=="discard" and c["ref"] in ("driver","context","additive")
                      for c in decision["novelty"]["checks"])):
            self.refuted.add(key)

    def stats(self):
        stats = super().stats()
        decisions = list(self.screened.values())
        stats["novelty"] = dict(screened=len(decisions), reasons=dict(Counter(
            d["reason"] for d in decisions)), deferred=sorted(self.refuted),
            contexts=dict(self.context_count), component_tests=sum(
                len(d["novelty"]["checks"]) for d in decisions))
        return stats
