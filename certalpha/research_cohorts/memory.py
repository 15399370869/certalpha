"""V2.22. Cross-study refutations are scoped to a frozen development contract."""
from collections import defaultdict
from ..research_contract import GATE
from ..search_evidence_journal import digest
from . import DEVELOPMENT,POLICY

VERSION="cohort-failures/v1"


def decisive(row):
    """No memory from a missing observation or an isolated estimate below the hurdle."""
    status = row["decision"]["status"]
    if status!="discard":
        return None
    if row["style"]["reason"]=="style_replica":
        return "replica"
    costs=row["costs"]
    if costs.get("upper_bp",float("inf")) < GATE.min_net_gain*1e4:
        return "net_upper_below_gate"
    for name,check in row["controls"].items():
        scenarios=[s for s in check.get("scenarios",[]) if s["extra_bp"]==POLICY["stress_bp"]]
        if len(scenarios)==2 and all(not s["locked"] and s.get("high_bp",float("inf"))<GATE.min_net_gain*1e4
                                     for s in scenarios):
            return "dominated_by_"+name
    ic=row.get("signed_halves")
    if ic and max(ic)<0 and row["gate"]["reason"]=="ic_guard_failed":
        return "negative_both_halves"
    return None


def record(trial,origin):
    """Explicit allowlist, no outcomes or paths from independent checks."""
    rows=trial["rows"]
    if tuple(r["bucket"] for r in rows)!=DEVELOPMENT:
        raise ValueError("non-development data in failure memory")
    causes=[dict(group=r["bucket"],reason=why) for r in rows if (why:=decisive(r))]
    passing=sum(r["decision"]["status"]=="keep" for r in rows)
    if passing:
        verdict="counterevidence"
    elif len(causes)>=2:
        verdict="refuted"
    else:
        return None
    return dict(source=origin,candidate_id=trial["candidate_id"],mechanism=trial["idea"]["mechanism"],
                identity=trial["idea"]["identity"],rank_hash=trial["rank_hash"],status=verdict,
                evidence=causes if not passing else [])


def export(scope,origin,trials):
    items={}
    for trial in trials:
        item=record(trial,origin)
        if item is not None:
            # Duplicate seeds or overlapping arms count once per tested formula.
            k=item["identity"]
            if k not in items or item["status"]=="counterevidence":
                items[k]=item
    return dict(schema=VERSION,scope=scope,source=origin,groups=list(DEVELOPMENT),items=list(items.values()))


class FailureMemory:
    def __init__(self,scope,snapshots=()):
        self.scope=scope
        self.ast,self.ranks={},{}
        self.alerts=defaultdict(set)
        blocks={}
        safe=set()
        for data in snapshots:
            if data["schema"]!=VERSION or data["scope"]!=scope or data["groups"]!=list(DEVELOPMENT):
                raise ValueError("failure memory contract mismatch")
            for r in data["items"]:
                if r["source"]!=data["source"] or r["status"] not in ("refuted","counterevidence"):
                    raise ValueError("invalid refutation source")
                keys=(("ast",r["identity"]),("rank",r["rank_hash"]))
                if r["status"]=="counterevidence":
                    safe.update(keys)
                    continue
                groups={x["group"] for x in r["evidence"]}
                if len(groups)<2 or not groups.issubset(DEVELOPMENT):
                    raise ValueError("insufficient refutation evidence")
                blocks.setdefault(r["identity"],r)
        for r in blocks.values():
            if ("ast",r["identity"]) in safe or ("rank",r["rank_hash"]) in safe:
                continue
            ref={k:r[k] for k in ("source","candidate_id","mechanism","evidence")}
            self.ast[r["identity"]]=ref
            self.ranks[r["rank_hash"]]=ref
            self.alerts[r["mechanism"]].add(r["identity"])

    def check(self,identity,rank_hash=None):
        if identity in self.ast:
            return dict(match="equivalent_formula",**self.ast[identity])
        if rank_hash is not None and rank_hash in self.ranks:
            return dict(match="same_development_ranks",**self.ranks[rank_hash])
        return None

    def caution(self,mechanism):
        # Similar names and windows alone are never a hard exclusion.
        return len(self.alerts.get(mechanism,()))>=2

    def binding(self):
        return dict(scope=self.scope,blocked=len(self.ast),key=digest([self.ast,self.ranks]))
