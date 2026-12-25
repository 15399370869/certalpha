"""Shared gates for every search arm. No validation input reaches the chooser."""
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import math
import numpy as np
from ..factor_diagnostics import H
from ..research_contract import GATE
from ..search_evidence_journal import digest
from . import POLICY,DEVELOPMENT
from .diagnosis import Analyst,compare_stress,diagnose,stress_path,winners
from .hypotheses import signal,rank_fingerprint,supported


@dataclass
class Tested:
    evidence: dict
    single: np.ndarray
    blend: np.ndarray


def match_rate(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=POLICY["top"]:
        raise ValueError("unaligned basket histories")
    good=(a[:,0]>=0)&(b[:,0]>=0)
    if good.sum()<max(GATE.min_pairs,math.ceil(len(good)*GATE.min_coverage)):
        return None
    return float((a[good,:,None]==b[good,None,:]).any(axis=2).mean())


def nearest(tested,peers):
    value={}
    for layer in ("single","blend"):
        best=None
        missing=[]
        for key,ref in peers.items():
            rate=match_rate(getattr(tested,layer),getattr(ref,layer))
            if rate is None:
                missing.append(key)
            elif best is None or rate>best["overlap"]:
                best=dict(id=key,overlap=rate)
        value[layer]=dict(nearest=best,unknown=missing)
    return value


def verdict(proof,peers):
    gate=proof["gate"]
    if not supported(proof["event_support"]):
        return dict(status="insufficient",reason="event_coverage")
    if gate["status"]!="keep":
        return dict(status=gate["status"],reason=gate["reason"])
    if any(x["nearest"] and x["nearest"]["overlap"]>=POLICY["similarity"] for x in peers.values()):
        return dict(status="discard",reason="duplicate")
    if proof["style"]["status"]!="keep":
        return dict(status=proof["style"]["status"],reason=proof["style"]["reason"])
    statuses={x["status"] for x in proof["controls"].values()}
    if "discard" in statuses:
        return dict(status="discard",reason="component")
    if "insufficient" in statuses or any(x["unknown"] for x in peers.values()):
        return dict(status="insufficient",reason="support_or_control")
    return dict(status="keep",reason="passed")


def controls(analyst,score,rivals,path,gate,exposure):
    if gate["status"]!="keep" or not supported(exposure):
        return {}
    z=analyst.z
    out={}
    for label,other in rivals.items():
        common=score.notna().eq(other.notna()).iloc[:-H:H]
        if not common.all().all():
            out[label]=dict(status="insufficient",reason="support_mismatch")
            continue
        targets=winners((other+z.base)/2)
        out[label]=compare_stress(stress_path(analyst.tape,targets),path)
    return out


class Market:
    """A single historical stock cohort. No outcome reuse across cohorts."""
    def __init__(self,sample):
        self.analyst=Analyst(sample)
        self.bucket=sample.bucket
        self.sample=sample
        self.roots={}
        self.computed=0
        self.evaluate=lru_cache(maxsize=1024)(self._evaluate)
        self.prepare=lru_cache(maxsize=1)(self.prepare)

    def prepare(self,idea):
        return signal(self.sample,idea)

    def baseline(self,family):
        if family not in self.roots:
            path,_,score=self.analyst.root(family)
            self.roots[family]=Tested({},winners(score),path.stocks)
        return self.roots[family]

    def _evaluate(self,idea):
        score,rivals,count=self.prepare(idea)
        evidence,child,stress=self.analyst.evaluate(idea.family,score)
        evidence["event_support"]=count
        evidence["controls"]=controls(self.analyst,score,rivals,stress,evidence["gate"],count)
        single=winners(score)
        evidence["basket_hash"]=digest([single.tolist(),child.stocks.tolist()])
        self.computed+=1
        return Tested(evidence,single,child.stocks)


def rollup(rows):
    counts=Counter(r["decision"]["status"] for r in rows)
    if counts["keep"]>=POLICY["min_development_passes"]:
        return "keep"
    if counts["discard"]>len(rows)-POLICY["min_development_passes"]:
        return "discard"
    return "insufficient"


def brief(tested,peers):
    proof=tested.evidence
    near=nearest(tested,peers)
    return dict({k:v for k,v in proof.items() if k not in ("within","mix")},
                peers=near,decision=verdict(proof,near))


class Development:
    def __init__(self,markets,families):
        if tuple(m.bucket for m in markets)!=DEVELOPMENT:
            raise ValueError("independent stock groups cannot enter development")
        self.markets=markets
        self.peers=[{"root/"+f:m.baseline(f) for f in families} for m in self.markets]

    def fingerprint(self,idea):
        return rank_fingerprint({m.bucket:m.prepare(idea)[0] for m in self.markets})

    def evaluate(self,cid,idea):
        tests=[m.evaluate(idea) for m in self.markets]
        details=diagnose([t.evidence for t in tests])
        rows=[]
        for peers,test,details_row in zip(self.peers,tests,details):
            row=brief(test,peers)
            row["diagnosis"]=details_row
            if row["decision"]["status"]=="keep":
                peers[cid]=test
            rows.append(row)
        return dict(rows=rows,consensus=rollup(rows))


def validate_one(market,idea,families):
    """Frozen candidates face the same root set; no held-out winner influences its peers."""
    tested=market.evaluate(idea)
    return brief(tested,{"root/"+f:market.baseline(f) for f in families})
