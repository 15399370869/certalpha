"""Exposure tests and alternative timing hypotheses from rejected development trials."""
from collections import Counter
from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from . import research_v215 as prior
from .economic_hypotheses import hypothesis_for
from .factor_diagnostics import H
from .factor_repair import MechanismFormula
from .mechanism_stress import block_indices
from .research_contract import GATE
from .research_v29 import phase
from .search_evidence_journal import digest

VERSION = "v2.16"
STYLES = ["reversal5","trend60","relative_volume","volume_dryup","volatility","liquidity"]
POLICY = dict(prior.POLICY, styles=STYLES, min_names=30, high_r2=.90, clone_r2=.999999,
              residual="positive_mean_rank_ic_high_r2_positive_lower",
              counter="phase1_after_rejected_static_recipe", lag=5,
              alternatives=["prior","shock"], rival="static")
RULE = ("按调仓日剔除六种量价暴露，残差平均 RankIC 须为正。平均解释度达到 90% 时，"
        "残差 IC 的 95% 区间下界也须为正。近乎完全复制则淘汰。时序改写还须胜过原静态交互。")


def style_panel(period):
    close, volume = period.data["close"], period.data["volume"]
    def ranks(frame):
        return frame.where(period.eligible).rank(axis=1,pct=True).loc[period.ix]
    return {
        "reversal5":ranks(close.shift(5)/close),
        "trend60":period.base,
        "relative_volume":period.groups["relative_volume"],
        "volume_dryup":ranks(-volume.rolling(5).mean()/(volume.rolling(40).mean()+1)),
        "volatility":period.groups["volatility"],
        "liquidity":period.groups["liquidity"],
    }


def _unit(x):
    centered = x-x.mean(axis=0)
    norm = np.linalg.norm(centered,axis=0)
    return None if np.any(norm<1e-12) else centered/norm


def exposure_path(score, styles, labels):
    """Regress only signal-date ranks. Missing future values cannot affect fitted exposures."""
    for frame in [labels,*styles.values()]:
        if not frame.index.equals(score.index) or not frame.columns.equals(score.columns):
            raise ValueError("misaligned exposure panel")
    dates = score.index[:-H:H]
    def rank(frame):
        return frame.loc[dates].rank(axis=1,pct=True).to_numpy(dtype=float)
    signals = rank(score)
    factors = np.stack([rank(styles[k]) for k in STYLES],axis=-1)
    returns = labels.loc[dates].to_numpy(dtype=float)
    path = {}
    for d,x,y,r in zip(dates,factors,signals,returns):
        day = str(d.date())
        path[day] = None
        mask = np.isfinite(y) & np.isfinite(x).all(axis=1)
        n = int(mask.sum())
        if n < max(POLICY["min_names"], GATE.min_coverage*np.isfinite(y).sum()):
            continue
        x,y = _unit(x[mask]),_unit(y[mask])
        if x is None or y is None:
            continue
        beta,_,rank_x,_ = np.linalg.lstsq(x,y,rcond=1e-10)
        if rank_x!=len(STYLES):
            continue
        residual = y-x@beta
        r2 = float(np.clip(1-residual@residual,0,1))
        rho = dict(zip(STYLES,np.clip(x.T@y,-1,1).tolist()))
        r = r[mask]
        ok = np.isfinite(r)
        paired = int(ok.sum())
        ic = None
        if paired>=max(POLICY["min_names"], GATE.min_coverage*n) and r2<POLICY["clone_r2"]:
            a,b = (_unit(pd.Series(s[ok]).rank(pct=True).to_numpy()) for s in (residual,r))
            if a is not None and b is not None:
                ic = float(np.clip(a@b,-1,1))
        path[day] = dict(names=n,paired=paired,r2=r2,rho=rho,ic=ic)
    return path


def profile(period,score):
    return exposure_path(score,style_panel(period),period.labels[H])


def summarize(schedule,path):
    if not isinstance(path,dict) or sorted(path)!=list(schedule):
        raise ValueError("invalid exposure dates")
    rows = []
    def valid(x):
        return type(x) in (int,float) and math.isfinite(x) and abs(x)<=1
    for day in schedule:
        v=path[day]
        if v is None:
            continue
        if (type(v["names"]) is not int or v["names"]<POLICY["min_names"]
                or type(v["paired"]) is not int or not 0<=v["paired"]<=v["names"]
                or not valid(v["r2"]) or v["r2"]<0 or set(v["rho"])!=set(STYLES)
                or not all(valid(x) for x in v["rho"].values())
                or (v["ic"] is not None and (not valid(v["ic"]) or v["r2"]>=POLICY["clone_r2"]
                    or v["paired"]<max(POLICY["min_names"],GATE.min_coverage*v["names"])))):
            raise ValueError("invalid daily exposure evidence")
        rows.append(v)
    need=max(GATE.min_pairs,math.ceil(len(schedule)*GATE.min_coverage))
    ic=np.asarray([v["ic"] for v in rows if v["ic"] is not None])
    stats=dict(dates=len(rows),paired=len(ic),required=need,status="insufficient",reason="exposure_coverage")
    if len(rows)<need:
        return stats
    r2=float(np.mean([v["r2"] for v in rows]))
    rho={k:float(np.mean([v["rho"][k] for v in rows])) for k in STYLES}
    stats.update(r2=r2,correlations=rho,dominant=max(STYLES,key=lambda k:abs(rho[k])))
    if r2>=POLICY["clone_r2"]:
        return dict(stats,status="discard",reason="style_replica")
    if len(ic)<need:
        return stats
    low,high=np.quantile(ic[block_indices(len(ic))].mean(axis=1),[.025,.975])
    stats.update(mean=float(ic.mean()),lower=float(low),upper=float(high))
    if stats["mean"]<=0:
        return dict(stats,status="discard",reason="nonpositive_residual")
    if r2>=POLICY["high_r2"] and low<=0:
        return dict(stats,reason="residual_uncertain")
    return dict(stats,status="keep",reason="residual_positive")


def decide(base,formula,schedule,proof,**kwargs):
    result=prior.decide(base,formula,schedule,proof,**kwargs)
    if base["status"]!="keep":
        return result
    exposure=summarize(schedule,proof.get("exposure"))
    result["novelty"]["exposure"]=exposure
    if result["status"]!="discard" and (exposure["status"]=="discard" or result["status"]=="keep"):
        if exposure["status"]!="keep":
            result.update(status=exposure["status"],reason=exposure["reason"])
    return result


def alternative(decision):
    """Select one distinguishing prediction. No direction flips or retry on uncertainty."""
    if decision["status"]!="discard":
        return None
    checks=decision.get("novelty",{}).get("checks",[])
    failed=[c for c in checks if c["status"]=="discard" and c["ref"] in ("driver","context","additive")]
    if failed:
        rival=min(failed,key=lambda c:c["mean_bp"])["ref"]
        return ("prior" if rival=="context" else "shock",rival)
    if decision["reason"]=="net_gain_below_minimum":
        return "shock","net"
    if decision["reason"] in ("ic_guard_failed","composite_ic_guard_failed"):
        return "prior","ic"
    if decision["reason"] in ("duplicate_exposure","style_replica","nonpositive_residual"):
        return "shock","exposure"
    return None


class Researcher(prior.Falsifier):
    profile=staticmethod(profile)
    decide=staticmethod(decide)

    def __init__(self,tasks,budget):
        super().__init__(tasks,budget)
        self.pending={}
        self.revisions={}

    def observe(self,task,proposal,result):
        link=self.pending.pop(task,None)
        super().observe(task,proposal,result)
        cid=result["candidate_id"]
        key=self.by_id.get(cid,"")
        if link and key==link["recipe"]:
            self.revisions[cid]=dict(link,status=result.get("decision",{}).get("status","failed"))
        if (phase(self.spent[task])!=5 or not key.startswith("interaction:") or key.count(":")!=3
                or result["status"]!="EVALUATED"):
            return
        change=alternative(result["decision"])
        if change:
            timing,rival=change
            self.pending[task]=dict(source=cid,recipe=key+":"+timing,rival=rival,
                                    reason=result["decision"]["reason"])

    def allocation(self,task,n,parent,seen,diag,neutral,has_model):
        if has_model:
            raise ValueError("offline only")
        link=self.pending.get(task)
        if link and phase(n)==1:
            key=link["recipe"]
            child=MechanismFormula(**dict(asdict(parent),mechanism=key))
            if child not in seen and key not in self.refuted and not self.tried[key]:
                reason=dict(context="未胜过状态因子",driver="未胜过驱动信号",additive="未胜过排名相加",
                            ic="IC 未达标",net="净增量不足",exposure="暴露或残差未达标")[link["rival"]]
                message=f'{link["source"]} 静态交互{reason}，检验时序解释'
                edit="mechanism="+key
                plans={edit:dict(id=key,anomaly=message,evidence={},
                                 explanation=hypothesis_for(key).prediction)}
                return {edit:child},plans,dict(model_request=False,ordered_edits=[edit],
                    reserve_edit=edit,available=1,plans_digest=digest(plans),branch_step=n,
                    prior_separated=self.counts()[task],mechanism=key,counterexample=link)
        return super().allocation(task,n,parent,seen,diag,neutral,False)

    def stats(self):
        stats=super().stats()
        counts=Counter(d["novelty"]["exposure"]["reason"] for d in self.screened.values())
        stats["novelty"].update(revisions=self.revisions,exposure_reasons=dict(counts))
        return stats
