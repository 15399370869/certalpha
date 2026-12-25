"""V2.19. Matched execution, composition, style and uncertainty evidence."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from ..autonomous_research import judge
from ..factor_diagnostics import BUY,SELL,H,K
from ..mechanism_stress import Tape, portfolio, interval
from ..prescreen import daily_rank_ic
from ..research_contract import GATE
from ..research_v216 import exposure_path, style_panel, summarize
from . import POLICY


@dataclass
class Execution:
    curves: dict
    stocks: np.ndarray
    gross: pd.Series
    fee: pd.Series
    blocked: int
    bad_exits: int
    thin: int


def winners(scores):
    a = scores.iloc[:-H:H].to_numpy(dtype=float)
    valid = np.isfinite(a)
    if a.shape[1]<K:
        raise ValueError("fewer stocks than target width")
    result = np.argsort(np.where(valid,-a,np.inf),axis=1,kind="stable")[:,:K]
    result[valid.sum(axis=1)<K] = -1
    return result


def execute_path(period,tape,score):
    """Vectorized analogue of factor_diagnostics.simulate, including cash and skipped exits."""
    y = period.labels[H]
    blend = (score+period.base)/2
    picks = winners(blend)
    n = len(picks)
    days = (np.arange(n)*H)[:,None]
    ok = picks[:,0]>=0
    held = tape.buyable[days+1,picks] & ok[:,None]
    r = y.to_numpy(dtype=float)[days,picks]
    exit_ok = tape.sellable[days+H,picks] & np.isfinite(r)
    valid = ok & (~held|exit_ok).all(axis=1)
    def tab(arr):
        return pd.Series(np.where(held,arr,0).sum(axis=1)[valid]/K,index=period.schedule[valid])
    gross = tab(r)
    net = tab(r-BUY-(1+r)*SELL)
    curves = dict(net=net,schedule=period.schedule,ic=daily_rank_ic(score,y).dropna(),
                  composite_ic=daily_rank_ic(blend,y).dropna())
    return Execution(curves,picks,gross,gross-net,int((ok[:,None]&~held).sum()),
                     int((ok&~valid).sum()),int((~ok).sum()))


def paired_costs(root,child):
    """Identify a cost crossing on exactly the same cycle pairs; missing exits stay missing."""
    dates = root.gross.index.intersection(child.gross.index)
    out = dict(pairs=len(dates),blocked=child.blocked,bad_exits=child.bad_exits,thin=child.thin,
               cost_crossing=None,unstable=None)
    if len(dates)<max(GATE.min_pairs,math.ceil(GATE.min_coverage*len(root.curves["schedule"]))):
        return out
    gross = child.gross.loc[dates]-root.gross.loc[dates]
    fee = child.fee.loc[dates]-root.fee.loc[dates]
    net = child.curves["net"].loc[dates]-root.curves["net"].loc[dates]
    if not np.allclose(gross-fee,net,atol=1e-12,rtol=0):
        raise ValueError("paired cost reconciliation failed")
    band = interval(net)
    split = len(net)//2
    early,late = float(net.iloc[:split].mean()*1e4),float(net.iloc[split:].mean()*1e4)
    threshold = GATE.min_net_gain*1e4
    return dict(out, gross_bp=float(gross.mean()*1e4), extra_fees_bp=float(fee.mean()*1e4),
                net_bp=band["mean_bp"],lower_bp=band["low_bp"],upper_bp=band["high_bp"],
                early_bp=early,late_bp=late,
                cost_crossing=bool(gross.mean()>=GATE.min_net_gain>net.mean()),
                unstable=bool(early*late<0 or band["low_bp"]<=threshold<=band["high_bp"]))


def stress_path(tape,stocks):
    if (stocks<0).any():
        return None
    paths={}
    for entry,bp in ((1,0),(1,POLICY["stress_bp"]),(2,POLICY["stress_bp"])):
        p = portfolio(tape,stocks,entry=entry,extra_bp=bp)
        paths[(entry,bp)] = dict(net=p.net, fees=p.fees, locked=int(p.locked.iloc[-1]),
                                  stale=int(p.stale_days.sum()),blocked=int(p.blocked.sum()))
    return paths


def compare_stress(base,child):
    if base is None or child is None:
        return dict(status="insufficient",reason="thin_stress",scenarios=[])
    scenarios=[]
    for entry,bp in ((1,0),(1,POLICY["stress_bp"]),(2,POLICY["stress_bp"])):
        a,b = base[entry,bp],child[entry,bp]
        if not a["net"].index.equals(b["net"].index):
            raise ValueError("stress calendars differ")
        locked = a["locked"]+b["locked"]
        delta = b["net"]-a["net"]
        row = dict(entry=entry,extra_bp=bp,locked=locked,
                   stale=a["stale"]+b["stale"],blocked=b["blocked"],n=len(delta),
                   fee_delta_bp=float((b["fees"]-a["fees"]).mean()*1e4))
        if len(delta)>=GATE.min_pairs:
            row.update(interval(delta))
        # Tape marks a suspended position at its last close until it actually sells.
        # V2.15 requires a resolved terminal position. Report intermediate stale marks.
        if locked or "mean_bp" not in row:
            status="insufficient"
        elif row["mean_bp"]<GATE.min_net_gain*1e4:
            status="discard"
        elif row["low_bp"]<=0:
            status="insufficient"
        else:
            status="keep"
        scenarios.append(dict(row,status=status))
    ordinary,cost,delay = scenarios
    def crossing(a,b):
        if any(x["locked"] or "mean_bp" not in x for x in (a,b)):
            return None
        return a["mean_bp"]>=GATE.min_net_gain*1e4>b["mean_bp"]
    states = {s["status"] for s in (cost,delay)}
    status="discard" if "discard" in states else "insufficient" if "insufficient" in states else "keep"
    return dict(scenarios=scenarios,status=status,cost_crossing=crossing(ordinary,cost),
                delay_crossing=crossing(cost,delay))


def partition(x,cuts):
    return pd.DataFrame(np.where(np.isfinite(x),np.digitize(x,cuts),np.nan),
                        index=x.index,columns=x.columns)


def _rho(x,y):
    denom = np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    return np.divide((x*y).sum(axis=1),denom,out=np.full(len(denom),np.nan),where=denom>1e-12)


def _within(values,mask,index,ncells):
    count = np.bincount(index,minlength=ncells)
    mean = np.bincount(index,weights=values[mask],minlength=ncells)/count.clip(min=1)
    out = np.zeros_like(values)
    out[mask] = values[mask]-mean[index]
    return out


def composition(score,labels,groups):
    """Unconditional vs within-stratum rank correlation using identical matched names."""
    x,y = score.iloc[:-H:H],labels.iloc[:-H:H]
    result = {}
    for name,group in groups.items():
        g = group.iloc[:-H:H]
        if not g.index.equals(x.index) or not g.columns.equals(x.columns):
            raise ValueError("misaligned structure grid")
        mask = np.isfinite(x.to_numpy()) & np.isfinite(y.to_numpy()) & np.isfinite(g.to_numpy())
        a,b = (v.where(mask).rank(axis=1,pct=True).to_numpy(dtype=float) for v in (x,y))
        r = np.broadcast_to(np.arange(len(g))[:,None],mask.shape)[mask]
        labels_per_row = g.to_numpy()[mask].astype(int)
        if np.any(labels_per_row<0) or np.any(labels_per_row>99):
            raise ValueError("invalid structural class")
        raw = _rho(*(_within(v,mask,r,len(g)) for v in (a,b)))
        adj = _rho(*(_within(v,mask,100*r+labels_per_row,100*len(g)) for v in (a,b)))
        enough = (mask.sum(axis=1)>=np.maximum(30,GATE.min_coverage*x.notna().sum(axis=1).to_numpy()))
        ok = enough & np.isfinite(raw) & np.isfinite(adj)
        result[name]={str(day.date()):[float(a),float(b)] for day,a,b in zip(g.index[ok],raw[ok],adj[ok])}
    return result


def distributions(groups,eligible):
    result={}
    for key,frame in groups.items():
        grid = frame.where(eligible).iloc[:-H:H]
        denom = int(eligible.iloc[:-H:H].to_numpy().sum())
        x = grid.to_numpy().ravel()
        valid = x[np.isfinite(x)]
        counts = np.bincount(valid.astype(int))
        result[key]=dict(coverage=len(valid)/max(1,denom),
                         shares={str(k):float(v/len(valid)) for k,v in enumerate(counts) if v})
    return result


def structure_difference(a,b,calendar):
    out={}
    for key,source in a["mix"].items():
        target=b["mix"][key]
        sa,sb=source["shares"],target["shares"]
        tv=sum(abs(sa.get(k,0)-sb.get(k,0)) for k in sorted(sa.keys()|sb.keys()))/2
        x,y = a["within"][key],b["within"][key]
        dates=sorted(x.keys()&y.keys())
        evidence=dict(common=len(dates),tv=tv,signal=None)
        if (len(dates)>=max(GATE.min_pairs,math.ceil(GATE.min_coverage*calendar)) and
                min(source["coverage"],target["coverage"])>=GATE.min_coverage):
            gap,adjusted = np.mean([np.subtract(x[t],y[t]) for t in dates],axis=0)
            evidence.update(gap=float(gap),within_gap=float(adjusted),signal=bool(
                tv>=POLICY["structure_tv"] and gap>=POLICY["structure_gap"]
                and abs(adjusted)<=gap*(1-POLICY["structure_reduction"])))
        out[key]=evidence
    return out


def diagnose(observations):
    """Return nonexclusive diagnostic evidence, never force a causal explanation."""
    if not observations:
        raise ValueError("no stock evidence")
    source=observations[0]
    result=[]
    for item in observations:
        gate,style,costs,stress=(item[k] for k in ("gate","style","costs","stress"))
        flags=[]
        structural=structure_difference(source,item,item["scheduled"]) if source is not item else {}
        if any(x["signal"] for x in structural.values()):
            flags.append("structure")
        if (style["reason"] in ("style_replica","residual_uncertain") or
            (style["reason"]=="nonpositive_residual" and (gate.get("child_ic") or 0)>0)):
            flags.append("style")
        if costs["cost_crossing"] or stress.get("cost_crossing"):
            flags.append("fees")
        if stress.get("delay_crossing"):
            flags.append("delay")
        if costs["unstable"]:
            flags.append("unstable")
        if gate["status"]=="insufficient" or style["reason"]=="exposure_coverage" or costs["unstable"] is None:
            flags.append("coverage")
        if gate.get("reason")=="composite_ic_guard_failed":
            flags.append("blend")
        elif gate.get("reason")=="ic_guard_failed":
            flags.append("direction")
        if gate["status"]=="discard" and not flags:
            flags.append("unexplained")
        result.append(dict(bucket=item["bucket"],flags=flags,structure=structural))
    return result


class Analyst:
    def __init__(self,sample):
        self.sample,self.z=sample,sample.period
        z=self.z
        self.tape=Tape.from_panel(z.test)
        self.styles=style_panel(z)
        amount=z.data["amount"].rolling(20,min_periods=15).mean()
        self.groups=dict(sector=sample.sector.loc[z.ix],size=partition(sample.cap,[5e6,2e7]).loc[z.ix],
                         liquidity=partition(amount,[5e7,2e8]).loc[z.ix],
                         coverage=z.test["rpt_cnt_3m"].notna().astype(float))
        self.mix=distributions(self.groups,z.eligible.loc[z.ix])
        self.roots={}

    def root(self,family):
        from ..factor_repair import Formula
        from ..research_v215 import _score
        if family not in self.roots:
            score=_score(self.z,Formula(family))
            path=execute_path(self.z,self.tape,score)
            self.roots[family]=(path,stress_path(self.tape,path.stocks),score)
        return self.roots[family]

    def evaluate(self,family,score):
        z=self.z
        if not score.index.equals(z.ix) or not score.columns.equals(z.base.columns):
            raise ValueError("misaligned signal")
        if (score.notna() & ~z.eligible.loc[z.ix]).any().any():
            raise ValueError("ineligible signal")
        base,baseline,_ = self.root(family)
        child=execute_path(z,self.tape,score)
        gate=judge(base.curves,base.curves,child.curves)
        style=summarize(z.schedule,exposure_path(score,self.styles,z.labels[H]))
        raw=stress_path(self.tape,child.stocks)
        ic=child.curves["ic"]
        half=len(ic)//2
        halves=([float(ic.iloc[:half].mean()),float(ic.iloc[half:].mean())]
                if half>=GATE.min_pairs else None)
        proof=dict(bucket=self.sample.bucket,scheduled=len(z.schedule),gate=gate,style=style,
                   signed_halves=halves,
                   costs=paired_costs(base,child),stress=compare_stress(baseline,raw),
                   mix=self.mix,within=composition(score,z.labels[H],self.groups))
        return proof,child,raw
