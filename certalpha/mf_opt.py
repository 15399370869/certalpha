"""Point-in-time portfolio turnover and signal controls for the P2 follow-up."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .mf_cost_study import paired_net
from .multifactor_comparison import paired_delta
from .multifactor_diagnostics import rank_ic


@dataclass(frozen=True)
class BufferAllocator:
    keep: int = 45
    band: float = .005
    count: int = 30

    def __post_init__(self):
        if not (0 < self.count <= self.keep and 0 <= self.band < .5/self.count):
            raise ValueError("invalid holding buffer or rebalance band")

    def __call__(self, *, date, scores, previous, eligible, initial):
        # Rank only today's tradable signal candidates. Actual holdings come from the ledger.
        if initial and previous:
            raise ValueError("unexpected initial positions")
        if (any(v < 0 or not math.isfinite(v) for v in previous.values())
                or sum(previous.values()) > 1+1e-8):
            raise ValueError("invalid marked weights")
        ranked = sorted(eligible, key=lambda c: (-scores[c], c))
        if len(ranked) < self.count or not np.isfinite(scores.loc[ranked]).all():
            raise ValueError(f"{date}: insufficient valid signals")
        retained = [c for c in ranked[:self.keep] if previous.get(c,0)>0][:self.count]
        held = set(retained)
        selected = retained + [c for c in ranked if c not in held][:self.count-len(held)]
        base = 1 / self.count
        # Keep small drifts untouched and reallocate only to unlocked names.
        # In the rare infeasible case release the largest drifts first, explicitly logged.
        locked = {c:previous[c] for c in retained if abs(previous[c]-base) < self.band-1e-12}
        released = []
        while True:
            spare = self.count-len(locked)
            residual = 1-sum(locked.values())
            if spare and .5*base <= residual/spare <= 1.5*base:
                target = residual/spare
                break
            if not spare and abs(residual) < 1e-12:
                target = base
                break
            remove = min(locked, key=lambda c:(-abs(previous[c]-base),c))
            released.append(remove)
            del locked[remove]
        weights = {c:locked.get(c,target) for c in selected}
        return weights, dict(held=len(retained), outside_top=len(held-set(ranked[:self.count])),
                             locked=sorted(locked), released=released, previous=dict(previous),
                             sub_band_changes=[c for c in retained
                                 if 1e-12 < abs(previous[c]-weights[c]) < self.band-1e-12])


def neutral(score, industry):
    if not industry.index.equals(score.index) or not score.columns.equals(industry.columns):
        raise ValueError("industry alignment")
    # Factor residuals against a full set of industry indicators.
    rows = [s-s.groupby(industry.loc[t]).transform("mean") for t,s in score.iterrows()]
    return pd.DataFrame(rows, index=score.index, columns=score.columns)


def financial_scores(manual, panel, finance):
    """Combine manual signal with one fundamental or a balanced three-factor sleeve."""
    if not finance.index.equals(panel.index) or not finance["roe"].columns.equals(manual.columns):
        raise ValueError("financial alignment")
    mv = panel["total_mv"].astype(float)*1000  # Dsmvtll in CNY thousands
    mv = mv.where(mv>0)
    values = dict(roe=finance["roe"], bp=finance["equity_parent"]/mv, cfp=finance["ocf"]/mv)
    same = manual.notna()
    for frame in values.values():
        same &= np.isfinite(frame.loc[manual.index])
    if same.sum(axis=1).min() < 30:
        raise ValueError("insufficient matched fundamentals")
    ranks = {k:2*v.loc[manual.index].where(same).rank(axis=1,pct=True)-1 for k,v in values.items()}
    matched = manual.where(same)
    return dict(matched=matched, **{k:(2*matched+r)/3 for k,r in ranks.items()},
                mix=(2*matched+sum(ranks.values())/3)/3)


def compare_signal(panel, industry, score, start, step, universe):
    """Matched non-overlapping Rank IC and gross Top30 spread, without fill assumptions."""
    close = panel["close"]
    label = close.shift(-step)/panel["open"].shift(-1)-1
    dates = close.loc[start:].index[:-step:step]
    base = score.loc[dates].where(industry.loc[dates].notna())
    adj = neutral(base, industry.loc[dates])
    records=[]
    for day in dates:
        raw, ind, y = base.loc[day],adj.loc[day],label.loc[day]
        row = dict(universe=universe, step=step, date=day, stocks=int(raw.count()),
                   n_eval=int((raw.notna() & y.notna()).sum()))
        for key, x in [("manual",raw),("industry",ind)]:
            top = x.dropna().sort_index().nlargest(30).index
            if len(top)<30:
                raise ValueError("insufficient scores")
            row[key] = rank_ic(x,y)
            row[key+"_top"] = y.loc[top].mean(skipna=False)
        records.append(row)
    frame = pd.DataFrame(records)
    if not np.isfinite(frame[["manual","industry"]]).all().all():
        raise ValueError("incomplete evaluation")
    delta = paired_delta(frame.industry, frame.manual)
    spread = frame.industry_top-frame.manual_top
    stats = dict(universe=universe, step=step, start=dates[0].date(), last_signal=dates[-1].date(),
                 min_scores=frame.stocks.min(), min_eval=frame.n_eval.min(),
                 mean_top_diff=spread.mean(), complete_top_pairs=spread.count(), **delta)
    return frame, stats


def paired_replays(nav, pairs, step):
    rows=[]
    for after, before in pairs:
        a,b = nav[after],nav[before]
        rows.append(dict(after=after,before=before,step=step,delta=a.iloc[-1]-b.iloc[-1],
                         **paired_net(a,b,step=step)))
    return pd.DataFrame(rows)
