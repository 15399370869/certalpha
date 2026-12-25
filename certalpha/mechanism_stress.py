"""Calendar-matched, cash-constrained five-session execution stress tests."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import pandas as pd

from .factor_diagnostics import BUY, SELL, H


@dataclass(frozen=True)
class Tape:
    opens: np.ndarray
    closes: np.ndarray
    buyable: np.ndarray
    sellable: np.ndarray
    dates: tuple

    @classmethod
    def from_panel(cls, data):
        o,c=data["open"],data["close"]
        if any(not frame.index.equals(c.index) or not frame.columns.equals(c.columns)
               for frame in data.values()):
            raise ValueError("misaligned execution panel")
        live=data["is_tradable"].eq(1)
        buy=live & data["flag_limit_up"].eq(0) & o.gt(0) & np.isfinite(o)
        sell=live & data["flag_limit_down"].eq(0) & c.gt(0) & np.isfinite(c)
        return cls(o.to_numpy(dtype=float),c.to_numpy(dtype=float),buy.fillna(False).to_numpy(bool),
                   sell.fillna(False).to_numpy(bool),tuple(str(x.date()) for x in c.index))


def baskets(signal, width):
    """Signal at close. Preserve score order for ties and do not refill blocked slots."""
    if width is not None and width<1:
        raise ValueError("width must be positive")
    data=signal.to_numpy(dtype=float)
    result=[]
    for r in data[:-H:H]:
        valid=np.flatnonzero(np.isfinite(r))
        if width is None:
            result.append(valid)
        else:
            if len(valid)<width:
                raise ValueError("fewer eligible stocks than portfolio width")
            result.append(valid[np.argsort(-r[valid],kind="stable")[:width]])
    return result


def portfolio(tape, picks, *, entry=1, extra_bp=0):
    """Exit locked positions on the first feasible close. Never spend unsold proceeds."""
    if entry not in (1,2) or not math.isfinite(extra_bp) or not 0<=extra_bp<1000:
        raise ValueError("invalid execution stress")
    buy,sell=BUY+extra_bp/10000,SELL+extra_bp/10000
    if len(picks)!=(len(tape.dates)-1)//H:
        raise ValueError("schedule mismatch")
    shares=np.zeros(tape.opens.shape[1])
    last=np.zeros_like(shares)
    due=np.zeros(len(shares),dtype=int)
    nav=cash=1.
    path=[]
    for i,targets in zip(range(0,len(picks)*H,H),picks):
        if not len(targets) or len(set(targets))!=len(targets):
            raise ValueError("invalid signal basket")
        blocked=deferred=stale=0
        cost=0.
        for day in range(i+1,i+H+1):
            if day==i+entry:
                # Old positions still blocked at the open retain their capital.
                orders=targets[tape.buyable[day,targets] & (shares[targets]==0)]
                blocked=len(targets)-len(orders)
                allocation=cash/(len(targets)*(1+buy))
                shares[orders]=allocation/tape.opens[day,orders]
                last[orders]=tape.opens[day,orders]
                due[orders]=i+H
                cost+=allocation*len(orders)*buy
                cash=max(0.,cash-allocation*len(orders)*(1+buy))
            close=tape.closes[day]
            priced=np.isfinite(close)&(close>0)
            last[priced]=close[priced]
            held=shares>0
            stale+=int((held & ~priced).sum())
            sells=held & (due<=day) & tape.sellable[day]
            if day==i+H:
                deferred=int((held & (due==day) & ~sells).sum())
            proceeds=float(shares[sells]@close[sells])
            cash+=proceeds*(1-sell)
            cost+=proceeds*sell
            shares[sells]=0.
        end=cash+float(shares@last)
        if end<=0 or not np.isfinite(end):
            raise ValueError("unusable account valuation")
        path.append(dict(signal=tape.dates[i],end=tape.dates[i+H],net=end/nav-1,
                         nav=end,fees=cost/nav,blocked=blocked,deferred=deferred,
                         locked=int((shares>0).sum()),locked_weight=1-cash/end,stale_days=stale))
        nav=end
    return pd.DataFrame(path).set_index("signal")


@lru_cache(None)
def block_indices(n):
    random=np.random.default_rng(214)
    return ((random.integers(n,size=(5000,(n+3)//4,1))+np.arange(4))%n).reshape(5000,-1)[:,:n]


def interval(series):
    raw=np.asarray(series,dtype=float)
    if raw.ndim!=1 or not np.isfinite(raw).all() or len(raw)<40:
        raise ValueError("requires 40 paired cycles")
    means=raw[block_indices(len(raw))].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return dict(n=len(raw),mean_bp=float(raw.mean()*1e4),low_bp=float(lo*1e4),high_bp=float(hi*1e4))
