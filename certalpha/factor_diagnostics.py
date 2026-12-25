"""Development-only next-open diagnostics and paired five-session execution evidence."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .factor_repair import Formula, execute, neutralize
from .holdout import MINING_END
from .panel_loader import build_fwd_returns
from .prescreen import daily_rank_ic

HORIZONS = (1, 3, 5, 10, 20)
H, K = 5, 20
BUY, SELL = .0003, .0013


def number(x):
    return float(x) if np.isfinite(x) else None


def describe(ic):
    clean = ic.dropna()
    sd = clean.std()
    return dict(days=len(clean), mean=number(clean.mean()),
                icir=number(clean.mean() / sd) if sd > 0 else None)


def simulate(score, data, y):
    """As in run_branch_ablation.simulation, with explicit cash, fees and missing exits."""
    net, gross, fills, picks = {}, {}, {}, {}
    blocked = missing_exit = thin = 0
    for i in range(0, len(score) - H, H):
        day = str(score.index[i].date())
        names = score.iloc[i].dropna().nlargest(K).index
        if len(names) < K:
            thin += 1
            continue
        picks[day] = list(map(str, names))
        ok = (data["is_tradable"].iloc[i+1][names].eq(1)
              & data["flag_limit_up"].iloc[i+1][names].eq(0)
              & data["open"].iloc[i+1][names].gt(0)).fillna(False)
        blocked += K - int(ok.sum())
        held = names[ok]
        r = y.iloc[i][held]
        can_exit = (data["is_tradable"].iloc[i+H][held].eq(1)
                    & data["flag_limit_down"].iloc[i+H][held].eq(0))
        if not np.isfinite(r).all() or not can_exit.fillna(False).all():
            missing_exit += 1
            continue
        gross[day] = float(r.sum() / K)
        net[day] = float((r - BUY - (1 + r) * SELL).sum() / K)
        fills[day] = len(held) / K
    g, n = pd.Series(gross, dtype=float), pd.Series(net, dtype=float)
    return n, picks, dict(gross=number(g.mean()), net=number(n.mean()),
                          mean_fee=number((g - n).mean()), valid_cycles=len(n),
                          one_way_turnover=number(pd.Series(fills, dtype=float).mean()),
                          blocked_entries=blocked, missing_exits=missing_exit, thin_cycles=thin)


class Period:
    """Separate instances for exploration and frozen audit. Clip BEFORE building labels."""
    def __init__(self, data, start, end):
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        if self.start >= self.end or self.end > pd.Timestamp(MINING_END):
            raise ValueError("outside development dates")
        close = data["close"]
        if (not isinstance(close.index, pd.DatetimeIndex) or not close.index.is_unique
                or not close.index.is_monotonic_increasing or not close.columns.is_unique
                or any(not v.axes[0].equals(close.index) or not v.columns.equals(close.columns)
                       for v in data.values())):
            raise ValueError("ambiguous or misaligned panels")
        d = {k: v.loc[:self.end] for k, v in data.items()}
        for field in ("open", "close", "volume"):
            v = d[field]
            d[field] = v.where(np.isfinite(v) & (v.ge(0) if field == "volume" else v.gt(0)))
        self.ix = d["close"].loc[self.start:].index
        if len(self.ix) <= max(HORIZONS) or len(d["close"]) - len(self.ix) < 60:
            raise ValueError("insufficient history or warmup")
        self.data = d
        self.test = {k: v.loc[self.ix] for k, v in d.items()}
        self.panel = pd.concat({k: d[k] for k in ("close", "volume", "open")}, axis=1)
        self.eligible = d["universe_member"].eq(1) & d["is_tradable"].eq(1)
        self.neutral = {"industry", "log_market_cap"} <= d.keys()
        c, o = self.test["close"], self.test["open"]
        self.labels = {h: build_fwd_returns(c, h, o) for h in HORIZONS}
        self.schedule = pd.Index([str(t.date()) for t in self.ix[:-H:H]])
        self.base = (d["close"] / d["close"].shift(60)).where(self.eligible).rank(
            axis=1, pct=True).loc[self.ix]
        v = d["volume"]
        self.groups = {
            "relative_volume": v / v.rolling(20).mean(),
            "volatility": (d["close"] / d["close"].shift()).rolling(20).std(),
            "liquidity": (v * d["close"]).rolling(20).mean(),
        }
        if "log_market_cap" in d:
            self.groups["size"] = d["log_market_cap"]
        self.groups = {k: z.where(self.eligible).rank(axis=1, pct=True).loc[self.ix]
                       for k, z in self.groups.items()}
        self.evaluate = lru_cache(maxsize=256)(self._evaluate)

    def _evaluate(self, formula: Formula):
        s = execute(formula, self.panel, self.eligible, self.data).loc[self.ix]
        combo = (s + self.base) / 2
        y = self.labels[H]
        curves = {str(h): daily_rank_ic(s, label) for h, label in self.labels.items()}
        raw, merged = curves[str(H)], daily_rank_ic(combo, y)
        ic = raw.dropna()
        if ic.empty or not np.isfinite(ic).all():
            raise ValueError("no usable signed IC")
        net, picks, trading = simulate(combo, self.test, y)
        groups = {}
        for key, ranks in self.groups.items():
            groups[key] = {side: describe(daily_rank_ic(s.where(mask), y))
                           for side, mask in (("low", ranks.le(.5)), ("high", ranks.gt(.5)))}
        neutral = None
        if self.neutral:
            ns = neutralize(s, self.test["industry"], self.test["log_market_cap"])
            neutral = describe(daily_rank_ic(ns, y))
        rolling = raw.rolling(60, min_periods=40).mean().dropna()
        buckets = combo.rank(axis=1, pct=True)
        head = combo.rank(axis=1, ascending=False, method="first").le(K)
        gap = self.test["open"].shift(-1) / self.test["close"] - 1
        d = dict(horizons={k: describe(v) for k, v in curves.items()},
                 standalone=describe(raw), composite=describe(merged),
                 annual={str(k): describe(v) for k, v in raw.groupby(raw.index.year)},
                 rolling60={str(k.date()): float(v) for k, v in rolling.items()},
                 early=describe(raw.iloc[:len(raw)//2]), late=describe(raw.iloc[len(raw)//2:]),
                 base_correlation=describe(daily_rank_ic(s, self.base)),
                 overnight_ic=describe(daily_rank_ic(s, gap)),
                 groups=groups, neutral_ic=neutral,
                 top20_gross=number(y.where(head).mean(axis=1).mean()),
                 quintiles=[number(y.where(buckets.gt(i/5) & buckets.le((i+1)/5)).mean(axis=1).mean())
                            for i in range(5)], trading=trading)
        return dict(ic=ic, composite_ic=merged.dropna(), net=net, schedule=self.schedule,
                    diagnostics=d, picks=picks)
