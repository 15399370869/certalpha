"""Matched daily execution experiments for the two frozen P2 volume-price signals."""
import numpy as np
import pandas as pd

from .multifactor_comparison import DRAWS, SEED, LOOKBACK, SHRINK, _daily_ics, rolling_weights
from .multifactor_diagnostics import rank_ic

BASE = ("equal", "manual", "rolling", "shrunk")
CONTROLS = {"industry": ["industry"], "size": ["size"], "vol": ["vol"],
            "joint": ["industry", "size", "vol"]}
PAIRS = dict(manual="equal", rolling="equal", shrunk="equal",
             rolling_cap="rolling", rolling_limit="rolling_cap",
             shrunk_cap="shrunk", shrunk_limit="shrunk_cap",
             **{k: "manual_matched" for k in CONTROLS}, abc="equal_matched")
EXPRESSIONS = ["rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
               "rank(-ts_mean(corr(volume,close,5),10))"]


def constrain(target, previous, cap=.70, change=.10):
    """Exact bounded simplex projection for two factors, from previous *applied* weights."""
    t, p = np.asarray(target), np.asarray(previous)
    if not 0.5 <= cap <= 1 or not 0 <= change <= 1:
        raise ValueError("invalid cap or step")
    for v in (t, p):
        if v.shape != (2,) or not (v >= 0).all() or abs(v.sum()-1) > 1e-10:
            raise ValueError("expected two long-only weights summing to one")
    lo, hi = max(1-cap, p[0]-change), min(cap, p[0]+change)
    if hi < lo:
        raise ValueError("infeasible constraints")
    a = np.clip(t[0], lo, hi)
    return np.array([a, 1-a]) if a != t[0] else t.copy()


def residual(score, controls):
    """OLS with an intercept. Input rows must already have identical support."""
    if not score.index.equals(controls.index) or controls.isna().any().any():
        raise ValueError("incomplete controls")
    x = pd.get_dummies(controls, dtype=float).to_numpy(float)
    x = np.column_stack((np.ones(len(score)), x))
    y = score.to_numpy(float)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    if rank >= len(y)-1 or not np.isfinite(r).all() or r.std() < 1e-10:
        raise ValueError("insufficient residual variation")
    return pd.Series(r, index=score.index)


def exposures(x):
    # Groups use the first two digits of the frozen P0218 codes.
    z = x[["size", "vol"]]
    sd = z.std(ddof=0)
    if (sd <= 0).any():
        raise ValueError("constant style exposure")
    return x.assign(size=(z["size"]-z["size"].mean())/sd["size"],
                    vol=(z["vol"]-z["vol"].mean())/sd["vol"])


def make_scores(panel, reference, cfg, industry):
    factors = cfg["factors"]
    if ([f["expression"] for f in factors] != EXPRESSIONS or cfg["horizon"] != 5
            or cfg["rebalance_days"] != 5 or cfg["universe"] != "hs300" or cfg["top_n"] != 30):
        raise ValueError("requires the frozen HS300 P2 design")
    close = panel["close"]
    volume = panel["volume"]
    dates = close.index
    member = panel["universe_member"].eq(1)
    eligible = (member & panel["is_listed"].eq(1) & panel["is_delisted"].eq(0)
                & panel["has_market_row"].eq(1) & panel["adjustment_factor"].notna() & close.gt(0))
    def ranked(v):
        return 2*v.where(member).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True)-1
    a = ranked(-(close/close.shift(20)-1) - volume.rolling(20).corr(close))
    b = ranked(-volume.rolling(5).corr(close).rolling(10).mean())
    vol = close.pct_change(fill_method=None).rolling(20).std()*np.sqrt(252)
    c = ranked(-vol)
    mv = panel["total_mv"]
    size = np.log(mv.where(mv > 0))
    labels = close.shift(-5)/panel["open"].shift(-1)-1
    positions = np.arange(dates.get_loc(cfg["start"]), len(dates)-5, 5)
    if not dates[positions].equals(reference.index) or positions[0] < LOOKBACK+4:
        raise ValueError("P2 signal calendar mismatch or short training history")
    train = _daily_ics([a,b], member, close, labels, 0, positions[-1]-4)
    equal = np.array([.5, .5])
    previous = {}
    frames, rows = {}, []
    for i in positions:
        day = dates[i]
        weights, fallback = rolling_weights(train[i-4-LOOKBACK:i-4])
        methods = dict(equal=equal, manual=np.array([f["weight"] for f in factors]),
                       rolling=weights, shrunk=SHRINK*weights+(1-SHRINK)*equal)
        for key in ("rolling", "shrunk"):
            methods[key+"_cap"] = constrain(methods[key], equal, change=1)
            methods[key+"_limit"] = constrain(methods[key], previous.get(key, equal))
            previous[key] = methods[key+"_limit"]
        scores = {k: (a.iloc[i]*w[0]+b.iloc[i]*w[1]).where(close.iloc[i].gt(0))
                  for k,w in methods.items()}
        common = scores["manual"].notna() & eligible.iloc[i]
        raw = pd.DataFrame(dict(industry=industry.loc[day], size=size.iloc[i], vol=vol.iloc[i]))
        controls = exposures(raw.loc[common].replace([np.inf,-np.inf], np.nan).dropna())
        matched = scores["manual"].loc[controls.index]
        scores["manual_matched"] = matched
        for key, cols in CONTROLS.items():
            scores[key] = residual(matched, controls[cols])
        cv = common & c.iloc[i].notna()
        scores["equal_matched"] = scores["equal"].where(cv)
        scores["abc"] = ((a.iloc[i]+b.iloc[i]+c.iloc[i])/3).where(cv)
        scores["lowvol"] = c.iloc[i].where(cv)
        for key, score in scores.items():
            s = score.reindex(close.columns)
            chosen = s.where(eligible.iloc[i]).dropna().sort_index().sort_values(
                ascending=False, kind="stable").head(cfg["top_n"])
            ic = rank_ic(s, labels.iloc[i])
            if len(chosen) != cfg["top_n"] or not np.isfinite(ic):
                raise ValueError(f"{day} {key} insufficient support")
            if key in BASE:
                ref = reference.loc[day]
                np.testing.assert_allclose([ic, *methods[key]],
                    [ref[key+"_ic"], ref[key+"_weight_1"], ref[key+"_weight_2"]], atol=1e-10, rtol=0)
            frames.setdefault(key, []).append(s.rename(day))
            w = methods.get(key, methods["manual"])
            if key == "equal_matched":
                w = equal
            w = dict(abc=[1/3]*3, lowvol=[0,0,1]).get(key, [*w, 0])
            record = dict(date=day, method=key, ic=ic, w_a=w[0], w_b=w[1], w_c=w[2],
                          fit_start=dates[i-4-LOOKBACK], fit_last_signal=dates[i-5],
                          fit_last_exit=day, rolling_fallback=fallback, n_universe=int(common.sum()),
                          n_score=int((s.notna() & eligible.iloc[i]).sum()),
                          n_eval=int((s.notna() & labels.iloc[i].notna()).sum()),
                          target="|".join(chosen.index))
            if key in CONTROLS or key == "manual_matched":
                target = controls.loc[chosen.index]
                diff = target.industry.value_counts(normalize=True).sub(
                    controls.industry.value_counts(normalize=True), fill_value=0)
                record.update(industry_tv=diff.abs().sum()/2,
                              abs_size=abs(target["size"].mean()), abs_vol=abs(target.vol.mean()))
            rows.append(record)
    return {k: pd.DataFrame(v) for k,v in frames.items()}, pd.DataFrame(rows)


def relative(nav, benchmark):
    """Common prefix only. Reject gaps or synthetic extension of a benchmark."""
    if (not benchmark.index.equals(nav.index[:len(benchmark)]) or len(benchmark) < 3
            or not nav.index.is_monotonic_increasing or not nav.index.is_unique):
        raise ValueError("benchmark requires a contiguous aligned prefix")
    n = nav.loc[benchmark.index]
    if not (np.isfinite(n) & np.isfinite(benchmark) & (n > 0) & (benchmark > 0)).all():
        raise ValueError("missing or invalid NAV")
    active = n.pct_change(fill_method=None) - benchmark.pct_change(fill_method=None)
    return dict(excess=n.iloc[-1]/n.iloc[0]-benchmark.iloc[-1]/benchmark.iloc[0],
                ir=active.mean()/active.std()*np.sqrt(252) if active.std() > 1e-12 else None)

def paired_net(after, before, step=5, block=8):
    """Circular block bootstrap on paired non-overlapping net holding-period returns."""
    if (not after.index.equals(before.index) or not after.index.is_unique
            or not after.index.is_monotonic_increasing or (len(after)-1) % step
            or not (np.isfinite(after) & np.isfinite(before) & (after > 0) & (before > 0)).all()):
        raise ValueError("need aligned positive NAV over complete rebalance intervals")
    x = pd.concat([after,before], axis=1).iloc[::step].pct_change(fill_method=None).iloc[1:]
    diff = x.iloc[:,0].to_numpy() - x.iloc[:,1].to_numpy()
    n = len(diff)
    if n < 3*block:
        raise ValueError("need at least three time blocks")
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n, size=(DRAWS, (n+block-1)//block))
    idx = (starts[:,:,None]+np.arange(block)).reshape(DRAWS,-1)[:,:n] % n
    lo, hi = np.quantile(diff[idx].mean(axis=1), [.025,.975])
    return dict(net_mean_delta=diff.mean(), net_ci_low=lo, net_ci_high=hi, net_periods=n)
