"""USD historical research only. No broker, FX conversion or A-share protocol."""
from pathlib import Path
import ast
import hashlib
import io
import json
import math

import numpy as np
import pandas as pd

from .paper_trading import signal

BASE = Path(__file__).resolve().parents[2] / "global_indices"
VERSION = "20261212"
PROTOCOL = "us-open-usd/v1"
FEE = 0.0005
NAMES = {"SP500": "标普500", "NASDAQ100": "纳斯达克100"}
PINS = {
    "manifest": "8c98bb9148d6a3628e60bb351e6495669911e4110c896f8aa2a831d1d856698d",
    "benchmark": "4d3222df58b3ee9e8f80f10b100493fc5ac7ed5488c8a4443dc56dc2d60969a9",
    "SP500": "e77296bf0d784331bf5590ea0ada43ca01ff4f5e9b81e04383266f6656e5bde1",
    "NASDAQ100": "3db5de37e8cf75eeb65d874b233d947da4a9c0a734bc154173e64894956aecea",
}
FIELDS = ["open", "high", "low", "close", "volume"]


class Blocked(ValueError):
    """An input required by this specific simulation lacks sufficient evidence."""


def verified(path, expected):
    if not path.is_file():
        raise Blocked(f"本机尚未安装美股快照 {VERSION} 的 {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise Blocked(f"美股快照指纹不符：{path.name}")
    return io.BytesIO(data)


def load_snapshot(c):
    market = c["universe"]
    root = BASE / "equities" / VERSION
    hashes = json.load(verified(root / "manifest.json", PINS["manifest"]))["sha256"]
    used = {"manifest": PINS["manifest"], "benchmark": PINS["benchmark"], market: PINS[market]}

    def source(name):
        used[name] = hashes[name]
        return verified(root / name, hashes[name])

    mask = pd.read_parquet(verified(BASE / "pools" / VERSION / (market + ".parquet"), PINS[market]))
    benchmark = pd.read_parquet(verified(BASE / "datasets" / VERSION / "common.parquet", PINS["benchmark"]))[market]
    if not mask.index.equals(benchmark.index) or not benchmark.index.is_unique or not benchmark.index.is_monotonic_increasing:
        raise Blocked("成分矩阵与 FRED 交易日未对齐")
    mask.index = benchmark.index = benchmark.index.strftime("%Y-%m-%d")
    if c["start"] < mask.index[0] or c["end"] > mask.index[-1]:
        raise Blocked(f"数据覆盖 {mask.index[0]} 至 {mask.index[-1]}，不裁剪请求区间")
    days = mask.loc[c["start"]:c["end"]].index
    if len(days) < 2:
        raise Blocked("至少需要两个执行交易日")
    first = mask.index.get_loc(days[0])
    if first < 253:
        raise Blocked("需要前一交易日信号及 252 个预热交易日")
    mask = mask.loc[mask.index[first-253]:days[-1]]
    mask = mask.loc[:, mask.any()]
    if not (benchmark.loc[mask.index] > 0).all():
        raise Blocked("FRED 价格指数有缺口")
    bars = pd.read_parquet(source("daily.parquet"), filters=[
        (market, "=", True), ("date", ">=", mask.index[0]), ("date", "<=", days[-1])])
    def pivot(field):
        return bars.pivot(index="date", columns="ticker", values=field).reindex_like(mask)
    if not pivot(market).eq(True).equals(mask) or len(bars) != mask.sum().sum():
        raise Blocked("逐证券成分与独立股票池矩阵不符")
    ok = (bars.has_bar.eq(1) & bars.price_basis.eq("reported_usd")
          & np.isfinite(bars[FIELDS]).all(axis=1) & bars[FIELDS].gt(0).all(axis=1)
          & bars.high.ge(bars[["open", "close"]].max(axis=1))
          & bars.low.le(bars[["open", "close"]].min(axis=1)))
    bars["eligible"] = ok
    bars["unresolved"] = False
    bars["split_unknown"] = False
    pairs = pd.MultiIndex.from_frame(bars[["date","ticker"]])
    for name, matched, column in [
        ("distributions.csv", "cash_usd_matched", "cash_matched"),
        ("splits_and_adjustments.csv", "shares_per_prior_share_matched", "split_matched"),
    ]:
        events = pd.read_csv(source(name))
        aligned = events.set_index(["date","ticker"])[matched]
        if not aligned.index.is_unique:
            raise Blocked(f"公司行动重复：{name}")
        amount = aligned.reindex(pairs).to_numpy()
        if not np.allclose(amount, bars[column].to_numpy(), equal_nan=True):
            raise Blocked(f"公司行动与行情不符：{name}")
        unknown = pairs.isin(aligned.index) & ~np.isfinite(amount)
        bars["unresolved"] |= unknown
        if column == "split_matched":
            bars["split_unknown"] = unknown
    for name, keys in [("documented_terms.csv", ["date","ticker"]),
                       ("transitions.csv", ["first_new_session","old"])]:
        events = pd.read_csv(source(name))
        bars["unresolved"] |= pairs.isin(pd.MultiIndex.from_frame(events[keys]))
    payout = pd.read_csv(source("nasdaq_reported.csv"))
    payout = payout[~payout.duplicated(["date","ticker"], keep=False) & payout.type.eq("Cash") & payout.currency.eq("USD")]
    values = payout.set_index(["date","ticker"]).reindex(pairs)
    usd = pd.to_numeric(values.amount.str.replace("$","",regex=False), errors="coerce")
    bars["payment"] = np.where(np.isclose(usd, bars.cash_matched, atol=1e-5),
                               values.payment.fillna(""), "")
    return mask, bars, benchmark.loc[mask.index], used


def lookback(node):
    """Find the maximum history used by a causal OHLCV expression."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        op = node.func.id
        if op.startswith("ts_") or op == "delay":
            window = node.args[-1] if len(node.args) == 2 else None
            if not isinstance(window, ast.Constant) or type(window.value) is not int or not 1 <= window.value <= 252:
                raise Blocked("窗口必须为 1 至 252 的整数，禁止未来位移")
            return lookback(node.args[0]) + window.value - int(op not in ("ts_delta", "delay"))
    return max((lookback(child) for child in ast.iter_child_nodes(node)), default=0)


def compute(mask, bars, expr):
    # A limited subset of the shared compiler. Every cross-section is masked before evaluation.
    allowed = set(FIELDS) | {"rank", "abs", "log", "delay", "ts_mean", "ts_std", "ts_delta",
                             "ts_sum", "ts_min", "ts_max", "ts_rank"}
    if any(isinstance(n, ast.Name) and n.id not in allowed for n in ast.walk(ast.parse(expr, mode="eval"))):
        raise Blocked("美股仅支持 OHLCV、rank、abs、log、delay 和受限滚动算子")
    def matrix(field):
        return bars.pivot(index="date", columns="ticker", values=field).reindex_like(mask)
    valid = mask & matrix("eligible").eq(True)
    # Forward accumulation only. No future split factors enter a past signal.
    split = matrix("split_matched").fillna(1.0).cumprod()
    fields = {k: matrix(k).where(valid) * (1/split if k == "volume" else split) for k in FIELDS}
    panel = pd.concat({**fields, "universe_member": mask}, axis=1)
    panel.index = pd.to_datetime(panel.index)
    factors = [dict(expression=expr, weight=1.0)]
    scores = signal(panel, factors)
    scores.index = mask.index
    return scores


def replay(c, bars, scores, bench):
    cash = c["capital_usd"]
    holdings, pending = {}, []
    journal = {name: [] for name in ("daily","positions","orders","trades","actions")}
    by_day = {d: g.set_index("ticker") for d, g in bars.groupby("date")}
    dates = list(bench)
    previous = cash
    for i, day in enumerate(dates[1:]):
        quotes = by_day[day]
        prior = dates[i]
        rebalance = i % c["rebalance_days"] == 0
        target = set(holdings)
        if rebalance:
            ranked = scores.loc[prior].dropna().sort_values(ascending=False, kind="stable")
            if len(ranked) < c["top_n"] or ranked.nunique() < 2:
                raise Blocked(f"{prior} 有效信号不足或无区分度")
            target = set(ranked.head(c["top_n"]).index)
        symbols = sorted(target | holdings.keys())
        for sym in symbols:
            if sym not in quotes.index:
                raise Blocked(f"{day} {sym} 离池或代码变化，缺少可核实成交或结算依据")
            row = quotes.loc[sym]
            if not row.eligible or row.crosscheck != "within_2pct" or row.unresolved:
                raise Blocked(f"{day} {sym} 报价或公司行动未核实，禁止跳过或替补")
            if sym not in holdings:
                continue
            qty = holdings[sym]
            if pd.notna(row.split_matched):
                count = qty * row.split_matched
                if count <= 0 or not math.isclose(count, round(count), abs_tol=1e-8) or pd.notna(row.cash_matched):
                    raise Blocked(f"{day} {sym} 拆股零股或复合事件缺少结算规则")
                holdings[sym] = round(count)
                journal["actions"].append(dict(date=day, instrument=sym, type="split", before=qty, after=round(count)))
            if pd.notna(row.cash_matched):
                if not row.payment or row.payment <= day or row.cash_matched <= 0:
                    raise Blocked(f"{day} {sym} 分配金额或支付日缺乏核实")
                value = round(qty * row.cash_matched, 6)
                pending.append((row.payment, sym, value))
                journal["actions"].append(dict(date=day, instrument=sym, type="receivable", usd=value, payment=row.payment))
        # Cash is spendable only after the stated payment day.
        if rebalance:
            capital = cash + sum(n * quotes.at[k, "open"] for k,n in holdings.items())
            budget = capital * (1 - FEE) / (1 + FEE) / len(target)
            desired = {k: math.floor(budget / quotes.at[k, "open"]) if k in target else 0 for k in symbols}
            if any(not desired[k] for k in target):
                raise Blocked(f"{day} 资金不足以按整股持有全部目标")
            for sym in sorted(symbols, key=lambda k: desired[k] - holdings.get(k,0)):
                delta = desired[sym] - holdings.get(sym,0)
                if not delta:
                    continue
                price = float(quotes.at[sym,"open"])
                fee = abs(delta) * price * FEE
                cash -= delta * price + fee
                if cash < -1e-6:
                    raise Blocked(f"{day} 可用资金不足")
                order = dict(date=day, signal_date=prior, instrument=sym, shares=delta, open_usd=price)
                journal["orders"].append(order)
                journal["trades"].append(dict(**order, fee_usd=fee))
            holdings = {k:desired[k] for k in sorted(target)}
        for pay, sym, value in pending:
            if pay <= day:
                cash += value
                journal["actions"].append(dict(date=day, instrument=sym, type="paid", usd=value))
        pending = [entry for entry in pending if entry[0] > day]
        due = sum(item[2] for item in pending)
        equity = cash + due
        for sym, qty in holdings.items():
            close = float(quotes.at[sym,"close"])
            equity += qty * close
            journal["positions"].append(dict(date=day, instrument=sym, shares=qty, close_usd=close))
        journal["daily"].append(dict(date=day, cash_usd=cash, receivable_usd=due, equity_usd=equity,
                                     net_return=equity/previous-1, benchmark_close=bench[day]))
        previous = equity
    return dict(summary=dict(currency="USD", equity_usd=round(previous,2), net_return=previous/c["capital_usd"]-1,
                             trades=len(journal["trades"]), benchmark_price_return=bench[dates[-1]]/bench[dates[0]]-1,
                             benchmark_start_close=dates[0], independent_evaluation=False), trade_journal=journal)

def prepare(p, c):
    from .index_backtest import package_fingerprint, sha, write
    status = dict(id=p.name, config=c, historical_publication_verified=False, reasons=[])
    code = package_fingerprint()
    try:
        mask, bars, benchmark, sources = load_snapshot(c)
        days = mask.loc[c["start"]:].index
        run = bars[bars.date >= days[0]].copy()
        run["gap_reason"] = np.where(run.eligible, "NONE", "USD_BAR_UNVERIFIED")
        run.rename(columns={"ticker":"instrument","eligible":"has_market_row"})[
            ["date","instrument","has_market_row","gap_reason","price_basis","source_bar","crosscheck"]
        ].to_csv(p/"membership.csv", index=False, encoding="utf-8-sig")
        daily = [dict(date=d, members=len(g), expected=int(mask.loc[d].sum()),
                      missing_market_rows=int((~g.eligible).sum())) for d,g in run.groupby("date")]
        status.update(daily=daily, first_execution=days[0], last_execution=days[-1])
        write(p/"daily.json", daily)
        write(p/"metadata.json", dict(snapshot=VERSION, sha256=sources, price_index="FRED "+c["universe"],
              membership="shardul0701 SP500 a818d8c" if c["universe"]=="SP500" else "Nasdaq SOD (Qlib method)",
              history="global_indices/pools/README.md", quotes="global_indices/equities/README.md",
              scope="reconstructed effective dates, publication time and permanent identifiers not certified",
              fees_bps=FEE*10000, pricing="T-1 close signal, T open whole shares, no impact, no tax or FX",
              dividends="gross receivable at ex-date, spendable after verified payment date"))
        # Unmatched distributions are settlement events, not missing OHLCV.
        # Check these on held and targeted names in replay, never drop a name to fit.
        window = lookback(ast.parse(c["expression"], mode="eval"))
        if window > 252:
            raise Blocked("嵌套窗口需要超过 252 个预热交易日")
        needed = mask.index[252-window]
        bad = bars[(bars.date >= needed) &
                   (~bars.eligible | bars.split_unknown | bars.crosscheck.eq("review"))]
        if not bad.empty:
            sample = bad.sort_values(["date","ticker"]).iloc[0]
            raise Blocked(f"含预热期共 {len(bad)} 个未核实成分日，首条 {sample.date} {sample.ticker}。请核查美元报价、价差或公司行动")
        scores = compute(mask.iloc[252-window:-1], bars[bars.date.between(needed, days[-2])], c["expression"])
        bench = benchmark.iloc[252:].to_dict()
        scores = scores.loc[list(bench)[:-1]]
        run.to_parquet(p/"panel.parquet", index=False)
        scores.to_parquet(p/"scores.parquet")
        write(p/"benchmark.json", bench)
        replay(c, run, scores, bench)
        files = {n:sha(p/n) for n in ["request.json","panel.parquet","scores.parquet","metadata.json",
                                       "daily.json","membership.csv","benchmark.json"]}
        if code != package_fingerprint():
            raise Blocked("预检过程中代码变化，请重试")
        write(p/"contract.json", dict(schema="us-index-exploration/v1", config=c, code_sha256=code,
              files=files, protocol=PROTOCOL, first_signal=next(iter(bench)), first_execution=days[0],
              last_execution=days[-1], independent_evaluation=False))
        status.update(status="READY", contract_sha256=sha(p/"contract.json"))
    except Blocked as exc:
        status.update(status="BLOCKED", reasons=[str(exc)])
    write(p/"status.json", status)


def run(p, contract):
    from .index_backtest import read
    return replay(contract["config"], pd.read_parquet(p/"panel.parquet"),
                  pd.read_parquet(p/"scores.parquet"), read(p/"benchmark.json"))
