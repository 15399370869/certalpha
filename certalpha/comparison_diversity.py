"""Retrospective diversity of the frozen four-arm comparison. No model calls."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from . import research_comparison_v1 as rc
from . import expression_close_ledger as ledger


def formula(terms):
    """Exact signed equal-weight coefficients, retaining zero terms' availability mask."""
    rc.valid({"terms": terms, "hypothesis": "audit"})
    coeff = defaultdict(Fraction)
    for atom, window, sign in terms:
        coeff[atom, window] += Fraction(sign, len(terms))
    return tuple((a, w, v.numerator, v.denominator) for (a, w), v in sorted(coeff.items()))


def closing_weights(daily, journal, codes):
    """Mark yesterday's holdings, then apply actual fills; include end-of-day cash."""
    codes = list(codes)
    pos = {c: i for i, c in enumerate(codes)}
    moves = defaultdict(list)
    for fill in journal["executions"]:
        moves[fill["date"]].append(fill)
    amounts = np.zeros(len(codes))
    weights = []
    for row, pnl in zip(daily, journal["holding_pnl"], strict=True):
        day = row["date"]
        if pnl["date"] != day:
            raise ValueError("持仓损益与净值日期不符")
        for c, change in pnl["by_code_cny"].items():
            amounts[pos[c]] += change
        for fill in moves.pop(day, []):
            side = {"buy": 1, "sell": -1}[fill["side"]]
            amounts[pos[fill["code"]]] += side * fill["filled_cny"]
        total = row["equity"]
        values = np.append(amounts, row["cash_cny"])
        if (total <= 0 or not np.isfinite(values).all() or values.min() < -1e-6
                or not np.isclose(values.sum(), total, rtol=1e-11, atol=1e-6)):
            raise ValueError("收盘持仓加现金与账本无法对账")
        weights.append(values / total)
    if moves:
        raise ValueError("成交日期超出估值区间")
    return np.stack(weights)


def representatives(ids, distances, threshold):
    """Maximum pairwise-separated subset. Deterministic tie-break, no return ranking."""
    ids = sorted(set(ids))
    for size in range(len(ids), 0, -1):
        for group in combinations(ids, size):
            if all(distances[a,b] >= threshold for a,b in combinations(group,2)):
                return list(group)
    return []


def check_summary(current, archived):
    if current.keys() != archived.keys() or any(
        not (np.isclose(current[k], v, atol=1e-12, rtol=0) if isinstance(v, float)
             else current[k] == v) for k,v in archived.items()):
        raise ValueError("重放结果与原候选的冻结回测摘要不一致")


def failed_stage(row):
    """Infer only boundaries that the frozen experiment actually persisted."""
    if row.get("terms") is not None or row.get("failure_stage") != "generation":
        raise ValueError("该记录不属于生成失败")
    if "response" not in row:
        # The runner stores response before JSON parsing. A model-identity
        # conflict aborts the run rather than appending an attempt.
        return dict(id=row["id"], stage="before_response_archive",
                    request_recorded="request" in row, response_recorded=False,
                    response_at_provider="unknown", json_parse="not_reached",
                    formula_check="not_reached", backtest="not_reached",
                    archived_error=row.get("failure_reason"),root_cause="unknown")
    import json
    try:
        parsed = json.loads(row["response"])
    except (ValueError, TypeError):
        return dict(id=row["id"],stage="response_json",response_recorded=True,
                    json_parse="failed",formula_check="not_reached",backtest="not_reached")
    try:
        rc.valid(parsed)
    except (KeyError, ValueError, TypeError):
        return dict(id=row["id"],stage="proposal_validation",response_recorded=True,
                    json_parse="passed",formula_check="failed",backtest="not_reached")
    raise ValueError("失败记录与已存响应不一致，请核查生成路径")


def pair_signals(left, right, picks_left, picks_right, top_n):
    """Cross-sectional Spearman on common valid names; each target uses its own eligible set."""
    if not left.index.equals(right.index) or not left.columns.equals(right.columns):
        raise ValueError("两侧信号日期或证券轴不一致")
    rows = []
    for when in left.index:
        day = when.date().isoformat()
        x, y = left.loc[when], right.loc[when]
        common = x.notna() & y.notna()
        a, b = x[common], y[common]
        rho = None
        if len(a)>=2 and a.nunique()>1 and b.nunique()>1:
            rho = float(a.rank(method="average").corr(b.rank(method="average")))
        la, lb = picks_left[day], picks_right[day]
        overlap = len(set(la) & set(lb))
        rows.append(dict(day=day, common_valid=int(common.sum()), rho=rho,
                         picks_a=len(la), picks_b=len(lb),common_picks=overlap,
                         overlap_fraction=overlap/top_n if len(la)==len(lb)==top_n else None))
    rhos = [r["rho"] for r in rows if r["rho"] is not None]
    ratios = [r["overlap_fraction"] for r in rows if r["overlap_fraction"] is not None]
    counts = [r["common_picks"] for r in rows]
    return dict(signal_days=len(rows),defined_rho_days=len(rhos),full_top_days=len(ratios),
                mean_spearman=float(np.mean(rhos)) if rhos else None,
                mean_common=float(np.mean(counts)),min_common=min(counts),max_common=max(counts),
                mean_overlap=float(np.mean(ratios)) if ratios else None, daily=rows)


def calculate(out):
    trial = out/"factorial"
    manifest = rc.read(trial/"protocol.json")
    result = rc.read(trial/"results.json")
    log = rc.read(trial/"attempts.json")
    hashes = {k:rc.digest(trial/(k+".json")) for k in ("protocol","attempts","results")}
    if (hashes["protocol"] != result["protocol_sha256"] or hashes["attempts"] != result["attempts_sha256"]
            or rc.read(out/"panel_meta.json") != manifest["panel"]
            or rc.digest(Path(rc.__file__)) != manifest["code_sha256"]
            or rc.digest(Path(ledger.__file__)) != manifest["engine_sha256"]):
        raise ValueError("协议、逐次记录、面板元数据或原回测代码与冻结版本不符")
    cfg = manifest["protocol"]
    if cfg["final_holdout_used"] is not False or cfg["delayed_comparison"] != "2023":
        raise ValueError("仅允许本轮开发期比较")
    if set(log) != set(rc.ARMS) or set(result["evaluations"]) != set(rc.ARMS):
        raise ValueError("实验组不完整")
    market = rc.Market(out)  # also verifies parquet bytes
    close = market.close.loc[cfg["delayed_comparison"]]
    dates = close.index
    cache, profiles, summaries, attempts = {}, {}, {}, []
    failures, signals, picks = [], {}, {}
    # The cache is local to one validated dataset/protocol/engine and one window.
    for arm in rc.ARMS:
        rows = log[arm]
        if len(rows) != cfg["attempts_per_arm"]:
            raise ValueError("尝试数与冻结分母不符")
        complete = 0
        for i,(row, archived) in enumerate(zip(rows,result["evaluations"][arm],strict=True),1):
            if row["id"] != f"{arm}-{i}" or (row["terms"] is None) != (archived is None):
                raise ValueError("候选身份或评估槽位不一致")
            attempt = dict(id=row["id"],arm=arm,status=row["status"],failure_stage=row["failure_stage"],formula_id=None)
            attempts.append(attempt)
            if archived is None:
                failures.append(failed_stage(row))
                continue
            complete += 1
            key = formula(row["terms"])
            if key not in cache:
                fid = f"F{len(cache)+1:02}"
                score = rc.score_for(market,row["terms"]).loc[dates]
                daily, stats, journal = ledger.simulate(close,score,cfg,buy_ok=market.buy.loc[dates],sell_ok=market.sell.loc[dates])
                sampled = score.iloc[::cfg["rebalance_days"]]
                signals[fid] = sampled
                picks[fid] = {r["date"]: list(r["scores"]) for r in journal["signals"]}
                for when, values in sampled.iterrows():
                    ranked = values.dropna().sort_values(ascending=False,kind="stable").head(cfg["top_n"])
                    if list(ranked.index) != picks[fid][when.date().isoformat()]:
                        raise ValueError("信号排名与实际引擎选股名单不一致")
                eq = np.array([r["equity"] for r in daily])
                summaries[fid] = dict(net_return=daily[-1]["net_return"],max_drawdown=float((eq/np.maximum.accumulate(eq)-1).min()),
                    commission=stats["commission"],stamp_tax=stats["stamp_tax"],days=len(dates),
                    start=daily[0]["date"],end=daily[-1]["date"])
                profiles[fid] = closing_weights(daily,journal,close.columns)
                cache[key] = fid
            fid = cache[key]
            check_summary(summaries[fid],archived)
            attempt["formula_id"] = fid
        if complete != result["actual_full"][arm]:
            raise ValueError("可回测数与原结果不一致")
    distances = {(a,b): float(np.abs(profiles[a]-profiles[b]).sum(axis=1).mean()/2)
                 for a,b in combinations(sorted(profiles),2)}
    counts = {}
    for arm in [*rc.ARMS,"all"]:
        rows = [x for x in attempts if arm=="all" or x["arm"]==arm]
        ids = [x["formula_id"] for x in rows if x["formula_id"]]
        counts[arm] = dict(attempted=len(rows),tested=len(ids),unique=len(set(ids)),
                           duplicate_rate=1-len(set(ids))/len(ids) if ids else None,
                           representatives={str(t):representatives(ids,distances,t) for t in (.1,.2,.3)})
    return dict(schema="research-comparison-diversity/v2", generation_failures=failures,
                target_top_n=cfg["top_n"],rebalance_days=cfg["rebalance_days"], hashes={**hashes,"panel":manifest["panel"]["sha256"],
                "score_code":manifest["code_sha256"],"execution_code":manifest["engine_sha256"],
                "diagnostic_code":rc.digest(Path(__file__))}, start=str(dates[0].date()),end=str(dates[-1].date()),days=len(dates),
                metric="mean daily half-L1 distance of closing asset weights including cash",
                selection="maximum pairwise-separated subset, sorted formula IDs break ties",
                primary_descriptive_threshold=.2, counts=counts,attempts=attempts,
                formulas={v:k for k,v in cache.items()}, pairwise=[dict(a=a,b=b,mean_active_share=v,
                    signal_comparison=pair_signals(signals[a],signals[b],picks[a],picks[b],cfg["top_n"]))
                    for (a,b),v in distances.items()],
                replayed_summaries=summaries)
