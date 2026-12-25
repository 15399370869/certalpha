"""Local-only, immutable pre-screen panels. Never put observations in a chat prompt."""
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic
from .factor_window import SCORE_VERSION, selection_sign

FILE = "exploration_pair_v1.npz"


def save_panel(folder, factor, returns, mask, *, calendar_ic=None):
    if mask is not None:
        factor = factor.where(mask.reindex_like(factor).fillna(False))
    if calendar_ic is None:
        calendar_ic = daily_rank_ic(factor, returns).reindex(factor.index)
    if not calendar_ic.index.equals(factor.index) or not returns.index.equals(factor.index) or not returns.columns.equals(factor.columns):
        raise ValueError("因子、标签与逐日 IC 未对齐")
    valid = calendar_ic.dropna().index
    if not len(valid):
        raise ValueError("没有可归档的有效截面")
    x = factor.loc[valid].to_numpy(dtype=float)
    y = returns.loc[valid].to_numpy(dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    days = np.array([str(d)[:10] for d in valid])
    names = np.array([str(s) for s in factor.columns])
    if len(set(days)) != len(days) or len(set(names)) != len(names):
        raise ValueError("配对面板日期或证券标识重复")
    path = Path(folder) / FILE
    calendar = np.array([str(d)[:10] for d in factor.index])
    with path.open("xb") as stream:
        np.savez_compressed(stream, dates=days, symbols=names, x=np.where(good,x,np.nan),
                            y=np.where(good,y,np.nan), calendar=calendar,
                            daily_ic=calendar_ic.to_numpy(dtype=float))
    return dict(version=1, sha256=sha256(path.read_bytes()).hexdigest(),
                dates_hash=sha256(days.tobytes()).hexdigest(),
                securities_hash=sha256(names.tobytes()+np.packbits(good).tobytes()).hexdigest(),
                start=str(days[0]), end=str(days[-1]), dates=len(days), cells=int(good.sum()))


def _load(root, experiment):
    from io import BytesIO
    ident = experiment["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}",ident):
        raise ValueError("无效实验编号")
    path=(Path(root)/ident/FILE).resolve()
    if path.parent.parent != Path(root).resolve():
        raise ValueError("面板路径异常")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=experiment["panel"]["sha256"]:
        raise ValueError("面板指纹不符")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        x, y = (pd.DataFrame(data[k],index=data["dates"],columns=data["symbols"]) for k in ("x","y"))
        if x.empty or not x.index.is_unique or not x.index.is_monotonic_increasing or not x.columns.is_unique:
            raise ValueError("配对面板日期或证券集合无效")
        scope = experiment.get("scope")
        if scope and (x.index[0],x.index[-1]) != (scope["metric_start"],scope["metric_end"]):
            raise ValueError("配对面板与登记的指标区间不一致")
        calendar = pd.Index(data["calendar"]) if "calendar" in data else None
        return x, y, calendar


def compare(root,parent,child):
    x,y,first=_load(root,parent)
    z,t,second=_load(root,child)
    calendar = first.union(second) if first is not None and second is not None else None
    # v1 archives always contain raw formula values. Apply the frozen sign
    # before measuring either leg on the common cross-section.
    sign = selection_sign(parent.get("design", {}))
    if sign != selection_sign(child.get("design", {})):
        raise ValueError("父子实验选股方向不同")
    design = parent.get("design", {}).get("trading_design") or {}
    return paired_metrics(x * sign,y,z * sign,t,calendar,design.get("label_horizon_days"))


def _segments(diff):
    result = []
    for idx in np.array_split(np.arange(len(diff)), 3):
        sub = diff.iloc[idx]
        result.append(dict(start=str(sub.index[0])[:10], end=str(sub.index[-1])[:10],
                           days=len(sub), rankic_delta=float(sub.mean())))
    return result


def paired_metrics(x, y, z, t, calendar, horizon, *, folder=None):
    from .statistical_validation import hac_mean, InferencePolicy
    originals = [daily_rank_ic(a,b).dropna() for a,b in ((x,y),(z,t))]
    sizes = [len(series) for series in originals]
    cells = [int((np.isfinite(a) & np.isfinite(b)).to_numpy().sum()) for a,b in ((x,y),(z,t))]
    days=x.index.intersection(z.index)
    names=x.columns.intersection(z.columns)
    x,y,z,t=[frame.loc[days,names] for frame in (x,y,z,t)]
    valid=np.isfinite(x)&np.isfinite(z)&np.isfinite(y)&np.isfinite(t)
    if ((y!=t)&valid).any().any():
        raise ValueError("共同样本的收益标签不一致")
    ic=pd.concat([daily_rank_ic(v.where(valid),y) for v in (x,z)],axis=1).dropna()
    if len(ic)<20:
        raise ValueError("共同有效截面不足20日")
    std=ic.std()
    diff = ic.iloc[:,1] - ic.iloc[:,0]
    inference = {"status":"insufficient","reason":"缺少完整交易日历或标签期限"}
    if calendar is not None and horizon:
        inference = hac_mean(diff.reindex(calendar), direction=1, policy=InferencePolicy(horizon=horizon))
    common = valid.loc[ic.index]
    result = dict(dates=len(ic), cells=int(common.to_numpy().sum()),
                start=str(ic.index[0])[:10], end=str(ic.index[-1])[:10],
                dates_hash=sha256(np.array(ic.index.astype(str),dtype="U10").tobytes()).hexdigest(),
                securities_hash=sha256(np.array(names.astype(str),dtype=str).tobytes()
                                       + np.packbits(common.to_numpy()).tobytes()).hexdigest(),
                original_dates=sizes, original_cells=cells,
                original_rankic=[float(s.mean()) if len(s) else None for s in originals],
                rankic_delta=float(diff.mean()), inference=inference,
                rankic=ic.mean().tolist(),
                icir=[float(m/s) if s>1e-12 else None for m,s in zip(ic.mean(),std)])
    if all(sizes):
        raw_delta = float(originals[1].mean() - originals[0].mean())
        result.update(original_rankic_delta=raw_delta, sample_effect=raw_delta-result["rankic_delta"])
    if len(diff) >= 60:
        result["segments"] = _segments(diff)
    if folder is not None:
        path = Path(folder) / "paired_daily_ic.csv"
        daily = pd.DataFrame(dict(stocks=common.sum(axis=1), parent=ic.iloc[:,0],
                                  child=ic.iloc[:,1], delta=diff))
        daily.to_csv(path, index_label="date", date_format="%Y-%m-%d", mode="x")
        result["daily"] = dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest())
    return result


def paired_turnover(parent, child, top_n, folder=None):
    """Daily equal-weight Top-N on the same contemporaneous roster, including day zero."""
    from .prescreen import turnover_daily_series
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("换手持股数量无效")
    if not parent.index.equals(child.index) or not parent.columns.equals(child.columns):
        raise ValueError("换手交易日或证券不一致")
    valid = np.isfinite(parent) & np.isfinite(child)
    if len(parent) < 20 or not valid.any(axis=1).all():
        return {"reason": "共同信号期不足 20 日或存在无可选证券的交易日"}
    series = [turnover_daily_series(frame.where(valid), n_top=top_n) for frame in (parent, child)]
    daily = pd.DataFrame({"eligible": valid.sum(axis=1), "parent": series[0], "child": series[1]})
    result = dict(top_n=top_n, start=str(daily.index[0])[:10], end=str(daily.index[-1])[:10],
                  days=len(daily), values=[float(s.mean()) for s in series],
                  method="prescreen_top_n_daily_one_way_v1")
    if folder is not None:
        path = Path(folder) / "paired_turnover.csv"
        daily.to_csv(path, index_label="date", date_format="%Y-%m-%d", mode="x")
        result.update(file=path.name, sha256=sha256(path.read_bytes()).hexdigest())
    return result


def verify_daily(folder, pair):
    """Recompute the published comparison from its immutable daily observations."""
    from io import BytesIO
    def read(proof, filename):
        path = folder / filename
        if path.is_symlink() or proof.get("file") != filename:
            raise ValueError("配对文件路径异常")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != proof.get("sha256"):
            raise ValueError("配对文件已变化")
        daily = pd.read_csv(BytesIO(raw), index_col="date", float_precision="round_trip")
        if daily.empty or not daily.index.is_unique or not daily.index.is_monotonic_increasing:
            raise ValueError("配对日历异常")
        return daily

    from .paired_style import verify_style
    if not verify_style(folder,pair.get("style")):
        return False
    daily = read(pair["daily"], "paired_daily_ic.csv")
    scores = daily[["parent", "child"]]
    sizes = daily["stocks"]
    if (len(daily) < 20 or len(pair["rankic"]) != 2 or len(pair["icir"]) != 2
            or not np.isclose(daily.delta.mean(), pair["rankic_delta"], atol=1e-12, rtol=0)
            or len(daily) != pair["dates"] or sizes.sum() != pair["cells"]
            or sizes.min() < 10 or not np.isfinite(daily.to_numpy()).all()
            or (sizes % 1 != 0).any() or (scores.abs() > 1.000000000001).any().any()
            or (daily.index[0],daily.index[-1]) != (pair["start"],pair["end"])
            or sha256(np.array(daily.index,dtype="U10").tobytes()).hexdigest() != pair["dates_hash"]
            or not np.allclose(scores.child-scores.parent, daily.delta, atol=1e-12, rtol=0)
            or not np.allclose(scores.mean(),pair["rankic"],atol=1e-12,rtol=0)):
        return False
    for actual, mean, std in zip(pair["icir"], scores.mean(), scores.std()):
        if std <= 1e-12:
            if actual is not None:
                return False
        elif actual is None or not np.isclose(actual, mean/std, atol=1e-12, rtol=1e-10):
            return False
    if "segments" in pair and (len(daily) < 60 or pair["segments"] != _segments(daily.delta)):
        return False
    if "sample_effect" in pair or "original_rankic_delta" in pair:
        a, b = pair["original_rankic"]
        if (not np.isfinite([a,b]).all() or max(abs(a),abs(b)) > 1.000000000001
                or not np.isclose(b-a, pair["original_rankic_delta"], atol=1e-12, rtol=0)
                or not np.isclose(b-a-daily.delta.mean(), pair["sample_effect"], atol=1e-12, rtol=0)):
            return False
    proof = pair.get("turnover")
    if proof is not None and not isinstance(proof, dict):
        return False
    if proof is not None and "values" in proof:
        turns = read(proof, "paired_turnover.csv")
        values = turns[["parent", "child"]]
        if (proof["method"] != "prescreen_top_n_daily_one_way_v1"
                or type(proof["top_n"]) is not int or proof["top_n"] < 1
                or len(turns) != proof["days"] or len(turns) < 20
                or (turns.index[0],turns.index[-1]) != (proof["start"],proof["end"])
                or not daily.index.isin(turns.index).all()
                or not np.isfinite(turns.to_numpy()).all() or (turns.eligible < 1).any()
                or (turns.eligible % 1 != 0).any() or (turns.eligible.loc[daily.index] < sizes).any()
                or (values.iloc[0] != 0).any() or (values < 0).any().any()
                or (values > 1.000000000001).any().any() or len(proof["values"]) != 2
                or not np.allclose(values.mean(),proof["values"],atol=1e-12,rtol=0)):
            return False
    return True


def replay_branch(plan, spec, history, returns, child, actions, *, folder=None, top_n=None):
    """Re-evaluate a frozen parent using the child's inputs, including pre-window history."""
    from copy import deepcopy
    from .branch_memory import window_edit
    from .evaluation_protocol import content_hash
    from .factor_window import signal_window, SIGNAL_VERSION
    from .lookahead import detect_lookahead
    from .orchestrator import compile_expression
    from .portfolio_execution import safe_portfolio_execution
    from .trade_journal import validate_journal

    baseline = plan["baseline"]
    design = baseline["design"]
    if (plan["expression"] != spec.expression or baseline["run_id"] != plan["parent_id"]
            or window_edit(baseline["expression"], spec.expression) != plan["edit"]
            or design["direction"] not in (-1, 1) or not design["trading_design"]
            or any(spec.params.get(k) != v for k,v in design.items())):
        raise ValueError("父子公式、方向或交易设计与登记计划不一致")
    parent_spec = deepcopy(spec)
    parent_spec.expression = baseline["expression"]
    fn = compile_expression(parent_spec, history)
    if detect_lookahead(fn, history)["lookahead"]:
        raise ValueError("父公式未通过前视检查")
    parent, _ = signal_window(fn(history), history)
    sign = selection_sign(design)
    parent, child = parent * sign, child * sign
    pair = paired_metrics(parent, returns.loc[parent.index], child, returns.loc[child.index],
                          history.index, int(spec.label.horizon), folder=folder)
    pair.update(mode="replay", signal_version=SIGNAL_VERSION, plan_hash=content_hash(plan),
                score_basis=SCORE_VERSION, selection_sign=sign)
    # Build a common tradable roster from contemporaneous scores only. A missing
    # forward label cannot be used when choosing holdings.
    days = parent.index.intersection(child.index)
    eligible = np.isfinite(parent.loc[days]) & np.isfinite(child.loc[days])
    if top_n is not None:
        pair["turnover"] = paired_turnover(parent.loc[days], child.loc[days], top_n, folder)
    journals, net = [], []
    cached = []
    def missing_net(reason):
        pair["net_reason"]=reason
        if (baseline.get("comparison") or {}).get("source")=="csmar":
            from .paired_style import branch_styles
            from .csmar_loader import CSMAR_DIR
            pair["style"]=branch_styles(parent.loc[days],child.loc[days],returns.loc[days],
                                        history.loc[days]["universe_member"],Path(CSMAR_DIR),folder=folder)
            pair["style"]["net_reason"]=reason
        return pair
    for signal in (parent, child):
        scores = signal.loc[days].where(eligible)
        run = safe_portfolio_execution(scores, history.loc[days], corporate_actions=actions,
                                       history_panel=history.loc[history.index < days[0]].tail(20),
                                       trading_design=design["trading_design"])
        journal = run.get("trade_journal") or {}
        if run["status"] != "COMPUTED" or journal.get("complete") is not True:
            return missing_net(run.get("reason") or "共同区间成交账本不完整")
        validate_journal(journal)
        journals.append(journal)
        net.append(run["summary"]["net_return"])
        cached.append((scores,journal,net[-1],run.get("protocol_hash")))
    if (journals[0]["dates"] != journals[1]["dates"]
            or journals[0]["identity"]["cost_hash"] != journals[1]["identity"]["cost_hash"]):
        return missing_net("配对成交日历或成本口径不一致")
    if (baseline.get("comparison") or {}).get("source")=="csmar":
        from .paired_style import branch_styles
        from .csmar_loader import CSMAR_DIR
        def execute(scores):
            for raw, journal, value, protocol in cached:
                if scores.equals(raw):
                    return journal,value,protocol
            leg=safe_portfolio_execution(scores, history.loc[days], corporate_actions=actions,
                                         history_panel=history.loc[history.index < days[0]].tail(20),
                                         trading_design=design["trading_design"])
            if leg.get("status")!="COMPUTED":
                raise ValueError(leg.get("reason") or "成交账本不完整")
            journal=leg["trade_journal"]
            validate_journal(journal)
            return journal,leg["summary"]["net_return"],leg["protocol_hash"]
        pair["style"]=branch_styles(parent.loc[days],child.loc[days],returns.loc[days],
                                    history.loc[days]["universe_member"],Path(CSMAR_DIR),
                                    folder=folder,execute=execute)
    pair.update(net_return=net, net_delta=net[1]-net[0],
                net_start=str(days[0])[:10], net_end=str(days[-1])[:10],
                journal_hashes=[j["sha256"] for j in journals])
    return pair
