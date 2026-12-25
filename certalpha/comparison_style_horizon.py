"""Replay the five frozen development formulas. Run with python -m certalpha.comparison_style_horizon."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import expression_close_ledger as ledger
from . import research_comparison_v1 as rc
from .comparison_diversity import check_summary, formula
from .style_exposures import exposures


HORIZONS = (1, 3, 5, 10)
VARIANTS = ("原始", "仅市值", "仅行业", "双中性")


def residual(y, size=None, industry=None):
    """OLS via within-industry demeaning, including a separate intercept for each industry."""
    centered = y - (y.groupby(industry).transform("mean") if industry is not None else y.mean())
    if size is not None:
        x = size - (size.groupby(industry).transform("mean") if industry is not None else size.mean())
        denom = x.dot(x)
        if denom <= 0:
            raise ValueError("市值无截面变化")
        centered = centered - x * (x.dot(centered) / denom)
        if abs(x.dot(centered)) > 1e-8:
            raise ValueError("市值残差未对账")
    if industry is not None and centered.groupby(industry).mean().abs().max() > 1e-10:
        raise ValueError("行业残差未对账")
    return centered.round(12)


def labels(market, days, signals):
    close = market.close.loc[days]
    valid_price = close.gt(0) & np.isfinite(close)
    buy = market.buy.loc[days] & valid_price
    sell = market.sell.loc[days] & valid_price
    entry = close.where(buy).shift(-1)
    out = {}
    calendar = pd.Series(days, index=days)
    for h in HORIZONS:
        exit_price = close.where(sell).shift(-(1 + h))
        out[h] = ((exit_price / entry - 1).loc[signals], calendar.shift(-1-h).loc[signals])
    return out, calendar.shift(-1).loc[signals]


def calculate(out=rc.OUT):
    trial = out / "factorial"
    inventory = rc.read(trial / "diversity.json")
    manifest = rc.read(trial / "protocol.json")
    cfg = manifest["protocol"]
    if cfg != json.loads(json.dumps(rc.PROTOCOL)) or cfg["delayed_comparison"] != "2023" or cfg["final_holdout_used"]:
        raise ValueError("协议不匹配")
    inputs = {k: rc.digest(trial / (k + ".json")) for k in ("protocol", "attempts", "results")}
    inputs.update(panel=rc.digest(out / "panel.parquet"), score_code=rc.digest(Path(rc.__file__)),
                  execution_code=rc.digest(Path(ledger.__file__)))
    if (any(inventory["hashes"][k] != v for k, v in inputs.items())
            or inputs["score_code"] != manifest["code_sha256"] or inputs["execution_code"] != manifest["engine_sha256"]
            or inputs["panel"] != manifest["panel"]["sha256"]):
        raise ValueError("冻结输入与归档指纹不符")
    market = rc.Market(out)
    days = market.close.loc["2023"].index
    signals = days[::cfg["rebalance_days"]]
    size, industry, files = exposures(signals, market.close.columns, rc.ROOT / "data_csmar")
    returns, entry_dates = labels(market, days, signals)
    attempts = rc.read(trial / "attempts.json")
    terms = {formula(a["terms"]): a["terms"] for arm in attempts.values() for a in arm if a["terms"]}
    summary, details, coverage, original_scores = [], [], [], {}
    for fid, canonical in inventory["formulas"].items():
        scores = rc.score_for(market, terms[tuple(map(tuple, canonical))]).loc[days]
        check_summary(market.run(scores, 2023), inventory["replayed_summaries"][fid])
        sampled = scores.loc[signals]
        original_scores[fid] = sampled
        versions = {kind: pd.DataFrame(np.nan, index=signals, columns=scores.columns) for kind in VARIANTS}
        for t, row in sampled.iterrows():
            valid = row.notna()
            common = valid & size.loc[t].notna() & industry.loc[t].notna()
            y, x, g = row[common], size.loc[t, common], industry.loc[t, common]
            if len(y) < cfg["top_n"] or y.var() <= 0:
                raise ValueError(f"{fid} {t} 有效截面不足")
            for kind, vector in zip(VARIANTS, (y, residual(y, x), residual(y, industry=g), residual(y, x, g)), strict=True):
                versions[kind].loc[t, common] = vector
            coverage.append(dict(formula=fid, date=t, base=int(valid.sum()),
                                 size=int((valid & size.loc[t].notna()).sum()),
                                 industry=int((valid & industry.loc[t].notna()).sum()), joint=len(y),
                                 r2=1 - versions["双中性"].loc[t, common].var() / y.var()))
        for kind, score in versions.items():
            pnl = market.run(score.reindex(days), 2023)
            for h in (HORIZONS if kind == "原始" else (5,)):
                # The raw decay diagnostic uses the original formula population.
                # The four-way style comparison always uses the identical complete-case cross-section.
                panels = [("style", score)] if h == 5 else []
                if kind == "原始":
                    panels.append(("horizon", sampled))
                frame, ends = returns[h]
                for analysis, panel in panels:
                    for t in signals:
                        values = pd.concat([panel.loc[t].rename("s"), frame.loc[t].rename("r")], axis=1).dropna()
                        rho = (values.s.rank().corr(values.r.rank()) if len(values) >= 2
                               and values.nunique().min() > 1 else np.nan)
                        details.append(dict(formula=fid, analysis=analysis, variant=kind, signal=t,
                                            entry=entry_dates[t], exit=ends[t], horizon=h, n_scores=panel.loc[t].count(),
                                            n_labels=len(values), rank_ic=rho))
            summary.append(dict(formula=fid, variant=kind, **pnl))
    # How much of the score difference between two formulas projects onto the two controls?
    pair_r2 = {}
    for a, b in combinations(original_scores, 2):
        r2s = []
        for t, delta in (original_scores[a] - original_scores[b]).iterrows():
            common = delta.notna() & industry.loc[t].notna() & size.loc[t].notna()
            y = delta[common]
            if y.var() > 0:
                r2s.append(1 - residual(y, size.loc[t, common], industry.loc[t, common]).var() / y.var())
        pair_r2[f"{a}/{b}"] = float(np.mean(r2s))
    return (pd.DataFrame(summary), pd.DataFrame(details), pd.DataFrame(coverage),
            dict(inputs=inputs, style_source_sha256=files, code_sha256=rc.digest(Path(__file__)),
                 mean_pair_score_difference_r2=pair_r2, raw_replays_verified=list(original_scores)))


def publish(out=rc.OUT):
    pnl, detail, coverage, manifest = calculate(out)
    folder = out / "factorial" / "style_horizon_2023"
    folder.mkdir(exist_ok=True)
    style_ic = (detail[detail.analysis == "style"].groupby(["formula", "variant"]).rank_ic
                .agg(rank_ic="mean", valid_dates="count").reset_index())
    style = pnl.merge(style_ic, on=["formula", "variant"], validate="one_to_one")
    counts = coverage.groupby("formula")[["base", "size", "industry", "joint"]].sum()
    rates = counts[["size", "industry", "joint"]].div(counts.base, axis=0).add_suffix("_coverage")
    style = style.join(rates, on="formula").join(coverage.groupby("formula").r2.mean().rename("joint_score_r2"), on="formula")
    decay = detail[detail.analysis == "horizon"].copy()
    shared = sorted(set.intersection(*(set(g.loc[g.rank_ic.notna(), "signal"])
                                       for _, g in decay.groupby(["formula", "horizon"]))))
    if not shared:
        raise ValueError("各公式与持有期没有共同有效信号日")
    rows = []
    for (fid, h), group in decay.groupby(["formula", "horizon"]):
        aligned = group[group.signal.isin(shared)]
        row = dict(formula=fid, horizon=h, all_valid_dates=group.rank_ic.count(),
                   common_dates=len(aligned), rank_ic=aligned.rank_ic.mean(),
                   positive_days=int(aligned.rank_ic.gt(0).sum()))
        signs = []
        for q in range(1, 5):
            ranks = aligned.loc[aligned.signal.dt.quarter == q, "rank_ic"]
            row[f"q{q}_ic"] = ranks.mean()
            row[f"q{q}_n"] = len(ranks)
            if len(ranks):
                signs.append(int(np.sign(ranks.mean())))
        row["positive_quarters"] = signs.count(1)
        row["valid_quarters"] = len(signs)
        rows.append(row)
    decay_table = pd.DataFrame(rows)
    tables = dict(style=style, horizon=decay_table, daily_rank_ic=detail, daily_coverage=coverage)
    for name, frame in tables.items():
        frame.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    rc.write(folder / "manifest.json", manifest)
    lines = ["# 五个冻结公式的风格与持有期检验", "",
             "2023 年开发比较区间，使用原归档历史沪深 300 成分和 CSMAR 总回报复权收盘价。五个公式在原股票池重放的净收益、回撤、佣金、印花税及日期全部与归档一致。",
             "", "## 表一　风格中性化对照", "",
             "每 5 个交易日收盘打分，同日有公式、市值和行业的股票构成四种版本的共同截面。原始分数、对数流通市值回归残差、行业内去均值残差、行业内同时剔除规模后的残差分别选前 30 名。每个行业均有自己的截距。市值取当日 Dsmvosd，行业取 CSMAR 申万 2021（P0218）按 ImplementDate 生效的最后记录、代码前两位。冻结行情未包含风格字段，两项风格数据在本次追加。该行业复原依据生效日，缺少供应商当时交付版本。",
             "", "100 万元起始资金，下一交易日收盘按原账本成交，双边佣金各 0.03%、卖出印花税 0.05%，无滑点及冲击。净收益为全年组合结果。5 日 RankIC 为各有效信号日截面 Spearman 的等权均值。覆盖率的分母是各公式在全部信号日有分数的股票日数；R² 是市值与行业对原分数的逐日截面解释率均值。",
             "", "| 公式 | 版本 | 成本后净收益 | 最大回撤 | 5 日 RankIC（天数） | 市值覆盖 | 行业覆盖 | 共同覆盖 | 原分数双中性 R² |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in style.itertuples():
        lines.append(f"| {r.formula} | {r.variant} | {r.net_return:.2%} | {r.max_drawdown:.2%} | {r.rank_ic:+.4f}（{r.valid_dates}） | {r.size_coverage:.2%} | {r.industry_coverage:.2%} | {r.joint_coverage:.2%} | {r.joint_score_r2:.2%} |")
    pairs = manifest["mean_pair_score_difference_r2"]
    lo, hi = min(pairs, key=pairs.get), max(pairs, key=pairs.get)
    lines += ["", f"在两公式均可评估的截面上，对它们每天的原始分数之差回归，再按信号日等权平均。10 对公式中，行业和规模对分数差的解释率从 {pairs[lo]:.2%}（{lo}）到 {pairs[hi]:.2%}（{hi}）。该比例衡量分数差异，组合收益变化另见上表。",
              "", "## 表二　原公式分段 RankIC 与方向一致性", "",
              "按信号日所在自然季度分段。T 日收盘信号，固定 T+1 收盘为买点，T+1+h 收盘为卖点。以交易所交易日计，仅在买点可买、卖点可卖且两端价格均有效时构造复权收益标签。受限个股直接缺失，无顺延。候选以 T 日成员及有效原始分数为准。RankIC 衡量选股顺序，标签为费用前收益。",
              "", f"全期共 {coverage.date.nunique()} 个原定信号日。各持有期单独可算天数列于表中；为直接比较期限，分季和全期 IC 均使用五个公式、四个期限共同有效的 {len(shared)} 个日期（{shared[0].date()} 至 {shared[-1].date()}）。各期限采用该期限可成交且已到期的股票。正向比例以原公式‘高分优先’为基准。10 日标签存在相邻窗口重叠，天数只表示观测数。",
              "", "| 公式 | 持有期 | 单期限有效天数 | 一季度 IC（天） | 二季度 IC（天） | 三季度 IC（天） | 四季度 IC（天） | 全期 IC | 正向日／共同日 | 正向季／有效季 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        quarters = " | ".join(f"{row[f'q{q}_ic']:+.4f}（{row[f'q{q}_n']}）" for q in range(1, 5))
        lines.append(f"| {row['formula']} | {row['horizon']} 日 | {row['all_valid_dates']} | {quarters} | {row['rank_ic']:+.4f} | {row['positive_days']}/{row['common_dates']} | {row['positive_quarters']}/{row['valid_quarters']} |")
    lines += ["", "本次是冻结公式的事后开发诊断，最终封存区间未动用。单年的净收益与分段 IC 用于解释本轮历史表现。",
              "", "[中性化数据表](style.csv) · [分段数据表](horizon.csv) · [逐日标签日期、样本数与 IC](daily_rank_ic.csv) · [逐日覆盖与 R²](daily_coverage.csv) · [输入指纹与十对分数差解释率](manifest.json)"]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(folder / "report.md")


if __name__ == "__main__":
    publish()
