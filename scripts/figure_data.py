# -*- coding: utf-8 -*-
"""nature-figure 证据图数据导出: 入池复合因子的完整证据链.

面板对应 Figure 1 (a-d):
  a 闸门漏斗: 1110候选→38快速→7多样→4官方→1入池 (对数柱)
  b 复合因子分层组合净值(train/val/holdout 标注, next_open 5d)
  c 滚动12月 RankIC (复合, 零线+holdout 起点竖线)
  d 初筛假阴性率: 累计复核数 vs 发现错杀数 (4241 穷举)
输出 figure_data.json 供绘图脚本消费.
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from pathlib import Path

from certalpha._paths import DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.value_loader import attach_value_panels, attach_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels

t0 = time.time()
bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/zz1000"))
attach_value_panels(bundle, Path(f"{DATA_DIR}/fund_cache/value"))
est = load_estimate_panels(Path(f"{DATA_DIR}/fund_cache/estimate"),
                           bundle.panel.index, bundle.codes,
                           fields=("rpt_cnt_3m", "rating_num"))
fin = load_finance_panels(Path(f"{DATA_DIR}/fund_cache/finance"),
                          bundle.panel.index, bundle.codes)
attach_panels(bundle, {**est, **fin})
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close.loc[:, bundle.codes]
open_ = bundle.open_.loc[:, bundle.codes]
fwd = build_fwd_returns(close, 5, open_, timing="next_open")
print(f"面板 {close.shape} | {time.time()-t0:.0f}s", flush=True)

# ── 入池复合表达式(与 confirm 入池版逐字一致) ──
vs = [r for r in json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
      if r.get("passed_off")]
new4 = [
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)",
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),60)",
    "rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)",
    "ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)",
]
expr = "rank(" + " + ".join(f"rank({e})" for e in new4 + [v["expr"] for v in vs]) + ")"

def eval_window(f):
    ratio = f.notna().mean(axis=1)
    valid = ratio.index[ratio >= 0.5]
    return valid[0] if len(valid) else None

spec = FactorSpec("pool", "x", "x", expr)
fn = compile_expression(spec, panel)
f = fn(panel)
f = f.loc[f.index >= eval_window(f)]
fwd5 = fwd.reindex(f.index).reindex(columns=f.columns)

# ── b: 分层组合净值(5分位, 周频再平衡口径=每日IC但组合按日收益累乘) ──
ranks = f.rank(axis=1, pct=True)
top = ranks >= 0.8
bot = ranks <= 0.2
port_ret = (fwd5.where(top).mean(axis=1) - fwd5.where(bot).mean(axis=1))
port_ret = port_ret.fillna(0) / 5.0   # 5日前视收益摊到日频
nav = (1 + port_ret).cumprod()
nav = nav / nav.iloc[0]
nav_dates = [str(d)[:10] for d in nav.index]
nav_vals = nav.to_numpy(np.float64).round(6).tolist()

# ── c: 滚动12月 RankIC ──
def daily_ic_row(t):
    x, y = f.iloc[t].to_numpy(np.float64), fwd5.iloc[t].to_numpy(np.float64)
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 50:
        return np.nan
    rx = pd.Series(x[ok]).rank().to_numpy()
    ry = pd.Series(y[ok]).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])

ic = np.array([daily_ic_row(t) for t in range(len(f) - 5)])
ic_dates = [str(d)[:10] for d in f.index[5:]]
ic_s = pd.Series(ic, index=f.index[5:])
roll = ic_s.rolling(252, min_periods=120).mean()
print(f"日IC: mean={np.nanmean(ic):.4f} ICIR={np.nanmean(ic)/(np.nanstd(ic,ddof=1)+1e-12):.3f}", flush=True)

# ── d: 初筛假阴性穷举曲线 ──
fx_n, fx_k = [], []
k = 0
for i, line in enumerate(open("certalpha_runs/ps_fullverify.jsonl", encoding="utf-8")):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get("official_pass"):
        k += 1
    if (i + 1) % 100 == 0:
        fx_n.append(i + 1); fx_k.append(k)

out = {
    "funnel": {"candidates": 1110, "fast_pass": 38, "diverse": 7,
               "official_pass": 4, "confirm_admitted": 1,
               # legacy_hardcoded=旧硬编码值(保留为历史); 权威分母=闸门运行时实测 8928, 见 ws_...ba5394 ledger stages.dsr_population
               "legacy": {"mine1000_candidates": 4460, "trials_ledger_hardcoded_old": 8904, "trials_ledger_gate_measured": 8928}},
    "nav": {"dates": nav_dates, "values": nav_vals,
            "holdout_start": "2026-03-02",   # confirm 实际终审切点(见 run ws_20260905_133856_516f5b)
            "train_end": "2022-12-31", "val_end": "2023-12-31"},
    "rolling_ic": {"dates": ic_dates, "daily": [None if np.isnan(v) else round(float(v), 5) for v in ic],
                   "roll252": [None if v != v else round(float(v), 5) for v in roll.to_numpy()]},
    "fn_curve": {"n": fx_n, "k": fx_k, "total_rejected": 4241, "fn_found": 15},
    "gate_readings": {"rankic": 0.06117, "icir": 0.8085, "dsr": 1.0, "pbo": 0.269,
                      "wf_icir": 5.6046, "holdout_ic": 0.04342, "sharpe": 2.734,
                      "ann_ret": 0.4773, "max_dd": -0.333, "annual_turnover": 47.13},
}
json.dump(out, open("certalpha_runs/figure_data.json", "w", encoding="utf-8"),
          ensure_ascii=False)
print(f"写出 figure_data.json | {time.time()-t0:.0f}s")
