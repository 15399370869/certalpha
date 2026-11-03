# -*- coding: utf-8 -*-
"""premium 锚点复测: 池A 7 因子 walk-forward vs 全样本权重 IC 差."""
import json, sys, time
sys.path.insert(0, ".")
from pathlib import Path
from certalpha._paths import CACHE_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.combination import deterministic_combinations
from certalpha.value_loader import attach_value_panels, attach_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels

t0 = time.time()
cache = Path("../data/akshare_cache/zz1000")
bundle = build_panel(cache)
DATA_DIR = Path("../data")
attach_value_panels(bundle, DATA_DIR / "fund_cache" / "value",
                    fields=("pe_ttm", "pb", "ps", "total_mv", "peg"))
est = load_estimate_panels(DATA_DIR / "fund_cache" / "estimate",
                           bundle.panel.index, bundle.codes,
                           fields=("rpt_cnt_3m", "rating_num"))
fin = load_finance_panels(DATA_DIR / "fund_cache" / "finance",
                          bundle.panel.index, bundle.codes)
attach_panels(bundle, {**est, **fin})
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
fwd = build_fwd_returns(bundle.close.loc[:, bundle.codes], 5,
                        bundle.open_.loc[:, bundle.codes], timing="next_open")
print(f"面板 {time.time()-t0:.0f}s", flush=True)

pool = [r for r in json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
        if r.get("passed_off")]
if len(sys.argv) > 1 and sys.argv[1] == "v15":
    fv = json.load(open("certalpha_runs/final_verified.json", encoding="utf-8"))
    items = fv if isinstance(fv, list) else fv.get("passed", [])
    pool = [{"expr": r.get("expr") or r.get("expression"), "passed_off": True} for r in items]
if len(sys.argv) > 1 and sys.argv[1] == "cross":
    new4 = [
        "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)",
        "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),60)",
        "rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)",
        "ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)",
    ]
    pool = [{"expr": e, "passed_off": True} for e in new4] + pool
print("池大小:", len(pool))
panels, ids = {}, []
for i, r in enumerate(pool):
    spec = FactorSpec(factor_id=f"p{i}", hypothesis="h", economic_rationale="r",
                      expression=r["expr"])
    try:
        fn = compile_expression(spec, panel)
        mat = fn(panel) if callable(fn) else fn
        panels[r["expr"]] = mat
        ids.append(r["expr"])
    except Exception as e:
        print("compile fail:", r["expr"][:50], type(e).__name__, e)
# in-sample 权重需要每因子 mean_rankic(全样本), 这正是 premium 度量的"事后最优"
from certalpha.prescreen import daily_rank_ic
import numpy as np
pf = []
for e in ids:
    ics = daily_rank_ic(panels[e], fwd)
    pf.append({"expression": e, "mean_rankic": float(np.nanmean(ics)),
               "icir": float(np.nanmean(ics) / np.nanstd(ics, ddof=1))})
res = deterministic_combinations(pf, panels, fwd)
for k in ("ic_weighted", "directional_weighted"):
    d = res.get(k) or {}
    print(k, "| mean_rankic=", d.get("mean_rankic"), "| wf=", d.get("walkforward_mean_rankic"),
          "| premium=", d.get("in_sample_premium"))
if "in_sample_premium_error" in res:
    print("ERR:", res["in_sample_premium_error"])
