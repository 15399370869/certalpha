# -*- coding: utf-8 -*-
"""价值族首批实测: 估值变量端到端 + 与价量池A独立性检验.

1. build_panel(HS300) + attach_value_panels → 官方 prescreen 8 个价值因子
2. 与池A 7 因子(train-only 过闸)做截面相关 → 验证"跨风格族"假设
3. 口径: 5日持有 + next_open(与工作台一致), train-only 选择纪律不适用
   (价值因子是固定表达式, 非搜索产物, 直接官方口径评估)
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from certalpha._paths import CACHE_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.value_loader import attach_value_panels
from pathlib import Path

t0 = time.time()
universe = sys.argv[1] if len(sys.argv) > 1 else "hs300"
cache = Path("../data/akshare_cache") / universe if universe != "hs300" else CACHE_DIR
bundle = build_panel(cache)
n = attach_value_panels(bundle, Path("../data/fund_cache/value"),
                        fields=("pe_ttm", "pb", "ps", "total_mv", "peg"))
print(f"[{universe}] 面板+估值挂载: {n} 字段, {time.time()-t0:.1f}s")
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
fwd = build_fwd_returns(bundle.close.loc[:, bundle.codes], 5,
                        bundle.open_.loc[:, bundle.codes], timing="next_open")

# 评估窗口 = 因子定义窗口 ∩ 标签窗口: 估值数据 2018-01 起, 2015-2017 全 NaN
# 会拖死 coverage 闸门(数据边界, 非因子缺陷)。按已挂载字段的实际起点裁剪。
def _clip_window(panel, fwd, bundle):
    starts = []
    for f in ("pe_ttm", "pb", "ps", "total_mv", "peg"):
        try:
            col = panel[f]
            s = col.index[col.notna().any(axis=1)]
            if len(s):
                starts.append(s[0])
        except KeyError:
            pass
    if starts:
        w0 = max(starts)
        panel = panel.loc[panel.index >= w0]
        fwd = fwd.loc[fwd.index >= w0]
        print(f"评估窗口裁剪至估值起点: {w0.date()}")
    return panel, fwd

panel, fwd = _clip_window(panel, fwd, bundle)

FACTORS = {
    "V1_低PE":      "rank(-pe_ttm)",
    "V2_低PB":      "rank(-pb)",
    "V3_低PS":      "rank(-ps)",
    "V4_市值":      "rank(-total_mv)",
    "V5_低PEG":     "rank(-clip(peg, 0, 10))",
    "V6_PE变化":    "rank(-ts_delta(clip(pe_ttm, 0, 500), 60))",
    "V7_价值动量":  "rank(-pe_ttm) + rank(-delay(pe_ttm, 60))",
    "V8_小市值低PB": "rank(-total_mv) + rank(-pb)",
}
th = PrescreenThresholds()
results = {}
for name, expr in FACTORS.items():
    spec = FactorSpec(name, expr, "价值族", expr)
    try:
        fn = compile_expression(spec, panel)
        pr = prescreen(fn, panel, fwd, thresholds=th)
        results[name] = {
            "expr": expr, "pass": pr.passed, "ic": round(pr.mean_rankic, 4),
            "icir": round(pr.icir, 3), "cov": round(pr.coverage, 3),
            "failures": pr.failures[:3],
        }
        print(f"{name:14s} pass={pr.passed!s:5s} IC={pr.mean_rankic:+.4f} "
              f"ICIR={pr.icir:.3f} cov={pr.coverage:.3f}")
    except Exception as e:
        results[name] = {"expr": expr, "error": str(e)[:100]}
        print(f"{name:14s} ERROR {str(e)[:80]}")

# 与池A价量因子截面相关(独立性检验)
try:
    poolA = json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
    items = poolA if isinstance(poolA, list) else poolA.get("passed", [])
    a_exprs = [p.get("expression") or p.get("expr") for p in items][:7]
    a_exprs = [e for e in a_exprs if e]
    corr_rows = {}
    for name, expr in list(FACTORS.items())[:5]:
        spec = FactorSpec(name, expr, "x", expr)
        fn = compile_expression(spec, panel)
        fv = fn(panel).stack()
        cs = []
        for ae in a_exprs:
            try:
                av = compile_expression(FactorSpec("a", ae, "x", ae), panel)(panel).stack()
                j = pd.concat([fv.rename("v"), av.rename("a")], axis=1).dropna()
                cs.append(round(j["v"].corr(j["a"]), 3) if len(j) > 100 else None)
            except Exception:
                cs.append(None)
        corr_rows[name] = cs
    print("\n与池A价量因子相关(逐因子):")
    for k, v in corr_rows.items():
        print(f"  {k}: {v}")
    results["_corr_vs_poolA"] = corr_rows
except Exception as e:
    print("池A相关检验跳过:", str(e)[:80])

json.dump(results, open(f"certalpha_runs/value_probe_{universe}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\n总耗时 {time.time()-t0:.0f}s → value_probe_{universe}.json")
