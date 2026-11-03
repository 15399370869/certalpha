# -*- coding: utf-8 -*-
"""深度因子批量实测: 一次装载面板, 串行评估多个表达式.

三条路线(用户指定):
  A 乖离率族 — close 在不同时间维度的比值/排名
  B 量价背离持续性 — 复合清洗, 背离的平滑与计数
  C 日内结构 — (close-open)/(high-low) 均衡位置
"""
import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from certalpha.panel_loader import build_panel
from certalpha._paths import CACHE_DIR
from certalpha.orchestrator import compile_expression
from certalpha.prescreen import prescreen, PrescreenThresholds

CANDS = [
    # ── A 乖离率族: 多时间维度比值 ──
    ("A1_3日乖离/20日乖离", "rank((ts_mean(close,3)/ts_mean(close,20)) - 1)"),
    ("A2_20日乖离", "rank(close/ts_mean(close,20) - 1)"),
    ("A3_乖离收敛度", "rank(ts_std(close/ts_mean(close,20)-1, 20))"),
    ("A4_5/60均线比", "rank(ts_mean(close,5)/ts_mean(close,60) - 1)"),
    ("A5_乖离动量", "rank(ts_delta(close/ts_mean(close,20)-1, 10))"),
    # ── B 量价背离持续性: 复合清洗 ──
    ("B1_背离20日(基准)", "rank(-corr(volume, close, 20))"),
    ("B2_背离平滑10", "rank(-ts_mean(corr(volume, close, 5), 10))"),
    ("B3_背离持续性计数", "rank(-ts_sum(sign(-corr(volume, close, 10)), 20))"),
    ("B4_背离强度加权", "rank(-corr(volume, close, 20) * ts_std(volume/ts_mean(volume,20), 20))"),
    ("B5_缩量上涨背离", "rank(-corr(ts_delta(volume,1), ts_delta(close,1), 20))"),
    # ── C 日内结构: 买卖双方主导权 ──
    ("C1_日内均衡位置", "rank((close-open)/(high-low+0.01))"),
    ("C2_日内均衡平滑", "rank(ts_mean((close-open)/(high-low+0.01), 10))"),
    ("C3_收盘犹豫度", "rank(-abs(close-open)/(high-low+0.01))"),
    ("C4_日内振幅压缩", "rank((high-low)/ts_mean(high-low, 20))"),
    ("C5_上影压力", "rank(-(high-close)/(high-low+0.01))"),
    ("C6_日内位置×量", "rank((close-open)/(high-low+0.01) * volume/ts_mean(volume,20))"),
]

print("装载面板...", flush=True)
t0 = time.time()
bundle = build_panel(CACHE_DIR)
panel, fwd = bundle.panel, bundle.close.shift(-1) / bundle.close - 1
print("面板 %s | 装载 %.1fs" % (str(panel.shape), time.time() - t0), flush=True)

rows = []
for name, expr in CANDS:
    t1 = time.time()
    from certalpha.spec import FactorSpec
    try:
        spec = FactorSpec(factor_id=name, hypothesis=name, economic_rationale=name,
                          expression=expr)
        fn = compile_expression(spec, panel)
    except Exception as e:
        rows.append({"name": name, "expr": expr, "status": "compile_fail",
                     "err": f"{type(e).__name__}: {str(e)[:80]}"})
        print(f"  {name:24s} 编译失败 {str(e)[:60]}", flush=True)
        continue
    try:
        pr = prescreen(fn, panel, fwd, thresholds=PrescreenThresholds())
        rows.append({
            "name": name, "expr": expr,
            "status": "pass" if pr.passed else "reject",
            "rankic": round(pr.mean_rankic, 5), "icir": round(pr.icir, 4),
            "coverage": round(pr.coverage, 4), "turnover": round(pr.turnover, 4),
            "annual_turnover": round(pr.annual_turnover, 1),
            "monotonicity": round(pr.monotonicity, 3),
            "strict_mono": pr.strict_monotonic,
            "spread": round(pr.top_bottom_spread, 6),
            "fails": "; ".join(pr.failures)[:90],
            "secs": round(time.time() - t1, 1),
        })
        r = rows[-1]
        print(f"  {name:24s} IC={r['rankic']:+.4f} ICIR={r['icir']:+.3f} "
              f"单调={r['monotonicity']:+.2f} 年化换手={r['annual_turnover']} "
              f"{'✅PASS' if pr.passed else '❌'} ({r['secs']}s)", flush=True)
    except Exception as e:
        rows.append({"name": name, "expr": expr, "status": "eval_fail",
                     "err": f"{type(e).__name__}: {str(e)[:80]}"})
        print(f"  {name:24s} 评估失败 {str(e)[:60]}", flush=True)

out = "certalpha_runs/deep_mine_batch.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n写出 {out} | {len(rows)} 条")
print("按 |RankIC| 排序:")
for r in sorted([x for x in rows if "rankic" in x],
                key=lambda x: -abs(x["rankic"]))[:8]:
    print(f"  {r['name']:24s} IC={r['rankic']:+.4f} ICIR={r['icir']:+.3f} 单调={r['monotonicity']:+.2f}")
