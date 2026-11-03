# -*- coding: utf-8 -*-
"""深度因子第二批: C族取反 + 平滑甜点搜索 (预测力×低换手).

第一轮发现: C5上影压力 IC=-0.0379 单调-1.00 但年化换手213x。
本轮: ①方向取反 ②不同平滑窗口找 ICIR/换手 平衡点 ③与量能状态交互。
"""
import sys, json, time
sys.path.insert(0, ".")
from certalpha.panel_loader import build_panel
from certalpha._paths import CACHE_DIR
from certalpha.orchestrator import compile_expression
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.spec import FactorSpec

# 日内均衡位置(上影压力取反 = 收盘贴近当日高点=买方主导)
UP = "(high-close)/(high-low+0.01)"      # 上影压力(原始, 负向)
CL = "(close-open)/(high-low+0.01)"      # 日内均衡位置(负向)

CANDS = [
    # ── C5 取反族: 买方主导溢价 ──
    ("D1_上影压力取反", f"rank(-{UP})"),
    ("D2_取反+平滑5", f"rank(-ts_mean({UP}, 5))"),
    ("D3_取反+平滑10", f"rank(-ts_mean({UP}, 10))"),
    ("D4_取反+平滑20", f"rank(-ts_mean({UP}, 20))"),
    ("D5_取反ts_rank20", f"ts_rank(-{UP}, 20)"),
    # ── C1 取反族: 日内均衡 ──
    ("D6_均衡取反平滑10", f"rank(-ts_mean({CL}, 10))"),
    ("D7_均衡取反平滑20", f"rank(-ts_mean({CL}, 20))"),
    # ── 量能状态交互: 缩量日的日内信号更可信 ──
    ("D8_上影×缩量门", f"rank(-{UP} * (1 - ts_rank(volume/ts_mean(volume,20), 20)))"),
    ("D9_平滑上影×低波", f"rank(-ts_mean({UP}, 10) * (1 - ts_rank(ts_std(close, 20), 40)))"),
    # ── 复合: 乖离收敛(A3单调1.0) + 日内结构 ──
    ("D10_乖离收敛取反", "rank(-ts_std(close/ts_mean(close,20)-1, 20))"),
    ("D11_日内+乖离复合", f"rank(-ts_mean({UP}, 10) + rank(-ts_std(close/ts_mean(close,20)-1, 20)))"),
    ("D12_日内+背离复合", f"rank(-ts_mean({UP}, 10) - corr(volume, close, 20))"),
]

print("装载面板...", flush=True)
t0 = time.time()
bundle = build_panel(CACHE_DIR)
panel, fwd = bundle.panel, bundle.close.shift(-1) / bundle.close - 1
print("面板 %s | %.1fs" % (str(panel.shape), time.time() - t0), flush=True)

rows = []
for name, expr in CANDS:
    t1 = time.time()
    try:
        spec = FactorSpec(factor_id=name, hypothesis=name, economic_rationale=name,
                          expression=expr)
        fn = compile_expression(spec, panel)
    except Exception as e:
        rows.append({"name": name, "expr": expr, "status": "compile_fail",
                     "err": f"{type(e).__name__}: {str(e)[:100]}"})
        print(f"  {name:22s} 编译失败 {str(e)[:70]}", flush=True)
        continue
    try:
        pr = prescreen(fn, panel, fwd, thresholds=PrescreenThresholds())
        r = {"name": name, "expr": expr,
             "status": "pass" if pr.passed else "reject",
             "rankic": round(pr.mean_rankic, 5), "icir": round(pr.icir, 4),
             "coverage": round(pr.coverage, 4),
             "annual_turnover": round(pr.annual_turnover, 1),
             "monotonicity": round(pr.monotonicity, 3),
             "strict_mono": pr.strict_monotonic,
             "spread": round(pr.top_bottom_spread, 6),
             "fails": "; ".join(pr.failures)[:90],
             "secs": round(time.time() - t1, 1)}
        rows.append(r)
        print(f"  {name:22s} IC={r['rankic']:+.4f} ICIR={r['icir']:+.3f} "
              f"单调={r['monotonicity']:+.2f} 年换手={r['annual_turnover']} "
              f"{'✅PASS' if pr.passed else '❌'}", flush=True)
    except Exception as e:
        rows.append({"name": name, "expr": expr, "status": "eval_fail",
                     "err": f"{type(e).__name__}: {str(e)[:100]}"})
        print(f"  {name:22s} 评估失败 {str(e)[:70]}", flush=True)

out = "certalpha_runs/deep_mine_batch2.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n写出 {out}")
