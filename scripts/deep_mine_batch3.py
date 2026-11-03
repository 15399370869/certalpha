# -*- coding: utf-8 -*-
"""第三批: 修正复合表达式(单层rank) + 换手甜点搜索.

发现: 嵌套 rank 行为不可靠(D11 被吞成 D10)。复合一律外层单 rank。
目标: 找 |IC|>0.02 且 年化换手<60 的甜点; ICIR 向 0.3 推。
"""
import sys, json, time
sys.path.insert(0, ".")
from certalpha.panel_loader import build_panel
from certalpha._paths import CACHE_DIR
from certalpha.orchestrator import compile_expression
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.spec import FactorSpec

UP = "(high-close)/(high-low+0.01)"
CL = "(close-open)/(high-low+0.01)"

CANDS = [
    # 复合(单层 rank 修正)
    ("E1_日内+乖离复合", f"rank(-ts_mean({UP}, 10) - ts_std(close/ts_mean(close,20)-1, 20))"),
    ("E2_日内+背离复合", f"rank(-ts_mean({UP}, 10) - corr(volume, close, 20))"),
    ("E3_日内+均衡复合", f"rank(-ts_mean({UP}, 10) + ts_mean({CL}, 10))"),
    ("E4_三合一", f"rank(-ts_mean({UP}, 10) - ts_mean(corr(volume, close, 10), 10) - ts_std(close/ts_mean(close,20)-1, 20))"),
    # 换手甜点: 周频化(每5日取值一次 → 换手降 5 倍)
    ("E5_上影周频", f"rank(delay({UP}, 4))"),
    ("E6_上影周频平滑", f"rank(delay(ts_mean({UP}, 5), 4))"),
    ("E7_上影3日平滑", f"rank(ts_mean({UP}, 3))"),
    ("E8_上影EMA10", f"rank(ema({UP}, 10))"),
    # 上影压力原始正向(第一轮 C5 负IC → 正向即 rank(UP) 本身)
    ("E9_上影正向", f"rank({UP})"),
    ("E10_上影正向平滑5", f"rank(ts_mean({UP}, 5))"),
    ("E11_上影正向平滑3", f"rank(ts_mean({UP}, 3))"),
    ("E12_上影正向EMA5", f"rank(ema({UP}, 5))"),
]

print("装载面板...", flush=True)
t0 = time.time()
bundle = build_panel(CACHE_DIR)
# 口径对齐工作台: 5日持有 + 次日开盘成交(next_open), 避免 close-to-close 偏乐观
from certalpha.panel_loader import build_fwd_returns
# 对齐工作台: panel 过滤到质检后 codes(285), 否则与 fwd 列数不匹配
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close[bundle.codes]
fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes],
                        timing="next_open")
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

with open("certalpha_runs/deep_mine_batch3.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print("\n写出 batch3")
