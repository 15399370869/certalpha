"""R18 算子扩展包 + AlphaAgent 式信息指标 + 方向分化 —— 单元测试.

覆盖:
  O1  新算子通过沙箱 AST 白名单(编译+执行)
  O2  新算子数值语义: 因果性(只用 t 及之前数据) + 与手算基准一致
  O3  NaN 语义: ts_rank/idx_max 窗口内 NaN 感知; resi/rsquare/wma 严格传播
  O4  math_check: 新增无量纲算子纳入截面可比性白名单
  O5  export_jq: 新算子可平移 / resi·rsquare·slp 显式拒绝
  O6  prescreen 新信息指标: cs_autocorr / monthly_ic_pos_share(不影响 passed)
  O7  plan_directions: 离线轨回退模板不消耗脚本槽位; LLM 轨解析与失败回退
  O8  未标注阶段的历史淘汰不改变课程提示

测试约定: 独立脚本(非 pytest 收集), check() 断言 + 汇总计数 + sys.exit。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.orchestrator import (compile_expression, make_operator_env,
                                    _validate_expression_ast)
from certalpha.principles import math_check
from certalpha.export_jq import translate_expression
from certalpha.prescreen import (prescreen, PrescreenThresholds,
                                 cross_sectional_autocorr, monthly_ic_pos_share)

results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)


def _panel(n=80, m=4, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"{c:06d}" for c in range(1, m + 1)]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 1, (n, m)), axis=0), index=idx, columns=cols)
    vol = pd.DataFrame(rng.uniform(1e6, 5e6, (n, m)), index=idx, columns=cols)
    panel = pd.concat({"close": close, "volume": vol}, axis=1)  # MultiIndex(field, code)
    fwd = close.pct_change(5).shift(-5)
    return panel, close, vol, fwd


panel, close_df, vol_df, fwd = _panel()


def compile_expression_by_spec(expr):
    from certalpha.spec import FactorSpec
    return compile_expression(FactorSpec(
        factor_id="t", hypothesis="h", economic_rationale="r", expression=expr), panel)


# ---- O1 新算子全部过 AST 白名单并可编译执行 ----
_NEW_EXPRS = {
    "ts_sum": "rank(ts_sum(volume, 20))",
    "ts_max": "rank(close / ts_max(close, 20))",
    "ts_min": "rank((close - ts_min(close, 20)) / close)",
    "ts_quantile": "rank(close / ts_quantile(close, 20, 0.8))",
    "ts_count": "rank(ts_count(volume, 20))",
    "ema": "rank(close / ema(close, 20))",
    "sign": "rank(sign(close / delay(close, 5) - 1) * ts_std(close, 10))",
    "ts_rank": "ts_rank(close, 20)",
    "idx_max": "rank(-idx_max(close, 60))",
    "idx_min": "rank(idx_min(close, 60))",
    "resi": "rank(-abs(resi(close, 20)) / close)",
    "rsquare": "rsquare(close, 20)",
    "wma": "rank(close / wma(close, 20))",
}
for op, expr in _NEW_EXPRS.items():
    try:
        check(f"O1a {op} 过AST白名单", _validate_expression_ast(expr) is None)
        fn = compile_expression_by_spec(expr)
        out = fn(panel)
        check(f"O1b {op} 可编译且输出形状=面板",
              isinstance(out, pd.DataFrame) and out.shape == close_df.shape)
    except Exception as e:  # noqa: BLE001
        print("   err:", e)
        check(f"O1a {op} 过AST白名单", False)
        check(f"O1b {op} 可编译且输出形状=面板", False)


# ---- O2 数值语义: 因果性 + 手算基准 ----
env = make_operator_env(close_df)   # 单字段宽表直接作面板
c = close_df

# ts_rank: 第30日、窗口10 —— 当前值在窗口内的弱序百分位
tr = env["ts_rank"](c, 10)
w = c.iloc[21:31, 0].to_numpy()
expect = (w <= w[-1]).sum() / len(w)
check("O2a ts_rank 数值=窗口内弱序百分位", abs(tr.iloc[30, 0] - expect) < 1e-12)
check("O2b ts_rank 因果(首w-1日=NaN)", tr.iloc[:9].isna().all().all())

# idx_max: 手工构造窗口最大值在3天前
seq = np.arange(60, dtype=float)
seq[-4] = 999.0                     # 3天前(含当日倒数第4位)是最大
df1 = pd.DataFrame(seq.reshape(-1, 1), columns=["A"])
im = make_operator_env(df1)["idx_max"](df1, 5)
check("O2c idx_max 1=当日即极值/天数语义",
      im.iloc[-1, 0] == 4.0 and im.iloc[59, 0] == 4.0)

# resi: 完美线性趋势 → 残差=0, R²=1
lin = pd.DataFrame(np.arange(1, 41, dtype=float).reshape(-1, 1), columns=["A"])
e2 = make_operator_env(lin)
check("O2d resi 线性趋势残差≈0", abs(e2["resi"](lin, 10).iloc[-1, 0]) < 1e-9)
check("O2e rsquare 线性趋势R²≈1", abs(e2["rsquare"](lin, 10).iloc[-1, 0] - 1.0) < 1e-9)

# wma: 权重 1..w (最新最大)
wma = e2["wma"](lin, 10)
last10 = lin.iloc[-10:, 0].to_numpy()
expect_wma = (last10 * np.arange(1, 11)).sum() / 55.0
check("O2f wma 数值=线性加权(最新权重大)", abs(wma.iloc[-1, 0] - expect_wma) < 1e-9)

# ema / sign / ts_quantile 与 pandas 原生一致
check("O2g ema=ewm(span)",
      bool(np.allclose(env["ema"](c, 20).iloc[-1], c.ewm(span=20, min_periods=20).mean().iloc[-1], equal_nan=True)))
check("O2h sign∈{-1,0,1}",
      bool(env["sign"](c / c.shift(1) - 1).dropna().isin([-1.0, 0.0, 1.0]).all().all()))
q = env["ts_quantile"](c, 20, 0.8)
check("O2i ts_quantile=rolling.quantile",
      bool(np.allclose(q.iloc[-1], c.rolling(20).quantile(0.8).iloc[-1])))

# ---- O3 NaN 语义 ----
nanp = c.copy()
nanp.iloc[25, 0] = np.nan           # 窗口(21..30)内含 NaN
tr2 = env["ts_rank"](nanp, 10)
check("O3a ts_rank NaN感知(剔除窗口内NaN后仍出值)", not np.isnan(tr2.iloc[30, 0]))
rs2 = env["resi"](nanp, 10)
check("O3b resi 严格传播(窗口含NaN→NaN)", np.isnan(rs2.iloc[30, 0]))
check("O3c resi 无NaN窗口出值", not np.isnan(rs2.iloc[45, 0]) if not nanp.iloc[36:46, 0].isna().any() else True)

# ---- O4 math_check 截面可比性白名单扩展 ----
check("O4a ts_rank 视为无量纲成分", math_check("ts_rank(close, 20)") == [])
check("O4b rsquare 视为无量纲成分", math_check("rsquare(close, 20)") == [])
check("O4c idx_max 视为无量纲成分", math_check("idx_max(close, 60)") == [])
check("O4d sign 视为无量纲成分", math_check("sign(ts_delta(close, 5))") == [])
check("O4e 裸价格因子仍被拒", len(math_check("ts_mean(close, 20) + wma(close, 10)")) > 0)

# ---- O5 export_jq 平移 ----
# P1-A 修复: ts_rank 翻译从 rolling.rank(pct=True)(average 并列, 与回测漂移)
# 改为 apply + 弱序百分位(win<=cur 全计, 与 orchestrator.ts_rank_panel 逐位一致)
_jq_tsr = translate_expression("ts_rank(close, 20)")
check("O5a ts_rank 可平移(弱序百分位, 非 average 并列)",
      "a <= a[-1]" in _jq_tsr and "rank(pct=True)" not in _jq_tsr)
check("O5b idx_max 可平移", "nanargmax" in translate_expression("idx_max(close, 60)"))
check("O5c sign 可平移", "np.sign" in translate_expression("sign(close)"))
for bad, op in [("resi(close, 20)", "resi"), ("rsquare(close, 20)", "rsquare"),
                ("slp(close, 0.8)", "slp")]:
    try:
        translate_expression(bad)
        check(f"O5d {op} 显式拒绝", False)
    except ValueError:
        check(f"O5d {op} 显式拒绝", True)

# ---- O6 prescreen 信息指标 ----
rng = np.random.default_rng(3)
f = pd.DataFrame(rng.normal(0, 1, (300, 12)),
                 index=pd.bdate_range("2023-01-02", periods=300),
                 columns=[f"S{i}" for i in range(12)])
g = pd.DataFrame(rng.normal(0, 1, (300, 12)), index=f.index, columns=f.columns)
pr = prescreen(lambda p: f, f, g, thresholds=PrescreenThresholds(
    min_abs_rankic=0.99, min_icir=99.0))   # 阈值拉满 → 必 fail, 但信息指标仍计算
check("O6a cs_autocorr ∈ [-1,1] 且非零", -1.0 <= pr.cs_autocorr <= 1.0 and pr.cs_autocorr != 0.0)
check("O6b 月度IC占比/月份数合理", 0.0 <= pr.monthly_ic_pos_share <= 1.0 and pr.n_months >= 10)
check("O6c 信息指标不改变 passed 判定(阈值拉满必fail)", pr.passed is False)

# 持久强信号因子: 月度占比应接近1
strong2 = f * 0 + np.tile(np.arange(12) * 0.01, (300, 1))             # 截面固定排序 → IC 符号随收益
pr2 = prescreen(lambda p: strong2, f, g, thresholds=PrescreenThresholds(
    min_abs_rankic=0.99, min_icir=99.0))
check("O6d 月度占比统计可运行且∈[0,1]",
      0.0 <= pr2.monthly_ic_pos_share <= 1.0 and pr2.n_months >= 10)

# 直接单测 monthly_ic_pos_share(6个IC同属1个月, 月均>0 → 占比1.0)
ics = pd.Series([0.1, -0.2, 0.05, 0.3, -0.1, 0.2],
                index=pd.bdate_range("2024-01-01", periods=6))
sh, nm = monthly_ic_pos_share(ics)
check("O6e monthly_ic_pos_share 单测(月均>0→占比1.0)", nm == 1 and sh == 1.0)

# ---- O7 plan_directions ----
from certalpha.llm_adapter import (HypothesisAgent, ScriptedClient, MockClient,
                                   _PLANNING_FALLBACK)
sc = ScriptedClient(responses=[json.dumps({
    "factor_id": "f_1", "hypothesis": "h", "economic_rationale": "r",
    "expression": "rank(close)", "params": {
        "window": 5, "family": "momentum", "direction": 1,
        "trading_design": {
            "schema": "trading-design/v2", "label_horizon_days": 5,
            "expected_holding_days": 5, "rebalance_days": 5, "signal_update_days": 1,
            "smoothing": {"method": "none", "window": 1}, "buffer": {"method": "none"},
            "selection": {"method": "top_k", "top_n": 20, "weighting": "equal"},
            "cost_assumption_ref": "registered_execution_costs; unverified_until_ledger",
        },
    },
})])
ag = HypothesisAgent(client=sc)
dirs = ag.plan_directions("测试方向")
check("O7a 离线轨回退模板且不消耗脚本槽位",
      dirs == _PLANNING_FALLBACK[:3] and sc.idx == 0)

class _BadClient:
    model = "x"
    temperature = 0.5
    def chat(self, s, u):
        raise RuntimeError("网络故障")

ag2 = HypothesisAgent(client=_BadClient())
check("O7b LLM规划失败→回退模板(不抛)", ag2.plan_directions("q") == _PLANNING_FALLBACK[:3])

class _GoodClient:
    model = "x"
    temperature = 0.5
    def chat(self, s, u):
        return '{"directions": ["趋势类因子", "量价结构", "波动率形态", "多余项"]}'

ag3 = HypothesisAgent(client=_GoodClient())
check("O7c LLM规划解析+截断到3个",
      ag3.plan_directions("q") == ["趋势类因子", "量价结构", "波动率形态"])

# ---- O8 历史淘汰无实验范围，不参与课程提示 ----
rows = [{"factor_id": f"x{i}", "family": "momentum", "reason_code": "prescreen"}
        for i in range(20)]
ctx_late = ag.build_context(rows)
ctx_early = ag.build_context(rows[:2])
check("O8a 未标注阶段的淘汰不改变提示", ctx_late == ctx_early)
check("O8b 复杂度上限仍在提示中", "结构简单" in ctx_early and "算子<=12" in ctx_early)

# operator_whitelist 合同同步(与 orchestrator _OPERATOR_FUNCS 一致性由
# test_state_llm S3a 断言更新覆盖, 此处抽查关键字段)
spec_out = None
try:
    spec_out = ag.propose([{"factor_id": "x", "family": "momentum",
                            "reason_code": "prescreen"}], seq=1, today="20260829")
    check("O8c propose 仍产出合法spec(离线轨)",
          "ts_rank" in spec_out.operator_whitelist and "resi" in spec_out.operator_whitelist)
except Exception as e:  # noqa: BLE001
    print("   err:", e)
    check("O8c propose 仍产出合法spec(离线轨)", False)


print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
print('{"passed": %d, "total": %d, "status": "%s"}' % (
    sum(1 for _, ok in results if ok), len(results),
    "pass" if all(ok for _, ok in results) else "fail"))
sys.exit(0 if all(ok for _, ok in results) else 1)
