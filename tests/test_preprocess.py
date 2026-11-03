"""P1 评估协议预处理测试: 中性化 + 涨跌停可成交性.

N1 规模代理: log(20日均成交额), NaN 率/量级/跨源一致
N2 中性化: 合成"纯规模因子"中性化后相关≈0; 逐日残差保持日期轴
N3 中性化诊断: diag 含 mean_abs_beta/mean_r2
T1 涨停掩码: 板块阈值(主板10%/创业板科创板20%), 封板形态(收益达阈值+收盘=最高)
T2 掩码后标签: 涨停日标签置 NaN, 非涨停日保留
T3 集成: Orchestrator 开关生效, stages 记录 neutralize/tradability
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.neutralize import build_size_proxy, cross_sectional_neutralize
from certalpha.tradability import (limit_up_mask, mask_forward_returns,
                                   limit_threshold, mask_stats,
                                   limit_down_mask, exit_untradable_mask)
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

rng = np.random.default_rng(2026)
dates = pd.bdate_range("2024-01-02", periods=300)
cols = [f"{c:06d}" for c in range(1, 21)] + ["300750", "688981"]   # 20 只 + 双创板
cols_t = [f"{c:06d}" for c in (1, 2, 300750, 688981, 600519)]      # 涨停掩码用小集

# ---- N1 规模代理 ----
amount = pd.DataFrame(rng.lognormal(18, 0.5, (300, len(cols))),
                      index=dates, columns=cols)
proxy = build_size_proxy(amount, window=20)
check(f"N1a 规模代理 shape/前20日NaN({proxy.shape}, NaN率{proxy.iloc[:20].isna().mean().mean():.2f})",
      proxy.shape == amount.shape and proxy.iloc[:20].isna().mean().mean() > 0.9
      and proxy.iloc[100:].notna().mean().mean() > 0.99)
check("N1b 代理量级=log(元)", float(proxy.iloc[50, 0]) > 10)   # log(1e18)≈41

# ---- N2 中性化去除规模暴露 ----
# 构造纯规模因子: factor = log(amount) 本身 → 中性化后与 proxy 相关应≈0
factor = np.log(amount)
res, diag = cross_sectional_neutralize(factor, proxy)
corrs = []
for d in dates[60:]:
    a, b = res.loc[d], proxy.loc[d]
    m = a.notna() & b.notna()
    if m.sum() > 10:
        corrs.append(np.corrcoef(a[m], b[m])[0, 1])
check(f"N2a 纯规模因子中性化后相关≈0(max|corr|={max(abs(np.array(corrs))) if corrs else 1:.3f})",
      corrs and max(abs(np.array(corrs))) < 0.05)
check("N2b 中性化保持日期轴", res.index.equals(dates) and res.columns.tolist() == cols)
check("N2c diag 结构", diag["n_days"] == 300 and diag["days_neutralized"] > 250
      and "mean_abs_beta" in diag and "mean_r2" in diag)

# ---- T1 涨停掩码(小集) ----
close = pd.DataFrame(50.0, index=dates, columns=cols_t)
high = pd.DataFrame(50.0, index=dates, columns=cols_t)
# 构造: 主板 000001 某日 +9.5% 收盘=最高(未到10%) → 不掩码; +10% 收盘=最高 → 掩码
close.iloc[50, 0] = 54.75         # +9.5%
high.iloc[50, 0] = 54.75
close.iloc[51, 0] = 60.5          # (60.5-55)/55 = +10%
high.iloc[51, 0] = 60.5
# 创业板 300750: +19% 收盘=最高 → 不掩码(阈值20%); +20% → 掩码
close.iloc[50, 2] = 55.0
high.iloc[50, 2] = 55.0
close.iloc[51, 2] = 65.45         # +19%
high.iloc[51, 2] = 65.45
close.iloc[52, 2] = 78.54         # +20%
high.iloc[52, 2] = 78.54
up = limit_up_mask(close, high)
check("T1a 主板+10%封板被掩码", bool(up.iloc[51, 0]))
check("T1b 主板+9.5%未封板不掩码", not bool(up.iloc[50, 0]))
check("T1c 创业板+19%不掩码(阈值20%)", not bool(up.iloc[51, 2]))
check("T1d 创业板+20%封板被掩码", bool(up.iloc[52, 2]))
check("T1e 板块阈值(300750=20%, 000001=10%)",
      limit_threshold("300750") == 0.20 and limit_threshold("000001") == 0.10)

# ---- T2 掩码后标签 ----
fwd = pd.DataFrame(0.01, index=dates, columns=cols_t)
masked = mask_forward_returns(fwd, up)
check("T2a 涨停日标签置NaN", pd.isna(masked.iloc[51, 0]) and pd.isna(masked.iloc[52, 2]))
check("T2b 非涨停日保留", masked.iloc[50, 0] == 0.01 and masked.iloc[51, 2] == 0.01)

# ---- T5 E-01 修正: 多头出场侧应为跌停封板(卖不出), 而非涨停 ----
# 构造含 close/high/low 的面板: 某股出场日 d+h 封死跌停 → 信号日 d 标签应剔除
dates5 = pd.bdate_range("2024-03-01", periods=60)
cols5 = [f"{c:06d}" for c in (1, 2)]
close5 = pd.DataFrame(100.0, index=dates5, columns=cols5)
high5 = close5.copy()
low5 = close5.copy()
# 000001 第 30 日封死跌停: close=low=90(收盘=最低, -10%), 且收益=-10% 达阈值
close5.iloc[30, 0] = 90.0
high5.iloc[30, 0] = 100.0
low5.iloc[30, 0] = 90.0
# 000002 第 30 日仅大涨(非跌停)→ 不应被出场掩码命中
close5.iloc[30, 1] = 105.0
high5.iloc[30, 1] = 105.0
low5.iloc[30, 1] = 100.0
dn = limit_down_mask(close5, low5)
check("T5a 第30日000001封死跌停被掩码", bool(dn.iloc[30, 0]))
check("T5b 第30日000002仅上涨不掩码", not bool(dn.iloc[30, 1]))
# 出场日 t+5 跌停 → 信号日 t=25 应剔除(shift(-5))
ex = exit_untradable_mask(close5, high5, low=low5, horizon=5)
check("T5c 跌停出场日shift(-5)映射到信号日t=25", bool(ex.iloc[25, 0]))
check("T5d 非跌停股信号日t=25不被剔除", not bool(ex.iloc[25, 1]))
# E-01 核心回归: 旧实现误用 limit_up_mask(涨停买不进)→ 跌停股不会被命中
ex_old = exit_untradable_mask(close5, high5, horizon=5)  # 无 low → 退回旧语义
check("T5e 回归基线: 旧语义(涨停掩码)不会命中跌停股",
      not bool(ex_old.iloc[25, 0]))
check("T5f 新语义(跌停掩码)与旧语义在跌停场景下相反",
      bool(ex.iloc[25, 0]) and not bool(ex_old.iloc[25, 0]))

# ---- T3 编排壳集成 ----
rng2 = np.random.default_rng(7)
n, k = 260, 20
dts = pd.bdate_range("2023-01-02", periods=n)
cc = [f"{i:06d}" for i in range(1, k + 1)]
latent = rng2.normal(0, 1, (n, k))
for t in range(1, n):
    latent[t] += 0.8 * latent[t - 1]
rets = pd.DataFrame(0.010 * latent / latent.std() + rng2.normal(0, 0.02, (n, k)),
                    index=dts, columns=cc)
price = 50 * np.exp(rets.cumsum())
amt = pd.DataFrame(rng2.lognormal(18, 0.5, (n, k)), index=dts, columns=cc)
fwd5 = price.shift(-5) / price - 1
# 组装 MultiIndex 面板(含 amount)
fields = ["close", "open", "high", "low", "volume", "amount"]
panel = pd.concat([price] + [price, price, price, price * 1e6, amt],
                  axis=1, keys=fields)
panel.columns = pd.MultiIndex.from_tuples(
    [(f, c) for f in fields for c in cc])

spec = FactorSpec(factor_id="p1_t3", hypothesis="h", economic_rationale="r",
                  expression="rank(close / delay(close, 21) - 1)",
                  label=LabelSpec(horizon=5))
with tempfile.TemporaryDirectory() as td:
    orch = Orchestrator(OrchestratorConfig(
        workdir=td, neutralize_amount=True, tradability_filter=True))
    r = orch.process(spec, panel, fwd5)
    st = r["stages"]
    check(f"T3a neutralize 进 stages({list(st.get('neutralize', {}).keys())})",
          "neutralize" in st and st["neutralize"]["covariate"].startswith("log_20d"))
    check(f"T3b tradability_signal 进 stages({st.get('tradability_signal', {}).get('limit_up_masked_cells')})",
          "tradability_signal" in st and st["tradability_signal"]["limit_up_masked_cells"] >= 0)
    check("T3c 全链仍可跑完", r["status"] in ("passed", "rejected", "needs_revision"))

# ---- T4 P0-7: 中性化贯穿预筛(预筛评估的是中性化后的 factor, 而非原始因子) ----
import certalpha.orchestrator as _orch
_captured = {}
_orig_prescreen = _orch.prescreen
def _capture_prescreen(factor_fn, panel_, forward_returns, thresholds=None,
                       universe_mask=None, **kw):
    _captured["factor"] = factor_fn(panel_)   # 记录预筛实际拿到的因子
    from certalpha.prescreen import PrescreenResult
    return PrescreenResult(passed=True, mean_rankic=0.03, icir=0.5, coverage=0.9)
_orch.prescreen = _capture_prescreen
with tempfile.TemporaryDirectory() as td:
    orch_neu = Orchestrator(OrchestratorConfig(
        workdir=str(Path(td) / "neu"), neutralize_amount=True))
    orch_neu.process(spec, panel, fwd5)
    f_prescreen_neu = _captured.get("factor")
    _captured.clear()
    orch_raw = Orchestrator(OrchestratorConfig(
        workdir=str(Path(td) / "raw"), neutralize_amount=False))
    orch_raw.process(spec, panel, fwd5)
    f_prescreen_raw = _captured.get("factor")
_orch.prescreen = _orig_prescreen   # 还原, 避免污染其他测试
# 期望的中性化因子(复算 process 内的中性化)
_proxy = build_size_proxy(panel["amount"])
_raw = (panel["close"] / panel["close"].shift(21) - 1).rank(axis=1)
_f_expected_neu = cross_sectional_neutralize(_raw, _proxy)[0]
check("T4a 预筛拿到的是中性化因子(与期望残差一致)",
      f_prescreen_neu is not None
      and np.allclose(f_prescreen_neu.to_numpy(), _f_expected_neu.to_numpy(),
                      equal_nan=True, atol=1e-8))
check("T4b 中性化因子≠原始因子(中性化确有作用且贯穿预筛)",
      f_prescreen_neu is not None and f_prescreen_raw is not None
      and not np.allclose(f_prescreen_neu.to_numpy(), f_prescreen_raw.to_numpy(),
                          equal_nan=True, atol=1e-6))

# ---- E-08 成本默认单位(bps 入参, 入口转小数) ----
from certalpha.cost import build_size_dependent_cost, cost_summary
_amt_e8 = pd.DataFrame([[1e9, 1e5, 1e7]], index=[pd.Timestamp("2024-01-02")],
                       columns=["big", "small", "mid"])
_cost_e8 = build_size_dependent_cost(_amt_e8)   # 默认 1.5/3 bps 价差 + 佣金 + 印花税
# P1-1 四组件: 大盘(rank=1) round-trip = 2*(1.5+2.5)bps + 5bps 印花税 = 13 bps = 0.0013
# 小盘(rank=0) round-trip = 2*(4.5+2.5)bps + 5bps = 19 bps = 0.0019
check("E8a 大票 round-trip = 13 bps(默认, 含佣金+印花税)", abs(_cost_e8.loc[pd.Timestamp("2024-01-02"), "big"] - 0.0013) < 1e-9)
check("E8b 小票 round-trip = 19 bps(默认, 含佣金+印花税)", abs(_cost_e8.loc[pd.Timestamp("2024-01-02"), "small"] - 0.0019) < 1e-9)
# 显式 bps 入参: 若误传小数(旧 bug: 0.0015)应不被 /1e4 二次缩小
_cost_e8b = build_size_dependent_cost(_amt_e8, base_bps=1.5, spread_bps=3.0)
check("E8c 显式 bps 与默认一致", np.allclose(_cost_e8b.to_numpy(), _cost_e8.to_numpy()))
cs_e8 = cost_summary(_cost_e8)
check("E8d cost_summary 中位数落 13~19 bps", 13.0 <= cs_e8["median_round_trip_bps"] <= 19.0)
# 回归: 旧实现 build_size_dependent_cost(amount, base=0.001) 会得 20 bps 级错误值
check("E8e 无旧小数错配(base/1e4 已被入口吸收, 不会得到 200bps 级)",
      _cost_e8.loc[pd.Timestamp("2024-01-02"), "big"] < 0.02)

# ---- T5 P0 任务1: 出场日mask + 成本 + 最小流动性 ----
print("\n== T5 P0 任务1 评估协议: 出场日mask + 成本 + 最小流动性 ==")
import certalpha.orchestrator as _orch5
class _PR:
    passed = True
    mean_rankic = 0.01
    icir = 0.05
    coverage = 0.95
_orch5.prescreen = lambda *a, **kw: _PR()
from certalpha.tradability import limit_up_mask
_spec5 = FactorSpec(factor_id="p1_t5", hypothesis="h5", economic_rationale="r",
                  expression="rank(close / delay(close, 21) - 1)",
                  label=LabelSpec(horizon=5))
_amt = pd.DataFrame(1e7, index=fwd5.index, columns=fwd5.columns)
_amt.iloc[:, 0] = 1e5   # 第 0 列: 低成交额
_panel5 = pd.concat([panel["close"], panel["high"], panel["close"], _amt], axis=1,
                    keys=["close", "high", "open", "amount"])
with tempfile.TemporaryDirectory() as td:
    # 5a 仅 cost
    o = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "c"),
                                         cost_model=True))
    r = o.process(_spec5, _panel5, fwd5)
    check("T5a cost_model 进 stages(median bps 落 12~20 区间, P1-1 四组件)",
          "cost" in r["stages"]
          and 12.0 <= r["stages"]["cost"]["median_round_trip_bps"] <= 20.0)
    # 5b 仅 liquidity(信号日 amount=1e5 的第 0 列被剔除)
    o = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "l"),
                                         liquidity_filter=True, min_amount=1e6))
    r = o.process(_spec5, _panel5, fwd5)
    check("T5b liquidity_filter 掩掉低成交额列",
          "liquidity" in r["stages"]
          and r["stages"]["liquidity"]["share_of_total"] > 0)
    # 5c 仅 tradability_exit(出场日 mask)
    o = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "e"),
                                         tradability_exit=True))
    r = o.process(_spec5, _panel5, fwd5)
    check("T5c tradability_exit 进 stages(horizon 字段)",
          "tradability_exit" in r["stages"]
          and r["stages"]["tradability_exit"]["horizon"] == 5)
    # 5d 三件套同开: stages 三个键全在
    o = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "all"),
                                         cost_model=True,
                                         liquidity_filter=True, min_amount=1e6,
                                         tradability_exit=True))
    r = o.process(_spec5, _panel5, fwd5)
    check("T5d cost+liquidity+exit 三开关可同开",
          ("cost" in r["stages"]) and ("liquidity" in r["stages"])
          and ("tradability_exit" in r["stages"]))

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
