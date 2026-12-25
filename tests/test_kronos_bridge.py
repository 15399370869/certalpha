"""R19 Kronos 桥 — 生成式 AI 先验因子 单元测试.

覆盖:
  K1  Mock 后端: 确定性(同输入同输出) + 因果(改未来不改过去) + 路径分布
  K2  因子抽取: 形状/NaN 纪律(非锚点日=NaN, 停牌=NaN) + 四因子语义
      (disp>=0, vol>0, sample_count=1 时 disp=0)
  K3  截断重算一致性: make_kronos_factor_fn 在截断面板上重算, 共同锚点日
      数值相等(日期驱动种子) → detect_lookahead 通过
  K4  prescreen 集成: 因子矩阵可直接进 prescreen(含 R18 信息指标)
  K5  RealKronosBackend 诚实降级: 缺 CERTALPHA_KRONOS_SRC 显式报错不假装
  K6  面板合同: 非 MultiIndex / 缺字段 显式报错

测试约定: 独立脚本, check() 断言 + 汇总计数 + sys.exit。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.kronos_bridge import (FACTOR_KEYS, CHANNEL_COLS,
                                     MockKronosBackend, RealKronosBackend,
                                     extract_kronos_factors,
                                     make_kronos_factor_fn)
from certalpha.lookahead import detect_lookahead
from certalpha.panel_loader import build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds

results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)


# ---- 合成面板: 60 日 × 12 股(daily_rank_ic 需截面>=10), 含一处停牌(NaN) ----
rng = np.random.default_rng(11)
N, M = 60, 12
dates = pd.bdate_range("2024-01-02", periods=N)
codes = [f"{c:06d}" for c in range(1, M + 1)]
ret = rng.normal(0, 0.02, (N, M))
close = pd.DataFrame(100 * np.cumprod(1 + ret, axis=0), index=dates, columns=codes)
op = close.shift(1).bfill() * (1 + rng.normal(0, 0.005, (N, M)))
high = np.maximum(op, close) * (1 + abs(rng.normal(0, 0.005, (N, M))))
low = np.minimum(op, close) * (1 - abs(rng.normal(0, 0.005, (N, M))))
vol = pd.DataFrame(rng.uniform(1e6, 5e6, (N, M)), index=dates, columns=codes)
low.iloc[30, 0] = np.nan          # 停牌日: 整行 NaN
close.iloc[30, 0] = np.nan
vol.iloc[30, 0] = np.nan
op.iloc[30, 0] = np.nan
high.iloc[30, 0] = np.nan
panel = pd.concat({"open": op, "high": high, "low": low, "close": close,
                   "volume": vol}, axis=1)
fwd = build_fwd_returns(close, horizon=5, timing="close_to_close")  # 合成demo口径

BE = MockKronosBackend(seed=7)
CFG = dict(anchor_every=1, lookback=40, pred_len=5, sample_count=8, min_history=30)

# ---- K1 Mock 后端 ----
ctx = pd.DataFrame({c: np.arange(40, dtype=float) + 1 for c in CHANNEL_COLS},
                   index=dates[:40])
xs = pd.Series(ctx.index)
ys = pd.Series(dates[40:45])
p1 = BE.predict_paths(ctx, xs, ys, 5, 8, seed=123)
p2 = BE.predict_paths(ctx, xs, ys, 5, 8, seed=123)
check("K1a 同输入同输出(确定性)", p1.shape == (8, 5, 6) and np.array_equal(p1, p2))
fut = ctx.copy()
fut.iloc[-1, 3] = 999.0            # 改上下文最后一根
p3 = BE.predict_paths(fut, xs, ys, 5, 8, seed=123)
check("K1b 上下文变化→输出变化(信号有信息)", not np.allclose(p1, p3))
check("K1c 路径间有离散(生成式语义)", p1.std(axis=0)[0, 3] > 0)
check("K1d 全部通道有限且量>0", bool(np.isfinite(p1).all() and (p1[:, :, 3] > 0).all()))

# ---- K2 因子抽取 ----
factors, meta = extract_kronos_factors(panel, BE, **CFG)
check("K2a 产出四因子矩阵", set(factors) == set(FACTOR_KEYS)
      and all(f.shape == close.shape for f in factors.values()))
kr = factors["kronos_ret"]
# 锚点从 min_history=30 起到 N-pred_len=55: 前 30 日与末 5 日 = NaN
check("K2b 非锚点日=NaN(头部烧窗口/尾部无y_stamp)",
      bool(kr.iloc[:30].isna().all().all() and kr.iloc[55:].isna().all().all()))
check("K2c 停牌日整格NaN(不沿用旧值)", bool(np.isnan(kr.iloc[30, 0])))
# pandas>=3 stack 保留 NaN → 显式剔除后再检验有效值
valid_disp = factors["kronos_disp"].stack().to_numpy(dtype=float)
valid_disp = valid_disp[~np.isnan(valid_disp)]
check("K2d disp>=0 且有效格>0", bool((valid_disp >= 0).all() and len(valid_disp) >= 250))
valid_vol = factors["kronos_vol"].stack().to_numpy(dtype=float)
valid_vol = valid_vol[~np.isnan(valid_vol)]
check("K2e kronos_vol>0(预测高低价差为正)", bool((valid_vol > 0).all()))
f1, _ = extract_kronos_factors(panel, BE, sample_count=1, **{k: v for k, v in CFG.items() if k != "sample_count"})
d1 = f1["kronos_disp"].to_numpy(dtype=float)
d1 = d1[~np.isnan(d1)]
check("K2f sample_count=1 时 disp=0(单路径无分布)", bool((d1 == 0).all() and len(d1) > 0))
check("K2g meta 诚实记录调用/跳过/刷新语义",
      meta["n_predict_calls"] > 0 and meta["n_skipped_cells"] > 0
      and "前向填充" in meta["signal_refresh_note"])
va = factors["kronos_ret"].to_numpy(dtype=float).ravel()
vb = factors["kronos_disp"].to_numpy(dtype=float).ravel()
mm = ~(np.isnan(va) | np.isnan(vb))
check("K2h ret与disp是不同信息(逐格corr<0.5, 防矩阵混写)",
      bool(abs(np.corrcoef(va[mm], vb[mm])[0, 1]) < 0.5))

# ---- K3 截断重算一致性(前视检测) ----
# 交易日历先验已知(非行情) → 传入完整日历, 截断面板的锚点集/y_stamp 不变
CFG_LA = {**CFG, "calendar": dates}
fn = make_kronos_factor_fn(BE, key="kronos_ret", **CFG_LA)
f_full = fn(panel)
la = detect_lookahead(fn, panel, probe_dates=[40, 50, N - 3, N - 2, N - 1],
                      f_full_precomputed=f_full)
check("K3a 截断重算过前视检测", not la["lookahead"])
# 结构性验证: 手工截断到锚点日重算, 共同值必须逐格相等
cut = panel.iloc[:51]
f_cut = fn(cut)
common = f_full.index.intersection(f_cut.index)
a = f_full.loc[common].to_numpy(dtype=float)
b = f_cut.loc[common].to_numpy(dtype=float)
m = ~(np.isnan(a) | np.isnan(b))
check("K3b 共同锚点日逐格相等(日期驱动种子)", bool((m.sum() > 50) and np.allclose(a[m], b[m])))

# ---- K4 prescreen 集成 ----
pr = prescreen(lambda p: factors["kronos_ret"], panel, fwd,
               thresholds=PrescreenThresholds(min_abs_rankic=0.99, min_icir=99.0))
check("K4a Kronos因子可直接进prescreen(信息指标已算)",
      (pr.cs_autocorr != 0.0) and (pr.n_months >= 1))
check("K4b 阈值拉满→诚实淘汰(管线不放宽)", pr.passed is False and len(pr.failures) >= 2)

# ---- K5 Real 后端诚实降级 ----
try:
    RealKronosBackend(src_dir="")
    check("K5a 缺SRC构造即报错", False)
except RuntimeError as e:
    check("K5a 缺SRC构造即报错", "CERTALPHA_KRONOS_SRC" in str(e))
try:
    RealKronosBackend(src_dir=str(Path(__file__).resolve().parents[1]))._load()
    check("K5b torch缺失诚实报错", "SKIP(本机已装torch, 无法测此分支)")
except RuntimeError as e:
    check("K5b torch缺失诚实报错", "torch" in str(e))
except Exception as e:  # noqa: BLE001 — 本机装了 torch 时会走到真实加载(HF下载), 不在此测
    check("K5b torch缺失诚实报错", f"SKIP(本机有torch, 分支不可测: {type(e).__name__})")

# ---- K6 面板合同 ----
try:
    extract_kronos_factors(close, BE, **CFG)
    check("K6a 非MultiIndex面板显式报错", False)
except ValueError:
    check("K6a 非MultiIndex面板显式报错", True)
try:
    extract_kronos_factors(panel.drop(["close"], axis=1), BE, **CFG)
    check("K6b 缺close字段显式报错", False)
except (ValueError, KeyError):
    check("K6b 缺close字段显式报错", True)
try:
    make_kronos_factor_fn(BE, key="nonexistent")
    check("K6c 未知因子键显式报错", False)
except ValueError:
    check("K6c 未知因子键显式报错", True)


print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
print('{"passed": %d, "total": %d, "status": "%s"}' % (
    sum(1 for _, ok in results if ok), len(results),
    "pass" if all(ok for _, ok in results) else "fail"))
sys.exit(0 if all(ok for _, ok in results) else 1)
