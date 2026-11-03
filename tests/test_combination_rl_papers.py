# -*- coding: utf-8 -*-
"""论文驱动的组合层优化测试 (2026-09-03, 59 篇 RL×多因子精读落地)。

覆盖:
  1. dirichlet_combine 权重非负且和为 1, IC 强度方向正确
  2. temperature_scale_weight 温度控制集中度 (T→0 one-hot, T→∞ 均匀)
  3. corr_penalty 高相关因子权重被压低 (低相关优先)
  4. family_hierarchical_combine 家族分层合成正常
  5. beta_penalized_eval α-β-TC 复合评估返回完整指标
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from certalpha.pipeline import (
    dirichlet_combine, temperature_scale_weight,
    family_hierarchical_combine, beta_penalized_eval,
)

_passed = 0
_total = 0


def check(cond, msg):
    global _passed, _total
    _total += 1
    if cond:
        _passed += 1
    else:
        print(f"  [FAIL] {msg}")


def _mk_panel(n_days=120, n_stocks=60, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    stocks = [f"{i:06d}" for i in range(n_stocks)]
    p0 = 100.0 + rng.randn(n_stocks) * 10
    prices = np.zeros((n_days, n_stocks))
    prices[0] = p0
    for t in range(1, n_days):
        prices[t] = 100.0 + 0.95 * (prices[t-1] - 100.0) + rng.randn(n_stocks) * 5.0
    return pd.DataFrame(prices, index=dates, columns=stocks)


def _mk_fwd(panel, h=5):
    return panel.shift(-h) / panel - 1.0


def _mk_factor_panels(panel, seeds):
    """构造多个略有差异的因子面板 (部分高相关)。"""
    rng = np.random.RandomState(7)
    panels = {}
    for i, s in enumerate(seeds):
        f = pd.DataFrame(0.0, index=panel.index, columns=panel.columns)
        for d in range(len(panel)):
            # 因子 = 若干期收益率之和 + 噪声
            rets = panel.pct_change().fillna(0.0)
            vals = rets.iloc[max(0, d-5):d+1].sum().to_numpy()
            noise = rng.randn(len(panel.columns)) * (0.05 if i < 2 else 0.5)
            f.iloc[d] = vals + noise
        panels[s] = f
    return panels


# ── 1. dirichlet_combine ────────────────────────────────────────

def t1_dirichlet_basic():
    print("1. dirichlet_combine 基础行为")
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    seeds = [f"expr_{i}" for i in range(4)]
    fm = _mk_factor_panels(panel, seeds)

    # 因子 0/1 强 IC (与未来收益正相关), 2/3 弱
    ic_vals = {"expr_0": 0.06, "expr_1": 0.04, "expr_2": 0.01, "expr_3": 0.005}
    icir_vals = {"expr_0": 1.2, "expr_1": 0.9, "expr_2": 0.3, "expr_3": 0.2}

    # 隔离相关性惩罚: corr_penalty=0 测纯浓度排序 (t3 单独测惩罚)
    out, meta = dirichlet_combine(fm, ic_vals, icir_vals, fm,
                                  seeds, temperature=1.0, corr_penalty=0.0)
    w = meta["weights"]
    # 权重非负且和为 1
    check(all(v >= 0 for v in w.values()), f"权重非负: {w}")
    check(abs(sum(w.values()) - 1.0) < 1e-6, f"权重和为 1: {sum(w.values()):.4f}")
    # 强因子权重 > 弱因子权重
    check(w["expr_0"] > w["expr_2"], f"强 IC 因子权重更高: {w}")
    check(w["expr_1"] > w["expr_3"], f"次强因子权重高于最弱: {w}")
    # 输出面板形状一致
    check(out.shape == panel.shape, f"输出面板形状: {out.shape} vs {panel.shape}")
    # alpha 全部为正
    check(all(v > 0 for v in meta["alphas"].values()), "浓度参数全正")


# ── 2. temperature_scale_weight ─────────────────────────────────

def t2_temperature():
    print("2. temperature_scale_weight 温度控制")
    alphas = {"a": 0.8, "b": 0.15, "c": 0.05}
    # 高温 → 均匀
    w_high = temperature_scale_weight(alphas, temperature=100.0)
    check(abs(max(w_high.values()) - min(w_high.values())) < 0.05,
          f"高温趋于均匀: {w_high}")
    # 低温 → one-hot
    w_low = temperature_scale_weight(alphas, temperature=1e-3)
    check(w_low["a"] > 0.99, f"低温趋于 one-hot: {w_low}")
    # 中间态: a 最大
    w_mid = temperature_scale_weight(alphas, temperature=1.0)
    check(w_mid["a"] > w_mid["b"] > w_mid["c"], f"中间态保序: {w_mid}")
    check(abs(sum(w_mid.values()) - 1.0) < 1e-9, "softmax 和为 1")


# ── 3. corr_penalty 效果 ────────────────────────────────────────

def t3_corr_penalty():
    print("3. corr_penalty 低相关优先")
    panel = _mk_panel()
    seeds = ["expr_0", "expr_1", "expr_2"]
    fm = _mk_factor_panels(panel, seeds)
    # expr_0 与 expr_1 高度相关 (同源+低噪), expr_2 独立高噪声
    ic_vals = {"expr_0": 0.05, "expr_1": 0.05, "expr_2": 0.05}
    icir_vals = {"expr_0": 1.0, "expr_1": 1.0, "expr_2": 1.0}

    # 无惩罚: 两个高相关因子因同 IC 得相似权重
    _, meta_no = dirichlet_combine(fm, ic_vals, icir_vals, fm, seeds,
                                   temperature=0.5, corr_penalty=0.0)
    w_no = meta_no["weights"]
    # 有惩罚: 高相关重复暴露被压低, 每个因子权重更均匀
    _, meta_p = dirichlet_combine(fm, ic_vals, icir_vals, fm, seeds,
                                  temperature=0.5, corr_penalty=5.0)
    w_p = meta_p["weights"]
    # 有惩罚时 expr_0/expr_1 的合计权重应低于无惩罚时 (因为互相惩罚)
    tot_no = w_no["expr_0"] + w_no["expr_1"]
    tot_p = w_p["expr_0"] + w_p["expr_1"]
    check(tot_p < tot_no + 1e-6, f"相关惩罚压低重复暴露: no={tot_no:.3f} p={tot_p:.3f}")
    # 或独立因子 expr_2 权重上升
    check(w_p["expr_2"] >= w_no["expr_2"] - 1e-6,
          f"独立因子权重不被惩罚: no={w_no['expr_2']:.3f} p={w_p['expr_2']:.3f}")


# ── 4. family_hierarchical_combine ──────────────────────────────

def t4_family():
    print("4. family_hierarchical_combine 家族分层")
    panel = _mk_panel()
    seeds = ["mom_1", "mom_2", "rev_1", "size_1"]
    fm = _mk_factor_panels(panel, seeds)
    ic_vals = {"mom_1": 0.05, "mom_2": 0.04, "rev_1": 0.03, "size_1": 0.02}
    icir_vals = {k: 1.0 for k in seeds}
    fam = {"mom_1": "momentum", "mom_2": "momentum",
           "rev_1": "reversal", "size_1": "size"}

    out, meta = family_hierarchical_combine(fm, ic_vals, icir_vals, fm,
                                            fam, seeds, temperature=1.0)
    check(out.shape == panel.shape, f"输出形状: {out.shape}")
    check("families" in meta, "meta 含 families")
    check(set(meta["families"].keys()) == {"momentum", "reversal", "size"},
          f"家族分组: {list(meta['families'].keys())}")
    # momentum 家族有 2 个成员 → dirichlet 组合; 单一家族 → single
    check(meta["families"]["momentum"]["method"] == "dirichlet",
          "momentum 组内 dirichlet")
    check(meta["families"]["reversal"]["method"] == "single",
          "reversal 单成员")
    check(abs(sum(meta["cross_weights"].values()) - 1.0) < 1e-3,
          f"组间权重和为 1: {meta['cross_weights']}")

    # 无 family_map 退化为 dirichlet
    out2, meta2 = family_hierarchical_combine(fm, ic_vals, icir_vals, fm,
                                              None, seeds)
    check("weights" in meta2, f"退化路径返回 dirichlet 结构: {list(meta2.keys())}")


# ── 5. beta_penalized_eval ──────────────────────────────────────

def t5_beta_eval():
    print("5. beta_penalized_eval α-β-TC")
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    seeds = ["expr_0", "expr_1", "expr_2", "expr_3"]
    fm = _mk_factor_panels(panel, seeds)
    out, _ = dirichlet_combine(fm, {s: 0.05 for s in seeds},
                               {s: 1.0 for s in seeds}, fm, seeds)

    # 无基准
    r = beta_penalized_eval(out, fwd, benchmark=None)
    check("mean_rankic" in r and "icir" in r and "combined_score" in r,
          f"返回完整指标: {list(r.keys())}")
    check("beta" in r and "turnover" in r, "含 beta/turnover")

    # 有基准 (等权市场收益)
    bench = fwd.mean(axis=1)
    r2 = beta_penalized_eval(out, fwd, benchmark=bench)
    check(r2["beta"] >= 0.0, f"beta 非负: {r2['beta']}")
    # 惩罚应让 |combined| ≤ |icir| (无论 ICIR 正负)
    check(abs(r2["combined_score"]) <= abs(r2["icir"]) + 1e-9,
          f"复合得分幅值 ≤ ICIR (惩罚生效): |{r2['combined_score']}| ≤ |{r2['icir']}|")


# ── 6. infer_family_map 家族分类 ────────────────────────────────

def t6_family_map():
    print("6. infer_family_map 表达式→家族")
    from certalpha.pipeline import infer_family_map
    fam = infer_family_map(['roc_5', 'macd_10', 'rsi_6', 'std_20',
                            'volume_5', 'amihud_20', '自定义'])
    check(fam['roc_5'] == 'momentum', f"roc→momentum: {fam['roc_5']}")
    check(fam['macd_10'] == 'momentum', f"macd→momentum: {fam['macd_10']}")
    check(fam['rsi_6'] == 'reversal', f"rsi→reversal: {fam['rsi_6']}")
    check(fam['std_20'] == 'lowvol', f"std→lowvol: {fam['std_20']}")
    check(fam['volume_5'] == 'volume', f"volume→volume: {fam['volume_5']}")
    check(fam['amihud_20'] == 'liquidity', f"amihud→liquidity: {fam['amihud_20']}")
    check(fam['自定义'] == 'other', f"未命中→other: {fam['自定义']}")
    check(len(fam) == 7, "7 个表达式全分类")


# ── 7. load_market_benchmark 基准加载 ────────────────────────────

def t7_benchmark():
    print("7. load_market_benchmark 等权基准")
    from certalpha.pipeline import load_market_benchmark
    bench = load_market_benchmark()
    check(len(bench) > 500, f"基准行数充足: {len(bench)}")
    check(isinstance(bench, pd.Series), "返回 Series")
    # 收益在合理范围 (-30% ~ +30% 日)
    extreme = bench[(bench < -0.2) | (bench > 0.2)]
    check(len(extreme) < 5, f"日收益极端值极少: {len(extreme)}")
    # 年化波动合理
    ann_vol = bench.std() * 252 ** 0.5
    check(0.10 < ann_vol < 0.60, f"年化波动合理域: {ann_vol:.2%}")


# ── 8. tune_combine_params 网格调参 ──────────────────────────────

def t8_tune():
    print("8. tune_combine_params 网格搜索")
    from certalpha.pipeline import tune_combine_params
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    seeds = ["roc_5", "rsi_6", "std_20", "volume_5"]
    fm = _mk_factor_panels(panel, seeds)
    ic_vals = {s: 0.04 for s in seeds}
    icir_vals = {s: 1.0 for s in seeds}

    r = tune_combine_params(fm, ic_vals, icir_vals, fwd,
                            temperatures=[0.5, 1.0],
                            kappas=[2.0, 4.0],
                            corr_penalties=[0.0, 1.0])
    check(r["n"] == 8, f"网格点数: {r['n']}")
    check(r["best"] is not None, "有最优参数")
    check(r["best"]["temperature"] in (0.5, 1.0), "最优温度在网格内")
    check("icir" in r["best"] and "score" in r["best"], "best 含指标")
    check(len(r["grid"]) == 8, "网格明细完整")

    # 空池安全
    r2 = tune_combine_params({}, {}, {}, fwd)
    check(r2["n"] == 0 and r2["best"] is None, "空池安全返回")


if __name__ == "__main__":
    t1_dirichlet_basic()
    t2_temperature()
    t3_corr_penalty()
    t4_family()
    t5_beta_eval()
    t6_family_map()
    t7_benchmark()
    t8_tune()
    print(f"\n== 汇总: {_passed} / {_total} ==")
    sys.exit(0 if _passed == _total else 1)