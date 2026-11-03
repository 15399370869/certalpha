# 本地一致性预验证: 模拟聚宽执行路径 vs CertAlpha 因子计算
# 对 4 个表达式, 用同一合成面板分别按:
#   A) CertAlpha make_operator_env 白名单算子
#   B) 导出策略的 pandas 平移代码(从生成的 .py 中提取翻译表达式直接 eval)
# 逐位对比因子值 (NaN mask + 数值), 应 corr=1.0 / 逐位一致。
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Quantity Finance\ai挖掘因子\certalpha")
from certalpha.orchestrator import compile_expression
from certalpha.export_jq import translate_expression, normalize_expression
from certalpha.spec import FactorSpec, LabelSpec

rng = np.random.default_rng(99)
dates = pd.date_range("2021-01-01", periods=200, freq="B")
codes = [f"S{i}" for i in range(50)]
close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.02, (200, 50)), axis=0),
                     index=dates, columns=codes)
volume = pd.DataFrame(np.abs(rng.normal(1e6, 3e5, (200, 50))), index=dates, columns=codes)
high = close * (1 + np.abs(rng.normal(0, 0.01, (200, 50))))
low = close * (1 - np.abs(rng.normal(0, 0.01, (200, 50))))
amount = volume * close                     # 近似
total_mv = close * 1e8                      # 近似(市值∝价格, 排名型因子下等价于价格排名)

# MultiIndex 面板(CertAlpha 编译器要求)
panel = pd.concat([close, volume, high, low, amount, total_mv], axis=1,
                  keys=["close", "volume", "high", "low", "amount", "total_mv"])
panel = panel.sort_index(axis=1)

factors = {
    "B2": "rank(-ts_mean(corr(volume,close,5),10))",
    "E4": "rank(-ts_mean((high-close)/(high-low+0.01),10) - ts_mean(corr(volume,close,10),10) - ts_std(close/ts_mean(close,20)-1,20))",
    "R20": "rank(-(close/delay(close,20)-1) - corr(volume,close,20))",
    "BIG": "rank(rank(ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)) + rank(ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),60)) + rank(rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)) + rank(ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,10)/ts_mean(volume,10)))) + rank(rank(-ema(corr(volume,close,3), 10))) + rank(rank(-ts_mean(corr(volume,close,3), 20))) + rank(rank(-ema(corr(volume,close,10), 10))) + rank(rank((close/ts_mean(close,5)-close/ts_mean(close,20)) - (ts_std(volume,5)/ts_mean(volume,5)))) + rank(rank(-ema(corr(amount,close,5), 10))) + rank(rank(-(ts_std(volume,20)/ts_mean(volume,20)))))",
}

results = []
for key, expr in factors.items():
    # A) CertAlpha 编译执行
    spec = FactorSpec(factor_id=key, hypothesis="h", economic_rationale="m",
                      expression=expr, label=LabelSpec(horizon=5))
    fn = compile_expression(spec, panel)
    ca = fn(panel)

    # B) 聚宽翻译代码直接 eval(与生成的 .py 中因子行同源)
    jq = translate_expression(normalize_expression(expr))
    ns = {"close": close, "volume": volume, "high": high, "low": low,
          "amount": amount, "total_mv": total_mv, "np": np, "pd": pd}
    jqv = eval(jq, ns)

    # 逐位对比(对齐共同索引 + 按【列名】对齐 —— CertAlpha MultiIndex 面板
    # 经 sort_index 后列序为 S0,S1,S10..., 与独立 DF 原始序不同, 必须对齐)
    common = ca.index.intersection(jqv.index)
    ca_aligned = ca.loc[common]
    if isinstance(ca_aligned.columns, pd.MultiIndex):
        ca_aligned = ca_aligned.droplevel(0, axis=1)
    ca_aligned = ca_aligned.reindex(columns=jqv.columns)
    a = ca_aligned.to_numpy(dtype=float)
    b = jqv.loc[common].to_numpy(dtype=float)
    # 尾部对齐: 聚宽 LOOKBACK 缓冲不影响, 直接比共同区间
    both_nan = np.isnan(a) & np.isnan(b)
    neither = ~np.isnan(a) & ~np.isnan(b)
    mask_ok = (both_nan | neither).all()
    val_ok = mask_ok and np.allclose(a[neither], b[neither], atol=1e-9, rtol=1e-9)
    # Top-30 选股重合率(最后一天; 必须用【对齐后】的列, 否则列序错位假阳性)
    sa = pd.Series(a[-1], index=ca_aligned.columns).dropna().sort_values(ascending=False)
    sb = pd.Series(b[-1], index=jqv.columns).dropna().sort_values(ascending=False)
    overlap = len(set(sa.index[:30]) & set(sb.index[:30])) / 30.0
    ok = mask_ok and val_ok and overlap == 1.0
    results.append(ok)
    print("%s: mask_ok=%s value_ok=%s top30重合=%.1f%%" % (
        key, mask_ok, val_ok, overlap * 100))

print("\nRESULT:", "PASS" if all(results) else "FAIL")
sys.exit(0 if all(results) else 1)
