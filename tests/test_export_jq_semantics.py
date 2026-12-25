"""P1-A/B/C 修复回归: 聚宽翻译算子与 orchestrator 白名单算子逐位等价。

覆盖: ts_rank(并列值全计)/idx_max/idx_min(全NaN窗口不崩)/ema(前w-1天NaN)/wma,
以及 pandas 原生算子的 sanity。逐位比较含 NaN 位置与数值(rtol=1e-9)。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certalpha.export_jq import translate_expression
from certalpha.orchestrator import make_operator_env

results = []

def assert_close(ref, got, label, atol=1e-9, rtol=1e-9):
    a = np.asarray(ref, dtype=float)
    b = np.asarray(got, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    neither = ~np.isnan(a) & ~np.isnan(b)
    ok = True
    if not (both_nan | neither).all():
        print("FAIL %s: NaN mask mismatch" % label)
        ok = False
    elif not np.allclose(a[neither], b[neither], atol=atol, rtol=rtol, equal_nan=True):
        diff = np.abs(a[neither] - b[neither]).max()
        print("FAIL %s: value mismatch max|diff|=%.3e" % (label, diff))
        ok = False
    else:
        print("PASS %s" % label)
    results.append((label, ok))
    return ok

# ---- 构造含并列值 + 停牌 NaN + 长期停牌(全NaN窗口)的面板 ----
rng = np.random.default_rng(42)
dates = pd.date_range("2020-01-01", periods=30, freq="B")
codes = ["A", "B", "C"]
close = pd.DataFrame(rng.normal(100, 10, (30, 3)), index=dates, columns=codes)
close.iloc[5, 0] = close.iloc[4, 0]   # 并列值(ts_rank 关键)
close.iloc[5, 1] = close.iloc[4, 1]
close.iloc[10:13, 2] = np.nan          # 停牌 NaN
close.iloc[20:, 1] = np.nan            # 列 B 尾部长期停牌(全NaN窗口)

def eval_jq(expr, panel):
    jq = translate_expression(expr)
    ns = {"close": panel, "np": np, "pd": pd}
    return eval(jq, ns)

env = make_operator_env(close)

# ---- 自定义语义算子逐位等价 ----
assert_close(env["ts_rank"](close, 4), eval_jq("ts_rank(close, 4)", close),
             "ts_rank(close,4) ties+NaN")
assert_close(env["idx_max"](close, 5), eval_jq("idx_max(close, 5)", close),
             "idx_max(close,5) all-NaN-window")
assert_close(env["idx_min"](close, 5), eval_jq("idx_min(close, 5)", close),
             "idx_min(close,5) all-NaN-window")
assert_close(env["wma"](close, 6), eval_jq("wma(close, 6)", close),
             "wma(close,6)")
assert_close(env["ema"](close, 6), eval_jq("ema(close, 6)", close),
             "ema(close,6) first-w-1-NaN")

# ---- pandas 原生算子 sanity(orchestrator 实现即 pandas 原生, 直接对比) ----
for expr, call in [
    ("ts_mean(close, 5)", lambda: close.rolling(5).mean()),
    ("ts_std(close, 5)", lambda: close.rolling(5).std()),
    ("delay(close, 3)", lambda: close.shift(3)),
    ("ts_delta(close, 3)", lambda: close.diff(3)),
    ("corr(close, ts_std(close, 5), 8)", lambda: close.rolling(8).corr(close.rolling(5).std())),
    ("ts_sum(close, 5)", lambda: close.rolling(5).sum()),
    ("ts_max(close, 5)", lambda: close.rolling(5).max()),
    ("ts_min(close, 5)", lambda: close.rolling(5).min()),
    ("ts_quantile(close, 5, 0.3)", lambda: close.rolling(5).quantile(0.3)),
    ("ts_count(close, 5)", lambda: close.rolling(5, min_periods=1).count()),
    ("rank(close)", lambda: close.rank(axis=1)),
    ("sign(close - 100)", lambda: np.sign(close - 100)),
    ("clip(close, 90, 110)", lambda: close.clip(90, 110)),
]:
    assert_close(call(), eval_jq(expr, close), expr)

# ---- 复合表达式结构 sanity(叶子等价 + 翻译结构正确) ----
comp = translate_expression("rank(ts_rank(close, 4) + idx_max(close, 5))")
try:
    compile(comp, "<jq>", "eval")
    balanced = comp.count("(") == comp.count(")")
    results.append(("composite compiles+balanced", balanced))
    print("PASS composite compiles+balanced: %s" % balanced)
except SyntaxError as e:
    results.append(("composite compiles+balanced", False))
    print("FAIL composite syntax: %s" % e)

n_ok = sum(1 for _, ok in results if ok)
print("\n== 汇总: %d / %d ==" % (n_ok, len(results)))
print('{"passed": %d, "total": %d, "status": "%s"}' % (
    n_ok, len(results), "pass" if n_ok == len(results) else "fail"))
sys.exit(0 if n_ok == len(results) else 1)
