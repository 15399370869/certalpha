"""四步流水线 pipeline.py 单元测试。

遵循项目约定: 不依赖 pytest, 自带断言与 "汇总: PASS / TOTAL" 自报告,
由 tests/run_all.py 统一聚合计数。

运行:
    .venv/Scripts/python tests/test_pipeline_fourstep.py
"""
import sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from certalpha.pipeline import (
    layer_backtest, classify_factors, low_redundancy_select,
    ic_weighted_combine, ridge_combine, FactorGrade, LayerResult,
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


def _mk_panel(n_days=120, n_stocks=80, seed=1):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    stocks = [f"{i:06d}" for i in range(n_stocks)]
    factor = pd.DataFrame(rng.randn(n_days, n_stocks), index=dates, columns=stocks)
    fwd = pd.DataFrame(rng.randn(n_days, n_stocks) * 0.02, index=dates, columns=stocks)
    fwd -= factor * 0.01   # 注入反转信号: 高因子→低未来收益, 与 A 股反转异象一致
    return factor, fwd


# ── Step2 分层回测 ──────────────────────────────────────────────

def test_layer_backtest_basic():
    factor, fwd = _mk_panel()
    lr = layer_backtest(factor, fwd, n_groups=5)
    check(isinstance(lr, LayerResult), "LayerResult 类型")
    check(len(lr.group_mean_ic) == 5, "5 组")
    check(lr.n_days > 50, f"有效截面日 {lr.n_days} > 50")
    check(lr.top_bottom_spread > 0, f"注入信号→正 spread, 得 {lr.top_bottom_spread:.6f}")


def test_layer_backtest_aligned_panels():
    factor, fwd = _mk_panel()
    bad = fwd.copy()
    bad.index = [d + pd.Timedelta(days=1) for d in bad.index]
    try:
        layer_backtest(factor, bad)
        check(False, "日期错位应抛 AssertionError")
    except AssertionError:
        check(True, "日期错位抛 AssertionError")


def test_layer_backtest_few_stocks():
    factor, fwd = _mk_panel(n_stocks=8)
    lr = layer_backtest(factor, fwd, n_groups=3, min_stocks=10)
    check(lr.n_days == 0, "不足 min_stocks 截面日 → n_days=0")


# ── Step2 三档分类 ──────────────────────────────────────────────

def test_classify_small_batch_abs_mode():
    evals = [
        {"factor_id": "a", "expression": "A", "mean_rankic": 0.0161, "icir": 0.084,
         "spread": 0.00005, "spread_t": 0.08, "coverage": 0.9, "monthly_pos_share": 0.55},
        {"factor_id": "b", "expression": "B", "mean_rankic": 0.0158, "icir": 0.074,
         "spread": 0.00088, "spread_t": 1.39, "coverage": 0.9, "monthly_pos_share": 0.53},
    ]
    grades = classify_factors(evals)
    check(len(grades) == 2, "2 个分类结果")
    by_id = {g.factor_id: g for g in grades}
    check(by_id["a"].grade == "合格", f"a 应为 合格, 得 {by_id['a'].grade}")
    check(by_id["b"].grade == "无效", f"b (ICIR 0.074<0.08) 应为 无效, 得 {by_id['b'].grade}")


def test_classify_large_batch_minmax():
    evals = [{"factor_id": f"f{i}", "expression": f"f{i}", "mean_rankic": 0.005 * i,
              "icir": 0.02 * i, "spread": 0.001 * i, "spread_t": 0.5 * i,
              "coverage": 0.9, "monthly_pos_share": 0.5 + 0.01 * i}
             for i in range(1, 9)]
    grades = classify_factors(evals)
    check(len(grades) == 8, "8 个分类结果")
    check(grades[0].grade == "无效", f"最弱 ICIR=0.02 → 无效, 得 {grades[0].grade}")
    check(grades[-1].grade == "精英", f"最强 ICIR=0.16 → 精英, 得 {grades[-1].grade}")
    comps = [g.composite for g in grades]
    mono = all(comps[i] <= comps[i + 1] for i in range(len(comps) - 1))
    check(mono, "composite 单调")


def test_classify_empty():
    check(classify_factors([]) == [], "空输入返回 []")


# ── Step4 低冗余门槛 ────────────────────────────────────────────

def test_low_redundancy_select_keeps_low_corr():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    stocks = [f"{i:06d}" for i in range(60)]
    rng = np.random.RandomState(7)
    base = pd.DataFrame(rng.randn(100, 60), index=dates, columns=stocks)
    f_a = base + rng.randn(100, 60) * 0.01
    f_b = base + rng.randn(100, 60) * 0.01   # 与 a 高相关
    f_c = pd.DataFrame(rng.randn(100, 60), index=dates, columns=stocks)
    fm = {"a": f_a, "b": f_b, "c": f_c}
    scores = {"a": 80.0, "b": 79.0, "c": 50.0}
    kept = low_redundancy_select(fm, scores, corr_threshold=0.6, keep_ratio=1.0)
    check("a" in kept, f"a 保留, 得 {kept}")
    check("c" in kept, f"c 保留, 得 {kept}")
    check("b" not in kept, f"b 与 a 冗余应剔, 得 {kept}")


def test_low_redundancy_select_keep_ratio():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    stocks = [f"{i:06d}" for i in range(60)]
    rng = np.random.RandomState(7)
    fm = {f"f{i}": pd.DataFrame(rng.randn(100, 60), index=dates, columns=stocks)
          for i in range(6)}
    scores = {f"f{i}": float(i) for i in range(6)}
    kept = low_redundancy_select(fm, scores, corr_threshold=0.9, keep_ratio=0.5)
    check(len(kept) == 3, f"独立因子全保留→裁剪一半, 得 {len(kept)}")


def test_low_redundancy_empty():
    check(low_redundancy_select({}, {}) == [], "空输入返回 []")


# ── Step3 多因子合成 ────────────────────────────────────────────

def test_ic_weighted_combine():
    factor, _ = _mk_panel()
    fm = {"a": factor, "b": factor * -0.5 + 1.0}
    ics = {"a": 0.02, "b": -0.01}
    out = ic_weighted_combine(fm, ics, ["a", "b"])
    check(out.shape == factor.shape, "合成面板形状")
    check(np.allclose(out, factor, atol=1e-9), "负 IC 权重为 0 → 合成只含 a")


def test_ic_weighted_combine_all_zero_weights():
    factor, _ = _mk_panel()
    fm = {"a": factor}
    out = ic_weighted_combine(fm, {"a": 0.0}, ["a"])
    check(np.allclose(out, 0.0), "全零权重 → 0")


def test_ridge_combine():
    factor, fwd = _mk_panel()
    fm = {"a": factor, "b": factor * 0.8 + np.random.RandomState(1).randn(*factor.shape) * 0.5}
    out, meta = ridge_combine(fm, fwd, ["a", "b"], alpha=1.0)
    check(out.shape == factor.shape, "合成面板形状")
    check(meta["n_days"] > 50, f"有效截面日 {meta['n_days']} > 50")
    check(set(meta["coefs"].keys()) == {"a", "b"}, "系数包含 a/b")


def test_ridge_combine_too_few_stocks():
    factor, fwd = _mk_panel(n_stocks=10)
    fm = {"a": factor}
    out, meta = ridge_combine(fm, fwd, ["a"], alpha=1.0)
    check(out.shape == factor.shape, "面板形状(回退 IC 加权)")


def main():
    print("== 四步流水线 pipeline 测试 ==")
    tests = [
        ("分层回测-基础", test_layer_backtest_basic),
        ("分层回测-日期对齐", test_layer_backtest_aligned_panels),
        ("分层回测-少股票", test_layer_backtest_few_stocks),
        ("分类-小批量abs", test_classify_small_batch_abs_mode),
        ("分类-大批量minmax", test_classify_large_batch_minmax),
        ("分类-空", test_classify_empty),
        ("低冗余-保留低相关", test_low_redundancy_select_keeps_low_corr),
        ("低冗余-裁剪比例", test_low_redundancy_select_keep_ratio),
        ("低冗余-空", test_low_redundancy_empty),
        ("合成-IC加权", test_ic_weighted_combine),
        ("合成-全零权重", test_ic_weighted_combine_all_zero_weights),
        ("合成-岭回归", test_ridge_combine),
        ("合成-岭回归少股", test_ridge_combine_too_few_stocks),
    ]
    for name, fn in tests:
        print(f"  [{name}]")
        fn()
    print(f"== 汇总: {_passed} / {_total} ==")
    print('{"passed": %d, "total": %d, "status": "%s"}' % (
        _passed, _total, "pass" if _passed == _total else "fail"))
    sys.exit(0 if _passed == _total else 1)


if __name__ == "__main__":
    main()