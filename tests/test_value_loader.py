# -*- coding: utf-8 -*-
"""P0 数据接入测试: value_loader asof 语义 + 编译器估值变量端到端.

覆盖:
  T1 asof 向后合并: t 日只用 effective_date <= t 的值
  T2 首条前 NaN (不回填未来 — 修复过的 bug 必须钉死)
  T3 30 日过期边界 (停牌/退市 → NaN, 不用陈旧值)
  T4 同日重复快照取最后一条
  T5 编译器: pe_ttm/pb 等变量在挂载后可编译执行
  T6 编译器: 未挂载时估值变量不可用 (KeyError → 明确报错)
  T7 attach_value_panels 列并集对齐 (行情票∪估值票)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.value_loader import (  # noqa: E402
    load_value_panels, attach_value_panels, attach_panels,
)


def _make_value_dir(tmp_path, rows_by_code, meta=True):
    vd = tmp_path / "value"
    vd.mkdir()
    for code, df in rows_by_code.items():
        df.to_csv(vd / f"{code}.csv", index=False, encoding="utf-8-sig")
    if meta:
        import json
        (vd / "_meta.json").write_text(json.dumps(
            {"pit_rule_version": "v1"}), encoding="utf-8")
    return vd


def _val_df(dates, pe, pb=None):
    d = {"date": dates, "pe_ttm": pe}
    if pb is not None:
        d["pb"] = pb
    return pd.DataFrame(d)


def test_asof_backward_merge(tmp_path):
    """T1: 估值每5日一条, 目标日线每日一格 — t 只用 <=t 最近值。"""
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01", "2018-01-06", "2018-01-11"],
                          [10.0, 12.0, 14.0])})
    dates = pd.bdate_range("2018-01-01", "2018-01-15")
    vp = load_value_panels(vd, dates, ["000001"])
    pe = vp["pe_ttm"]["000001"]
    assert pe["2018-01-01"] == 10.0
    assert pe["2018-01-05"] == 10.0          # 01-06 未生效 → 仍用 01-01
    assert pe["2018-01-08"] == 12.0          # 01-08 用 01-06 快照
    assert pe["2018-01-15"] == 14.0


def test_nan_before_first_snapshot(tmp_path):
    """T2: 目标日早于首条 → NaN (不回填未来)。"""
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-10"], [10.0])})
    dates = pd.DatetimeIndex(["2018-01-08", "2018-01-09", "2018-01-10"])
    vp = load_value_panels(vd, dates, ["000001"])
    pe = vp["pe_ttm"]["000001"]
    assert np.isnan(pe.iloc[0]) and np.isnan(pe.iloc[1])
    assert pe.iloc[2] == 10.0


def test_stale_beyond_30d(tmp_path):
    """T3: 生效日距目标日 >30 天 → NaN (停牌/退市不用陈旧值)。"""
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01"], [10.0])})
    dates = pd.DatetimeIndex(["2018-01-02", "2018-02-15"])
    vp = load_value_panels(vd, dates, ["000001"])
    pe = vp["pe_ttm"]["000001"]
    assert pe.iloc[0] == 10.0
    assert np.isnan(pe.iloc[1])              # 45 天 → 过期


def test_duplicate_dates_keep_last(tmp_path):
    """T4: 同日两条快照 → 取最后一条(最新)。"""
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01", "2018-01-01"], [10.0, 11.0])})
    dates = pd.DatetimeIndex(["2018-01-02"])
    vp = load_value_panels(vd, dates, ["000001"])
    assert vp["pe_ttm"]["000001"].iloc[0] == 11.0


def test_missing_code_all_nan(tmp_path):
    """T5b: 行情票无估值 CSV → 全 NaN, 不伪造。"""
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01"], [10.0])})
    dates = pd.DatetimeIndex(["2018-01-02"])
    vp = load_value_panels(vd, dates, ["000001", "999999"])
    assert vp["pe_ttm"]["999999"].isna().all()


def test_empty_dir_returns_empty(tmp_path):
    """T5c: 目录不存在 → 空 dict (调用方降级, 不伪造)。"""
    vp = load_value_panels(tmp_path / "nope",
                           pd.DatetimeIndex(["2018-01-02"]), ["000001"])
    assert vp == {}


def test_compiler_value_vars_end_to_end(tmp_path):
    """T5: 挂载后编译器可用 pe_ttm/pb; 表达式产出截面矩阵。"""
    from certalpha.orchestrator import make_operator_env, FactorSpec, compile_expression
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01", "2018-01-02"], [10.0, 11.0], [2.0, 2.1]),
        "000002": _val_df(["2018-01-01", "2018-01-02"], [20.0, 19.0], [1.0, 1.2]),
    })
    dates = pd.bdate_range("2018-01-01", "2018-01-03")
    cols = pd.MultiIndex.from_tuples(
        [(f, c) for f in ("close", "pe_ttm", "pb") for c in ("000001", "000002")])
    panel = pd.DataFrame(np.nan, index=dates, columns=cols)
    panel["close"] = 10.0
    panel["pe_ttm"].loc[:, "000001"] = [10.0, 11.0, 11.0]   # asof 后第三日用 01-02 值
    panel["pe_ttm"].loc[:, "000002"] = [20.0, 19.0, 19.0]
    panel["pb"].loc[:, "000001"] = [2.0, 2.1, 2.1]
    panel["pb"].loc[:, "000002"] = [1.0, 1.2, 1.2]
    env = make_operator_env(panel)
    assert "pe_ttm" in env and "pb" in env
    out = env["rank"](-env["pe_ttm"])          # 低 PE 多头
    assert isinstance(out, pd.DataFrame) and out.shape == (3, 2)
    # 编译器路径
    spec = FactorSpec("t1", "低PE反转", "价值族", "rank(-pe_ttm)")
    fn = compile_expression(spec, panel)
    res = fn(panel)
    assert res.shape == (3, 2)


def test_compiler_without_value_panels():
    """T6: 未挂载估值字段 → 表达式用 pe_ttm 应报错而非静默 NaN。

    方案D(用户裁定 2026-10-06): 报错时机从"运行期 NameError"提前到"编译期
    字段预检"(友好拒绝, reason 可读), 因此 compile_expression 本身就抛。
    """
    from certalpha.orchestrator import compile_expression, FactorSpec
    spec = FactorSpec("t2", "x", "y", "rank(-pe_ttm)")
    dates = pd.bdate_range("2018-01-01", "2018-01-03")
    cols = pd.MultiIndex.from_tuples(
        [(f, c) for f in ("close",) for c in ("000001", "000002")])
    panel = pd.DataFrame(10.0, index=dates, columns=cols)
    with pytest.raises(Exception):
        compile_expression(spec, panel)    # 编译期字段预检: 未挂载 → 明确拒绝


def test_attach_value_panels_union(tmp_path):
    """T7: 估值票比行情票多/少 → 列并集对齐, 缺口 NaN。"""
    from certalpha.panel_loader import PanelBundle
    vd = _make_value_dir(tmp_path, {
        "000001": _val_df(["2018-01-01"], [10.0]),
        "000003": _val_df(["2018-01-01"], [30.0]),   # 行情没有的票
    })
    dates = pd.bdate_range("2018-01-01", "2018-01-05")
    cols = pd.MultiIndex.from_tuples(
        [(f, c) for f in ("close",) for c in ("000001", "000002")])
    panel = pd.DataFrame(10.0, index=dates, columns=cols)
    bundle = PanelBundle(panel=panel, close=panel["close"], open_=panel["close"],
                         high=panel["close"], low=panel["close"],
                         volume=panel["close"], amount=None,
                         codes=["000001", "000002"], excluded=[], quality={},
                         meta={})
    n = attach_value_panels(bundle, vd)
    assert n >= 1
    assert ("pe_ttm", "000001") in bundle.panel.columns
    # 语义: 估值按行情票轴裁剪 — 行情没有的票不挂载(工作台只消费 bundle.codes)
    assert ("pe_ttm", "000003") not in bundle.panel.columns
    # 行情有但估值缺的票 → NaN, 不伪造
    assert bundle.panel["pe_ttm"]["000002"].isna().all()
    # close 列未被破坏
    assert bundle.panel["close"]["000002"].notna().all()


def test_attach_panels_zero_columns_is_noop():
    """T8: 字典有字段但 DataFrame 零列时应安全降级，不抛 pandas MultiIndex 异常。"""
    from certalpha.panel_loader import PanelBundle
    dates = pd.bdate_range("2024-09-23", periods=3)
    cols = pd.MultiIndex.from_tuples([("close", "000001")])
    panel = pd.DataFrame(10.0, index=dates, columns=cols)
    bundle = PanelBundle(panel=panel.copy(), close=panel["close"],
                         open_=panel["close"], high=panel["close"],
                         low=panel["close"], volume=panel["close"],
                         amount=None, codes=["000001"], excluded=[],
                         quality={}, meta={})
    empty = pd.DataFrame(index=dates)
    before = bundle.panel.copy()
    assert attach_panels(bundle, {"total_mv": empty, "float_mv": empty}) == 0
    pd.testing.assert_frame_equal(bundle.panel, before)


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = 0
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
    counter = _Counter()
    r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                    plugins=[counter])
    # run_all.py 汇总协议: "== 汇总: PASS / TOTAL =="
    print(f"\n== 汇总: {counter.passed} / {counter.total} ==")
    sys.exit(r)
