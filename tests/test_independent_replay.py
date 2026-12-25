"""Reference correctness, unsupported DSL and fail-closed boundary/tamper tests."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.independent_replay import (compare_panels, evaluate_expression,
    independent_metrics, next_open_labels, raw_to_panels, sha256_file, verify_files)


@pytest.fixture
def panels():
    random = np.random.default_rng(20261015)
    dates = pd.bdate_range("2021-01-04", periods=90)
    columns = [f"{i:06d}" for i in range(40)]
    close = pd.DataFrame(20 * np.exp(np.cumsum(random.normal(0, .02, (90, 40)), axis=0)), index=dates, columns=columns)
    return {"close": close, "open": close * random.uniform(.97, 1.03, (90, 40)),
            "volume": pd.DataFrame(random.uniform(1e5, 1e8, (90, 40)), index=dates, columns=columns)}


@pytest.mark.parametrize("expression", ["-ts_delta(close, 5) / delay(close, 5)",
    "ts_mean(volume, 5) / ts_mean(volume, 20)", "close / open - 1"])
def test_independent_factor_label_and_metrics_agree_with_production(panels, expression):
    from certalpha.orchestrator import compile_expression
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.prescreen import prescreen
    from certalpha.spec import FactorSpec
    panel = pd.concat(panels, axis=1)
    factor = compile_expression(FactorSpec("test", "test", "test", expression), panel)(panel).iloc[20:-5]
    independent = evaluate_expression(expression, panels).iloc[20:-5]
    labels = build_fwd_returns(panels["close"], horizon=5, open_=panels["open"])
    own_labels = next_open_labels(panels, horizon=5)
    assert compare_panels(labels, own_labels)["passed"]
    assert compare_panels(factor, independent)["passed"]
    expected = prescreen(lambda _: factor, panel.loc[factor.index], labels.loc[factor.index])
    actual = independent_metrics(independent, own_labels.loc[independent.index])
    for key in ["mean_rankic", "icir", "coverage", "turnover", "annual_turnover", "top_bottom_spread", "monotonicity"]:
        assert actual[key] == pytest.approx(getattr(expected, key), abs=1e-9)
    assert actual["group_means"] == expected.group_means
    assert actual["strict_monotonic"] == expected.strict_monotonic


@pytest.mark.parametrize("expression", ["rank(close)", "close.shift(-1)", "__import__('os')",
    "delay(close, -1)", "ts_mean(close, 1.5)", "close ** 2", "[close for x in close]", "open('x')", "1"])
def test_unsupported_dsl_fails_closed(panels, expression):
    with pytest.raises(ValueError):
        evaluate_expression(expression, panels)


def test_raw_rebuild_boundary_and_duplicates():
    raw = pd.DataFrame({"Trddt": ["2021-01-04"], "Stkcd": ["000001"], "Opnprc": [10.0],
        "Clsprc": [11.0], "Adjprcwd": [22.0], "Dnshrtrd": [100.0]})
    result = raw_to_panels(raw, ["000001"], before="2023-09-01")
    assert result["open"].iat[0, 0] == 20.0
    assert result["close"].iat[0, 0] == 22.0
    with pytest.raises(ValueError, match="Duplicate"):
        raw_to_panels(pd.concat([raw, raw]), ["000001"], before="2023-09-01")
    raw.loc[0, "Trddt"] = "2023-09-01"
    with pytest.raises(ValueError, match="sealed boundary"):
        raw_to_panels(raw, ["000001"], before="2023-09-01")


def test_labels_purge_horizon_and_use_next_open(panels):
    labels = next_open_labels(panels, 5)
    assert labels.iloc[-5:].isna().all().all()
    expected = panels["close"].iloc[5, 0] / panels["open"].iloc[1, 0] - 1
    assert labels.iloc[0, 0] == expected


def test_actual_content_tampering_and_missing_source_are_detected(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("date,close\n2021-01-04,10\n", encoding="utf-8")
    entry = [{"path": str(path), "sha256": sha256_file(path)}]
    verify_files(entry)
    path.write_text("date,close\n2021-01-04,11\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_files(entry)
    path.unlink()
    with pytest.raises(ValueError, match="missing file"):
        verify_files(entry)
    with pytest.raises(ValueError, match="No source"):
        verify_files([])


def test_changed_metric_input_is_not_false_pass(panels):
    factor = evaluate_expression("close / open - 1", panels)
    changed = factor.copy()
    changed.iloc[0, 0] += 1
    assert not compare_panels(factor, changed)["passed"]
    changed = factor.copy()
    changed.iloc[0, 0] = np.nan
    assert not compare_panels(factor, changed)["passed"]


def test_turnover_contract_explicitly_includes_first_zero(panels):
    factor = panels["close"].iloc[:3].copy()
    factor.iloc[0] = np.arange(40)
    factor.iloc[1] = -np.arange(40)
    factor.iloc[2] = -np.arange(40)
    actual = independent_metrics(factor, panels["open"].iloc[:3], n_top=1)
    assert list(actual["daily_turnover"].values()) == [0, 1, 0]
    assert actual["turnover"] == 0.3333
    assert actual["turnover_excluding_initial_day"] == .5


def test_reference_module_does_not_import_production_calculations():
    import ast
    import certalpha.independent_replay as module
    parsed = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imports = [n.module or "" for n in ast.walk(parsed) if isinstance(n, ast.ImportFrom)]
    assert not any(name.startswith("certalpha") for name in imports)


# ---------------------------------------------------------------------------
# Prescreen-card field-level reconciliation (方案A 补齐): every card metric
# must be reproducible by the independent module and agree with production.
# ---------------------------------------------------------------------------

_CARD_PRIMARY = ["-ts_delta(close, 5) / delay(close, 5)",
                 "ts_mean(volume, 5) / ts_mean(volume, 20)",
                 "close / open - 1"]


def _production_card(expression, panels):
    """跑生产预筛卡, 返回 (factor, PrescreenResult)。"""
    from certalpha.orchestrator import compile_expression
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.prescreen import prescreen
    from certalpha.spec import FactorSpec
    panel = pd.concat(panels, axis=1)
    spec = FactorSpec("card", "card", "card", expression)
    factor = compile_expression(spec, panel)(panel).iloc[20:-5]
    labels = build_fwd_returns(panels["close"], horizon=5, open_=panels["open"]).loc[factor.index]
    return factor, prescreen(lambda _: factor, panel.loc[factor.index], labels)


def _independent_card(expression, panels):
    """独立侧卡片: independent_metrics + 新增独立实现, 返回扁平 dict。"""
    from certalpha.independent_replay import (independent_cs_autocorr,
        independent_cs_autocorr_curve, independent_metrics,
        independent_monthly_ic_pos_share, independent_monotonicity_pvalue)
    factor = evaluate_expression(expression, panels).iloc[20:-5]
    labels = next_open_labels(panels, 5).loc[factor.index]
    metrics = independent_metrics(factor, labels, n_top=30)
    curve = independent_cs_autocorr_curve(factor)
    share, n_months = independent_monthly_ic_pos_share(metrics["daily_ic"])
    return {"factor": factor,
            "metrics": metrics,
            "cs_autocorr": independent_cs_autocorr(factor),
            "monthly_ic_pos_share": share, "n_months": n_months,
            "monotonicity_pvalue": independent_monotonicity_pvalue(metrics["group_means"]),
            "autocorr_lags": curve["autocorr_lags"],
            "signal_halflife_days": curve["signal_halflife_days"]}


@pytest.mark.parametrize("expression", _CARD_PRIMARY)
def test_card_info_metrics_reconcile_field_by_field(panels, expression):
    """cs_autocorr/月度IC占比/置换p值/半衰期/自相关衰减曲线 逐字段对账。"""
    from certalpha.prescreen import cross_sectional_autocorr
    p_factor, p_result = _production_card(expression, panels)
    ind = _independent_card(expression, panels)
    # 因子面板一致
    assert compare_panels(p_factor, ind["factor"])["passed"]
    # 1) 截面自相关(生产 round4 的读数)
    assert round(ind["cs_autocorr"], 4) == pytest.approx(p_result.cs_autocorr, abs=1e-9)
    assert round(ind["cs_autocorr"], 4) == round(cross_sectional_autocorr(p_factor), 4)
    # 2) 月度 IC 正号占比 + 月份数
    assert round(ind["monthly_ic_pos_share"], 4) == pytest.approx(p_result.monthly_ic_pos_share, abs=1e-9)
    assert ind["n_months"] == p_result.n_months
    # 3) 单调性置换检验 p 值(None 安全)
    assert ind["monotonicity_pvalue"] == p_result.monotonicity_pvalue
    # 4) 信号半衰期(None 安全) 与 5) 自相关衰减曲线(逐 lag)
    assert ind["signal_halflife_days"] == p_result.signal_halflife_days
    assert ind["autocorr_lags"] == p_result.autocorr_lags


@pytest.mark.parametrize("expression", _CARD_PRIMARY + ["delay(close, 40) / close - 1"])
def test_turnover_detail_and_daily_series_reconcile(panels, expression):
    """换手明细(中位数/P95/零换手日/调仓日平均)与逐日换手序列逐位对账。"""
    from certalpha.prescreen import turnover_daily_series, turnover_stats
    p_factor, p_result = _production_card(expression, panels)
    factor = evaluate_expression(expression, panels).iloc[20:-5]
    from certalpha.independent_replay import independent_turnover_profile
    profile = independent_turnover_profile(factor, n_top=30)  # 卡片默认 Top-30
    detail = turnover_stats(p_factor, n_top=30)
    assert detail == p_result.turnover_detail  # 卡片内明细与生产函数同源
    # 明细字段逐个对账(浮点 1e-12, NaN 安全)
    for key in ("mean_daily_turnover", "mean_turnover_days", "median", "p95"):
        expected, actual = detail[key], profile[key]
        assert (np.isnan(expected) and np.isnan(actual)) or abs(expected - actual) <= 1e-12, key
    for key in ("n_valid_days", "n_zero_days", "n_rebalance_days", "first_day_excluded"):
        assert detail[key] == profile[key], key
    # 逐日序列逐位对账
    production_daily = turnover_daily_series(p_factor, n_top=30).to_numpy(dtype=float)
    independent_daily = np.asarray(profile["daily"], dtype=float)
    assert production_daily.shape == independent_daily.shape
    assert np.allclose(production_daily, independent_daily, atol=1e-12, rtol=0, equal_nan=True)


def test_prescreen_reason_strings_reconcile(panels):
    """预筛拒绝原因逐字对账: |RankIC|/ICIR/覆盖率 三类原因 + 判定一致。"""
    from certalpha.independent_replay import independent_prescreen_reasons
    from certalpha.prescreen import (PrescreenThresholds, daily_rank_ic, prescreen,
                                     turnover_stats)
    from certalpha.orchestrator import compile_expression
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.spec import FactorSpec
    panel = pd.concat(panels, axis=1)
    expression = "-ts_delta(close, 5) / delay(close, 5)"
    spec = FactorSpec("reason", "reason", "reason", expression)
    factor = compile_expression(spec, panel)(panel).iloc[20:-5]
    labels = build_fwd_returns(panels["close"], horizon=5, open_=panels["open"]).loc[factor.index]
    # 用紧阈值逼出三类原因(判定合同不变, 只收紧阈值)
    thresholds = PrescreenThresholds(min_abs_rankic=0.99, min_icir=9.9,
                                     min_coverage=0.999, max_turnover=1e-12)
    p_result = prescreen(lambda _: factor, panel.loc[factor.index], labels,
                         thresholds=thresholds)
    ics = daily_rank_ic(factor, labels)
    reasons = independent_prescreen_reasons(
        n_ic_days=len(ics),
        coverage_raw=float(factor.notna().to_numpy().mean()),
        mean_rankic_raw=float(ics.mean()),
        icir_raw=float(ics.mean()) / float(ics.std(ddof=1)),
        turnover_raw=turnover_stats(factor)["mean_daily_turnover"],
        min_abs_rankic=thresholds.min_abs_rankic, min_icir=thresholds.min_icir,
        min_coverage=thresholds.min_coverage, max_turnover=thresholds.max_turnover,
        turnover_n_top=thresholds.turnover_n_top)
    assert p_result.failures == reasons["failures"], (p_result.failures, reasons["failures"])
    assert p_result.passed == (len(reasons["failures"]) == 0)
    assert reasons["icir_valid"] is True
    # 紧阈值下换手与 |RankIC| 原因必须出现(逐字来自同一模板)
    assert any("日均单边换手=" in f for f in reasons["failures"])
    assert any(f.startswith("|RankIC|=") for f in reasons["failures"])


def test_prescreen_reason_early_exit_reconciles(panels):
    """有效截面日不足早退: 独立推导与生产 failures 逐字一致。"""
    from certalpha.independent_replay import independent_prescreen_reasons
    from certalpha.prescreen import PrescreenThresholds, daily_rank_ic, prescreen
    from certalpha.orchestrator import compile_expression
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.spec import FactorSpec
    panel = pd.concat(panels, axis=1)
    # 90 天面板 delay(close, 80) → 有效日 ≈10 <20 早退
    expression = "delay(close, 80) / close - 1"
    spec = FactorSpec("early", "early", "early", expression)
    factor = compile_expression(spec, panel)(panel).iloc[20:-5]
    labels = build_fwd_returns(panels["close"], horizon=5, open_=panels["open"]).loc[factor.index]
    p_result = prescreen(lambda _: factor, panel.loc[factor.index], labels)
    ics = daily_rank_ic(factor, labels)
    reasons = independent_prescreen_reasons(
        n_ic_days=len(ics), coverage_raw=float(factor.notna().to_numpy().mean()),
        mean_rankic_raw=float(ics.mean()) if len(ics) else 0.0,
        icir_raw=0.0, turnover_raw=0.0)
    assert p_result.failures == reasons["failures"]
    assert reasons["early_exit"] is True and reasons["icir_valid"] is False
    assert p_result.icir_valid is False and p_result.passed is False


def test_lookahead_probe_reconciles_and_catches_leak(panels):
    """独立前视检测与生产 detect_lookahead 报告字段一致; 泄漏负对照两侧都必须报警。"""
    from certalpha.lookahead import detect_lookahead
    from certalpha.orchestrator import compile_expression
    from certalpha.spec import FactorSpec
    from certalpha.independent_replay import independent_lookahead_probe
    panel = pd.concat(panels, axis=1)
    expression = "-ts_delta(close, 5) / delay(close, 5)"
    spec = FactorSpec("look", "look", "look", expression)
    p_report = detect_lookahead(lambda p: compile_expression(spec, p)(p), panel)
    i_report = independent_lookahead_probe(lambda pans: evaluate_expression(expression, pans), panels)
    for key in ("lookahead", "checked_points", "requested_points"):
        assert p_report[key] == i_report[key], key
    assert p_report["lookahead"] is False and i_report["lookahead"] is False
    assert p_report["checked_points"] == p_report["requested_points"] > 0
    assert i_report["checked_points"] == i_report["requested_points"] > 0
    assert p_report["worst_diff"] == pytest.approx(i_report["worst_diff"], abs=1e-12)
    # 负对照: shift(-3) 泄漏必须被两侧检出, 违规日清单一致
    p_leak = detect_lookahead(lambda p: p.shift(-3) - p, panels["close"])
    i_leak = independent_lookahead_probe(
        lambda pans: pans["close"].shift(-3) - pans["close"], {"close": panels["close"]})
    assert p_leak["lookahead"] is True and i_leak["lookahead"] is True
    p_dates = [v["date"] for v in p_leak["violations"]]
    i_dates = [v["date"] for v in i_leak["violations"]]
    assert p_dates == i_dates and len(p_dates) > 0
    assert p_leak["checked_points"] == i_leak["checked_points"]


def test_independent_turnover_profile_boundary_cases():
    """换手 profile 边界: 空面板/全 NaN/单日/有效股不足 n_top。"""
    from certalpha.independent_replay import independent_turnover_profile
    dates = pd.bdate_range("2021-01-04", periods=4)
    cols = [f"{i:06d}" for i in range(6)]
    empty = pd.DataFrame(index=dates[:0], columns=cols, dtype=float)
    profile = independent_turnover_profile(empty, n_top=3)
    assert profile["n_valid_days"] == 0 and profile["daily"] == []
    all_nan = pd.DataFrame(np.nan, index=dates, columns=cols)
    profile = independent_turnover_profile(all_nan, n_top=3)
    assert profile["mean_daily_turnover"] == 0.0 and profile["n_zero_days"] == 4
    one_day = pd.DataFrame([[3.0, 2.0, 1.0, np.nan, np.nan, np.nan]], index=dates[:1], columns=cols)
    profile = independent_turnover_profile(one_day, n_top=10)  # 有效股不足 n_top
    assert profile["daily"] == [0.0] and profile["n_rebalance_days"] == 0
    # 两日选股完全换一批([0,1,2] → [3,4,5]) → 单边换手 1.0
    two_day = pd.DataFrame([[3.0, 2.0, 1.0, np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan, 1.0, 2.0, 3.0]], index=dates[:2], columns=cols)
    profile = independent_turnover_profile(two_day, n_top=3)
    assert profile["daily"][1] == pytest.approx(1.0)


if __name__ == "__main__":
    # run_all 惯例: 直跑本文件 = pytest 自执行 + 末行 JSON 汇总
    # (tests/run_all.py parse_summary 只认 {"passed","total",...} JSON 或 "汇总: N / M")
    class _Counter:
        def __init__(self):
            self.passed = self.total = self.skipped = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)
            if report.when == "setup" and report.skipped:
                self.skipped += 1

    counter = _Counter()
    _rc = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                      plugins=[counter])
    import json as _json
    print(_json.dumps({
        "passed": counter.passed, "total": counter.total,
        "skipped": counter.skipped, "static_only": False,
        "status": "pass" if (_rc == 0 and counter.passed == counter.total
                             and counter.skipped == 0) else "fail"}))
    raise SystemExit(0 if _rc == 0 and counter.skipped == 0 else 1)
