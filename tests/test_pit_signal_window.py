"""Regression cases for the workspace's point-in-time factor evaluation."""
import numpy as np
import pandas as pd
import pytest

from certalpha.lookahead import detect_lookahead
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec


def panel_fixture(n=60):
    days = pd.bdate_range("2023-01-03", periods=n)
    rng = np.random.default_rng(7)
    close = pd.DataFrame(rng.uniform(10, 20, (n, 50)), index=days)
    members = close.notna()
    members.iloc[:40, 22:] = False
    members.iloc[40:, :22] = False
    return pd.concat({"close": close, "universe_member": members}, axis=1)


def formula(panel, expr):
    return compile_expression(FactorSpec("test", "test", "test", expr), panel)


def test_rank_uses_members_at_each_operator_and_retains_pre_entry_prices():
    panel = panel_fixture()
    close, member = panel["close"], panel["universe_member"]
    fn = formula(panel, "rank(delay(close,5)/close)")
    expected = (close.shift(5) / close).where(member).rank(axis=1)
    pd.testing.assert_frame_equal(fn(panel), expected)
    assert expected.iloc[40, 22:].notna().all()
    prefix = panel.iloc[:40].loc[:, (slice(None), list(range(22)))]
    pd.testing.assert_frame_equal(fn(prefix), expected.iloc[:40, :22])
    nested = formula(panel, "ts_mean(rank(close),3) + rank(close)")
    ranks = close.where(member).rank(axis=1)
    pd.testing.assert_frame_equal(nested(panel), ranks.rolling(3).mean() + ranks)
    assert not detect_lookahead(fn, panel)["lookahead"]


def test_window_counts_current_members_and_never_restarts_warmup():
    from certalpha.factor_window import signal_window
    from certalpha.prescreen import prescreen, daily_rank_ic
    panel = panel_fixture()
    fn = formula(panel, "delay(close,5)/close")
    mask = panel["universe_member"]
    scores, meta = signal_window(fn(panel), panel, mask)
    expected = (panel["close"].shift(5) / panel["close"]).where(mask).iloc[5:]
    pd.testing.assert_frame_equal(scores, expected)
    assert meta["warmup_days"] == 5
    assert meta["members_min"] == 22 and meta["members_max"] == 28
    labels = panel["close"].pct_change(5).shift(-5).loc[scores.index]
    pr = prescreen(lambda p: scores, panel.loc[scores.index], labels,
                   universe_mask=mask, info_metrics=False)
    assert pr.coverage == 1 and pr.icir_valid
    assert pr.mean_rankic == round(daily_rank_ic(scores, labels).mean(), 5)
    assert len(daily_rank_ic(scores, labels).dropna()) == 50


def test_unknown_member_is_not_an_eligible_stock():
    from certalpha.factor_window import signal_window
    panel = panel_fixture()
    mask = panel["universe_member"].astype(float)
    mask.iloc[8, 0] = np.nan
    with pytest.raises(ValueError, match="股票池"):
        signal_window(panel["close"], panel, mask)


def test_no_universe_keeps_original_ranks():
    close = panel_fixture()["close"]
    pd.testing.assert_frame_equal(formula(close, "rank(close)")(close), close.rank(axis=1))


def test_legacy_signal_is_replayable_but_new_windows_are_bound_to_history():
    from scripts.backfill_style_attribution import archived_signal
    from scripts._ws_run_factor import _prescreen_window
    panel = panel_fixture()
    spec = FactorSpec("test", "test", "test", "rank(delay(close,5)/close)")
    data = {}
    p, _, new, _ = _prescreen_window(
        panel, panel["close"], compile_expression(spec, panel)(panel),
        panel["universe_member"], metadata=data)
    original = dict(date_start=str(p.index[0])[:10], date_end=str(p.index[-1])[:10])
    old = archived_signal(spec, panel, original, {})
    pd.testing.assert_frame_equal(old, (p["close"].shift(5) / p["close"]).rank(axis=1))
    assert old.iloc[:5].isna().all().all() and new.iloc[0].count() == 22
    pd.testing.assert_frame_equal(archived_signal(spec, panel, original, data), new)
    data["signal_window"]["warmup_days"] += 1
    with pytest.raises(ValueError, match="预热"):
        archived_signal(spec, panel, original, data)
    data["signal_window"]["version"] = "unrecognized"
    with pytest.raises(ValueError, match="未知"):
        archived_signal(spec, panel, original, data)


def test_confirm_prefix_uses_warmup_but_cannot_trade_during_it():
    from test_strict_confirmation_gaps import replay_fixture
    from certalpha.formula_confirmation_replay import make_formula_runner
    from certalpha.full_pipeline_lookahead import audit_full_pipeline
    panel, evidence, cfg, spec = replay_fixture()
    spec.expression = "rank(delay(close,5)/close)"
    cfg.factor_evaluation_start = str(panel.index[5])[:10]
    runner = make_formula_runner(spec, cfg, panel, evidence, corporate_actions=[])
    day = panel.index[55]
    snap = runner(panel, day)
    assert snap.stages["signal"].iloc[5].notna().any()
    assert min(pd.Timestamp(o["signal_date"]) for o in snap.stages["portfolio_weights"]) == panel.index[5]
    audit = audit_full_pipeline(runner, panel, probe_dates=[day],
                                require_temporal_contract=True, check_future_perturbation=True)
    assert audit["verdict"] == "passed", audit["errors"]


def test_pre_release_industry_cannot_be_used(tmp_path):
    from certalpha.comparison_style_horizon import exposures
    with pytest.raises(ValueError, match="事后回填"):
        exposures(pd.bdate_range("2021-07-30", periods=2), ["000001"], tmp_path)


def test_external_roster_controls_nested_rank_and_cannot_readd_members():
    from certalpha.factor_window import with_membership
    panel = panel_fixture()
    mask = panel["close"].notna()
    mask.iloc[:, 0] = False
    restricted = with_membership(panel, mask)
    expected = panel["close"].where(mask & panel["universe_member"]).rank(axis=1)
    pd.testing.assert_frame_equal(formula(panel, "rank(close)")(restricted), expected)
    assert panel["universe_member"].iloc[0, 0]
    external = with_membership(panel[["close"]], mask)
    pd.testing.assert_frame_equal(formula(panel, "rank(close)")(external),
                                  panel["close"].where(mask).rank(axis=1))


def test_version_separates_development_trials_without_rekeying_holdout():
    from certalpha.orchestrator import OrchestratorConfig, protocol_hash
    from certalpha.factor_window import SIGNAL_VERSION
    cfg = OrchestratorConfig(evaluation_protocol_hash="a"*64)
    old = protocol_hash(cfg)
    cfg.signal_version = SIGNAL_VERSION
    assert protocol_hash(cfg) != old
    cfg.holdout_start = "2024-01-01"
    assert protocol_hash(cfg) == old


def test_sensitivity_uses_history_for_features_and_only_scored_dates_for_costs():
    from certalpha.spec_grid_report import spec_grid_report
    panel = panel_fixture()
    spec = FactorSpec("test", "test", "test", "rank(delay(close,5)/close)")
    labels = panel["close"].pct_change(5).shift(-5).iloc[5:]
    report = spec_grid_report(spec, panel, labels, cost_matrix=labels*0 + .001,
                              gross_forward_returns=labels)
    assert report.base["n_days"] == 50


def test_inference_and_paired_panel_use_identical_daily_ic(tmp_path):
    from certalpha.paired_evidence import save_panel
    from certalpha.prescreen import prescreen_with_ic
    from certalpha.statistical_validation import InferencePolicy, statistical_report
    from scripts._ws_run_factor import _prescreen_window
    panel = panel_fixture(90)
    mask = panel["universe_member"]
    labels = panel["close"].pct_change(5).shift(-5)
    p, y, f, m = _prescreen_window(panel, labels, formula(panel, "delay(close,5)/close")(panel), mask)
    pr, ic = prescreen_with_ic(lambda _: f, p, y, universe_mask=m, info_metrics=False)
    evidence = save_panel(tmp_path, f, y, m, calendar_ic=ic)
    report = statistical_report(ic, direction=-1, policy=InferencePolicy(horizon=5), journal=None)
    assert evidence["dates"] == report["ic"]["n"] == 80
    assert pr.mean_rankic == round(report["ic"]["raw_mean"], 5)


def test_full_liquidity_history_reaches_each_style_leg(monkeypatch):
    from test_portfolio_execution_layer import _panel
    from certalpha import style_attribution as style
    from certalpha.portfolio_execution import run_portfolio_execution
    scores, panel = _panel(n_days=40, n_stocks=12)
    history, trade = panel.iloc[:20], panel.iloc[20:]
    scores = scores.loc[trade.index]
    group, size = scores.astype(str), scores.copy()
    group.iloc[:] = np.array(["A", "B", "C"] * 4)
    size.iloc[:] = np.log1p(np.arange(12)**2)
    monkeypatch.setattr(style, "exposures", lambda *args: (size, group, {}))
    original = run_portfolio_execution(scores, trade, corporate_actions=[], history_panel=history)
    journal = original["trade_journal"]
    assert journal["identity"]["liquidity_history_hash"]
    assert journal["daily"][0]["fill_count"] > 0
    assert journal["daily"][0]["date"] == str(trade.index[1])[:10]
    result = style.for_run(scores, trade, [], None, original, "csmar", history_panel=history)
    assert result["status"] == "computed", result
    mismatch = style.for_run(scores, trade, [], None, original, "csmar")
    assert mismatch["status"] == "unavailable" and "流动性预热" in mismatch["reason"]


def test_suspended_future_constituent_does_not_block_current_members():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution, PortfolioExecutionError
    scores, panel = _panel(n_days=36)
    code = "000012"
    panel.loc[panel.index[:30], ("universe_member", code)] = False
    history = panel.iloc[:5].copy()
    date = history.index[0]
    history.at[date, ("has_market_row", code)] = False
    history.at[date, ("is_suspended", code)] = True
    for field in ("close", "volume", "amount", "adjustment_factor"):
        history.at[date, (field, code)] = np.nan
    trade = panel.iloc[5:].copy()
    original = run_portfolio_execution(scores.iloc[5:], trade, corporate_actions=[], history_panel=history)
    assert original["status"] == "COMPUTED"
    assert pd.isna(history.at[date, ("close", code)])
    trade.at[trade.index[0], ("universe_member", code)] = True
    with pytest.raises(PortfolioExecutionError, match="停牌缺口"):
        run_portfolio_execution(scores.iloc[5:], trade, corporate_actions=[], history_panel=history)
    history.at[date, ("is_suspended", code)] = False
    with pytest.raises(PortfolioExecutionError, match="预热历史"):
        run_portfolio_execution(scores.iloc[5:], trade, corporate_actions=[], history_panel=history)
