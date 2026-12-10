"""Platform submission gates are strict, fail-closed and non-promotional."""
from __future__ import annotations

import math

from certalpha.submission_gate import (FAIL, INSUFFICIENT, PASS, REVIEW,
                                       evaluate_submission,
                                       render_submission_gate)


def _metrics(**overrides):
    values = {
        "sharpe": 1.5,
        "returns": 0.15,
        "turnover": 0.20,
        "self_correlation": 0.30,
        "segment_sharpes": [1.1, 1.3, 1.0, 0.8],
        "param_sharpes": {0.8: 1.2, 0.9: 1.4, 1.1: 1.3, 1.2: 1.1},
        "data_version_rank_corr": 0.85,
        "max_ic_corr": 0.30,
        "residual_ic": 0.01,
        "residual_ic_t": 2.5,
        "max_drawdown": -0.12,
        "margin": 0.001,
    }
    values.update(overrides)
    return values


def _check(report, cid):
    return next(item for item in report["checks"] if item["id"] == cid)


def test_full_pass_is_submission_eligible_only():
    report = evaluate_submission(_metrics())
    assert report["status"] == PASS
    assert report["auto_submit_allowed"] is True
    assert all(item["state"] == PASS for item in report["checks"])
    fitness = _check(report, "fitness_min")["metrics"]["value"]
    assert math.isclose(fitness, 1.5 * math.sqrt(0.15 / 0.20), rel_tol=1e-9)
    assert report["informational"]["max_drawdown"] == -0.12


def test_missing_metrics_are_insufficient_not_pass():
    report = evaluate_submission({})
    assert report["status"] == INSUFFICIENT
    assert report["auto_submit_allowed"] is False
    assert _check(report, "sharpe_min")["state"] == INSUFFICIENT


def test_fitness_formula_mismatch_is_insufficient():
    report = evaluate_submission(_metrics(fitness=0.9))
    assert _check(report, "fitness_min")["state"] == INSUFFICIENT
    assert report["auto_submit_allowed"] is False


def test_each_hard_gate_can_fail_closed():
    cases = {
        "sharpe_min": {"sharpe": 1.0},
        "fitness_min": {"fitness": 0.8, "returns": None, "turnover": None},
        "self_correlation_max": {"self_correlation": 0.7},
        "segment_stability": {"segment_sharpes": [1.0, 1.0, -1.0, -1.0]},
        "parameter_sensitivity": {"param_sharpes": {
            0.8: 0.1, 0.9: 0.1, 1.1: 1.3, 1.2: 1.1}},
        "data_version_stability": {"data_version_rank_corr": 0.6},
        "incremental_correlation": {"max_ic_corr": 0.7},
        "residual_ic_significance": {"residual_ic_t": 1.5},
    }
    for cid, override in cases.items():
        report = evaluate_submission(_metrics(**override))
        assert _check(report, cid)["state"] == FAIL, (cid, report)
        assert report["status"] == FAIL
        assert report["auto_submit_allowed"] is False


def test_correlation_review_band_blocks_auto_submission():
    report = evaluate_submission(_metrics(max_ic_corr=0.6))
    assert _check(report, "incremental_correlation")["state"] == REVIEW
    assert report["status"] == REVIEW
    assert report["auto_submit_allowed"] is False


def test_residual_ic_positive_without_significance_is_insufficient():
    report = evaluate_submission(_metrics(residual_ic_t=None))
    assert _check(report, "residual_ic_significance")["state"] == INSUFFICIENT
    assert report["status"] == INSUFFICIENT


def test_self_correlation_uses_absolute_value():
    report = evaluate_submission(_metrics(self_correlation=-0.8))
    assert _check(report, "self_correlation_max")["state"] == FAIL


def test_render_keeps_submission_boundary_visible():
    text = render_submission_gate(evaluate_submission(_metrics()))
    assert "平台提交闸门" in text
    assert "不构成实盘" in text
    assert "自动提交=True" in text
