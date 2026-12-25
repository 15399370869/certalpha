import numpy as np
import pandas as pd
import pytest

from certalpha.panel_loader import build_fwd_returns, restrict_forward_returns
from certalpha.prescreen import PrescreenResult, prescreen_evidence_state
from certalpha.full_pipeline_lookahead import _numeric_compare
from certalpha.factor_verdict import CheckResult, compose_verdict, _combine
from certalpha.evaluation_protocol import (bind_protocol, default_protocol_ref,
    prescreen_thresholds_from_binding, ProtocolRegistryError)


def test_label_cannot_cross_evaluation_end():
    dates = pd.bdate_range("2021-01-01", periods=15)
    close = pd.DataFrame({"s": np.arange(1., 16.)}, index=dates)
    fwd = build_fwd_returns(close, 5, open_=close, timing="next_open")
    restricted = restrict_forward_returns(fwd, dates[:10], 5)
    assert restricted.iloc[:5].notna().all().all()
    assert restricted.iloc[5:].isna().all().all()
    close.iloc[10:] = 10000
    altered = restrict_forward_returns(build_fwd_returns(close, 5, open_=close), dates[:10], 5)
    pd.testing.assert_frame_equal(restricted, altered)
    with pytest.raises(ValueError, match="contiguous"):
        restrict_forward_returns(fwd, dates[[0, 2, 3]], 5)


def test_prescreen_has_three_states():
    assert prescreen_evidence_state(PrescreenResult()) == "insufficient"
    assert prescreen_evidence_state(PrescreenResult(icir_valid=True, passed=False)) == "fail"
    assert prescreen_evidence_state(PrescreenResult(icir_valid=True, passed=True)) == "pass"


def test_comparison_uses_per_cell_tolerance():
    result = _numeric_compare(np.array([1e20, 0.0]), np.array([1e20, 1.0]))
    assert not result["equal"]
    assert result["mismatch_count"] == 1


def test_unknown_state_or_unjustified_exemption_cannot_be_pass():
    assert _combine(["pass", "unknown"]) == "insufficient"
    assert _combine(["fail", "unknown"]) == "fail"
    assert compose_verdict([CheckResult("x", "unknown")])["verdict"] == "insufficient"
    result = compose_verdict([CheckResult("a", "pass"),
                              CheckResult("b", "pass", applicable=False)])
    assert result["verdict"] == "insufficient"
    assert result["invalid_exemptions"] == ["b"]


def test_prescreen_configuration_comes_from_binding():
    binding = bind_protocol(default_protocol_ref("prescreen"), universe_id="demo",
                            universe_type="synthetic", data_source="demo",
                            date_start="2020-01-01", date_end="2020-12-31")
    th = prescreen_thresholds_from_binding(binding)
    assert th.min_coverage == binding["protocol"]["thresholds"]["min_coverage"]
    assert th.turnover_n_top == binding["protocol"]["top_k"]["value"]
    binding["protocol"]["thresholds"]["min_coverage"] = 0
    with pytest.raises(ProtocolRegistryError):
        prescreen_thresholds_from_binding(binding)
