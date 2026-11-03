from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from certalpha.fullcheck import walk_forward_ic
from certalpha.statistical_validation import InferencePolicy, hac_mean, apply_statistical_gates
from certalpha.confirmation_evidence import temporal_tables, validate_search_population
from certalpha.full_pipeline_lookahead import _frame_hash, audit_full_pipeline
from certalpha.formula_confirmation_replay import make_formula_runner
from certalpha.spec import FactorSpec
from test_portfolio_execution_layer import _panel


def replay_fixture():
    _, panel = _panel(85)
    dates = [str(d) for d in panel.index]
    def table(values):
        return {"index": dates, "columns": panel.columns.tolist(), "data": values}
    evidence = {"panel_sha256": _frame_hash(panel), "temporal": {
        "input_available_at": table([[str(d + pd.Timedelta(hours=15))] * panel.shape[1] for d in panel.index]),
        "input_version_ids": table([["synthetic-fixture-v1"] * panel.shape[1] for _ in panel.index]),
        "decision_times": {str(d): str(d + pd.Timedelta(hours=16)) for d in panel.index}}}
    cfg = SimpleNamespace(winsorize=True, winsorize_lower=.01, winsorize_upper=.99,
                          neutralize_amount=False, seed=42)
    spec = FactorSpec(factor_id="test", hypothesis="synthetic", economic_rationale="test only",
                      expression="rank(close)", params={"direction": -1})
    return panel, evidence, cfg, spec


@pytest.mark.parametrize('neutralize', [False, True])
def test_actual_formula_execution_replays_targets_orders_and_negative_direction(neutralize):
    panel, evidence, cfg, spec = replay_fixture()
    cfg.neutralize_amount = neutralize
    runner = make_formula_runner(spec, cfg, panel, evidence, corporate_actions=[])
    day = panel.index[65]
    snap = runner(panel, day)
    assert np.allclose(snap.stages["signal"], -snap.stages["factor_value"], equal_nan=True)
    assert snap.stages["orders"] and snap.stages["portfolio_weights"]
    report = audit_full_pipeline(runner, panel, probe_dates=[day],
                                require_temporal_contract=True, check_future_perturbation=True)
    assert report["verdict"] == "passed", report["errors"]
    assert report["end_to_end_no_lookahead_certified"] is False


def test_future_reading_transform_is_detected():
    panel, evidence, cfg, spec = replay_fixture()
    good = make_formula_runner(spec, cfg, panel, evidence, corporate_actions=[])
    from certalpha.full_pipeline_lookahead import PipelineSnapshot
    def leaky(data, as_of):
        out = good(data, as_of)
        stages = dict(out.stages)
        stages["signal"] = stages["signal"] + float(data["close"].iloc[-1].mean())
        return PipelineSnapshot(as_of, stages, out.metadata)
    out = audit_full_pipeline(leaky, panel, probe_dates=[panel.index[65]], check_future_perturbation=True)
    assert out["verdict"] == "failed"


def test_temporal_missing_late_and_changed_panel_block():
    panel, evidence, _, _ = replay_fixture()
    changed = deepcopy(evidence)
    changed["temporal"]["input_available_at"]["data"][0][0] = str(panel.index[-1])
    with pytest.raises(ValueError): temporal_tables(changed, panel)
    changed = deepcopy(evidence)
    changed["temporal"]["input_version_ids"]["data"][0][0] = ""
    with pytest.raises(ValueError): temporal_tables(changed, panel)
    with pytest.raises(ValueError): temporal_tables(evidence, panel.iloc[:-1])


def test_segment_hac_preserves_empty_segments_and_never_uses_99(monkeypatch):
    import certalpha.fullcheck as module
    rng = np.random.default_rng(42)
    x = np.convolve(rng.normal(size=420), np.ones(20)/20, "valid")
    frame = pd.DataFrame(index=pd.bdate_range("2020-01-01", periods=len(x)))
    monkeypatch.setattr(module, "daily_rank_ic", lambda *a, **k: pd.Series(x, index=frame.index))
    out = walk_forward_ic(frame, frame, horizon=20)
    assert out.status == "computed"
    assert all(s["hac_lag"] >= 19 for s in out.segment_statistics)
    x[:81] = np.nan
    assert walk_forward_ic(frame, frame, horizon=20).worst_seg_z is None
    x[:] = .2
    assert walk_forward_ic(frame, frame).worst_seg_z is None


def test_unbound_statistics_never_release_and_bound_negative_fails():
    report = {"policy": {"alpha": .05}, "ic": {"status": "pass"}, "net_return": {"status": "fail"},
        "bonferroni": {"status": "computed", "p_adjusted": .001},
        "dsr": {"status": "computed", "probability": .99},
        "pbo": {"status": "computed", "pbo": .1},
        "reality_check": {"status": "computed", "p_value": .001}}
    fc = {"gates": {}, "dsr": {}, "pbo": None}
    assert apply_statistical_gates(fc, report, {"status": "insufficient"})["suggest_verdict"] == "inconclusive"
    assert apply_statistical_gates(fc, report, {"status": "pass"})["suggest_verdict"] == "rejected"


def test_population_does_not_drop_failed_attempt():
    from certalpha.evaluation_protocol import content_hash
    roster = {"candidate_ids": ["good", "failed"]}
    roster["sha256"] = content_hash(roster)
    campaign = {"roster": roster, "records": {"good": {"direction": 1}}, "registration_events": []}
    with pytest.raises(ValueError): validate_search_population(campaign)


def test_current_record_cannot_be_replaced_with_other_ic_or_journal():
    from certalpha.portfolio_execution import run_portfolio_execution
    from certalpha.statistical_validation import bind_current_trial
    s, p = _panel(65)
    journal = run_portfolio_execution(s, p, corporate_actions=[])['trade_journal']
    ic = pd.Series(np.linspace(-.1, .1, len(p)), index=p.index)
    rec = {'ic_dates': p.index.strftime('%Y-%m-%d').tolist(),
           'direction': -1, 'ic_series': ic.tolist(), 'journal': journal}
    campaign = {'records': {'x': rec}}
    args = dict(target='x', ic_series=ic, direction=-1, journal=journal)
    assert bind_current_trial(campaign, **args)['status'] == 'pass'
    assert bind_current_trial(campaign, **{**args, 'direction': 1})['status'] == 'insufficient'
    rec['ic_series'][0] += .01
    assert bind_current_trial(campaign, **args)['status'] == 'insufficient'
    rec['ic_series'] = ic.tolist()
    bad = deepcopy(journal)
    bad['daily'][0]['net_return'] += .5
    assert bind_current_trial(campaign, **{**args, 'journal': bad})['status'] == 'insufficient'
