from types import SimpleNamespace

import numpy as np
import pandas as pd

from certalpha.factor_postprocess import postprocess_factor, replay_postprocessed_factor


def fixture():
    rng = np.random.default_rng(43)
    dates = pd.bdate_range("2021-01-01", periods=65)
    close = pd.DataFrame(rng.lognormal(size=(65, 15)), index=dates)
    amount = pd.DataFrame(rng.lognormal(17, 2, size=(65, 15)), index=dates)
    panel = pd.concat({"close": close, "amount": amount}, axis=1)
    cfg = SimpleNamespace(winsorize=True, neutralize_amount=True,
                          winsorize_lower=.01, winsorize_upper=.99, seed=42)
    return panel, cfg


def test_same_production_transform_passes_and_outputs_match():
    panel, cfg = fixture()
    fn = lambda p: p["close"].pct_change(fill_method=None)
    expected, _, _ = postprocess_factor(fn(panel), panel, cfg)
    actual, diagnostics, report = replay_postprocessed_factor(fn, panel, cfg, [30, 45])
    pd.testing.assert_frame_equal(actual, expected)
    assert report["verdict"] == "passed"
    assert all(point["future_perturb_equal"] is True for point in report["points"])
    assert {"winsorize", "neutralize"} <= set(diagnostics)
    assert report["model_training_verified"] is False


def test_full_sample_postprocessing_is_caught(monkeypatch):
    from certalpha import neutralize
    panel, cfg = fixture()
    monkeypatch.setattr(neutralize, "winsorize", lambda f, *args: f - f.mean(axis=0))
    _, _, report = replay_postprocessed_factor(lambda p: p["close"], panel, cfg, [30, 45])
    assert report["verdict"] == "failed"
    assert not report["points"][0]["comparisons"]["winsorized"]["equal"]


def test_probe_compares_entire_common_prefix_not_only_last_row():
    panel, cfg = fixture()
    def corrupt_history(p):
        f = p["close"].copy()
        f.iloc[0, 0] += len(p)
        return f
    _, _, report = replay_postprocessed_factor(corrupt_history, panel, cfg, [30])
    assert report["verdict"] == "failed"


def test_future_perturbation_detects_full_sample_dependency():
    panel, cfg = fixture()
    def future_dependent(p):
        return p["close"] / p["close"].iloc[-1]
    _, _, report = replay_postprocessed_factor(future_dependent, panel, cfg, [30, 45])
    assert report["verdict"] == "failed"
    assert any(point["future_perturb_equal"] is False for point in report["points"])


def test_missing_amount_and_empty_output_cannot_pass():
    panel, cfg = fixture()
    _, _, missing = replay_postprocessed_factor(lambda p: p, panel["close"], cfg, [30])
    assert missing["verdict"] == "not_evaluated"
    _, _, empty = replay_postprocessed_factor(lambda p: p["close"] * np.nan, panel, cfg, [30])
    assert empty["verdict"] == "not_evaluated"


def test_orchestrator_uses_postprocessed_replay_and_rejects_leak(tmp_path, monkeypatch):
    from certalpha.orchestrator import Orchestrator, OrchestratorConfig
    from certalpha.spec import FactorSpec
    from certalpha import neutralize
    panel, _ = fixture()
    cfg = OrchestratorConfig(workdir=str(tmp_path), use_global_trial_ledger=False,
                             winsorize=True, neutralize_amount=True)
    spec = FactorSpec(factor_id="postprocess-leak", hypothesis="test reversal",
                      economic_rationale="temporary liquidity pressure", expression="close/delay(close,5)-1")
    monkeypatch.setattr(neutralize, "winsorize", lambda f, *args: f - f.mean(axis=0))
    result = Orchestrator(cfg).process(spec, panel, panel["close"].shift(-5) / panel["close"] - 1,
                                      lookahead_probe_dates=[30, 45])
    assert result["status"] == "rejected"
    assert result["stages"]["final_factor_lookahead"]["verdict"] == "failed"
    assert "prescreen" not in result["stages"]
