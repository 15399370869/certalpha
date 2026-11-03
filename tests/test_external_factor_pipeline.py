from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from certalpha.accepted_factor_library import AcceptedFactorLibrary, daily_standardize
from certalpha.csmar_exploration import CSMARExplorationEvaluator
from certalpha.dual_track import diversity_draft_gate
from certalpha.evaluation_protocol import bind_protocol
from certalpha.external_factor_registry import translate_qlib_expression
from certalpha.incremental_value import evaluate_incremental_value, freeze_incremental_contract
from certalpha.novelty_calibration import calibrate_novelty_gate


def test_qlib_translation_preserves_time_series_rank_semantics():
    result = translate_qlib_expression("Rank($close, 20)")
    assert result["status"] == "TRANSLATABLE"
    assert result["translated_expression"] == "ts_rank(close, 20)"
    assert not result["translated_expression"].startswith("rank(")


def test_unsupported_qlib_functions_are_retained_as_blocked_failures():
    result = translate_qlib_expression("Greater($open, $close)")
    assert result["status"] == "TRANSLATION_BLOCKED"
    assert any("Greater" in issue for issue in result["issues"])


def test_csmar_adapter_fails_closed_without_data(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("deliberately missing")
    monkeypatch.setattr("certalpha.csmar_exploration.build_multifield_panel", missing)
    report = CSMARExplorationEvaluator()(
        {"candidate_id": "x", "expression": "close / delay(close, 20) - 1",
         "direction": 1}, {"sha256": "h"})
    assert report["research_verdict"] == "insufficient"
    assert report["fallback_used"] is False
    assert report["execution_status"] == "data_or_protocol_error"


def test_accepted_factor_library_binds_and_verifies_daily_outputs(tmp_path):
    dates = pd.bdate_range("2018-01-02", periods=4)
    output = pd.DataFrame(np.arange(16, dtype=float).reshape(4, 4),
                          index=dates, columns=list("ABCD"))
    binding = bind_protocol(
        "pku_csmar_exploration@1.0.0", universe_id="pku_all_a",
        universe_type="point_in_time", data_source="pku_csmar",
        date_start=str(dates.min().date()), date_end=str(dates.max().date()),
        code_hash="code-v", data_hash="data-v")
    library = AcceptedFactorLibrary(tmp_path)
    card = library.register(
        factor_id="factor_v1", expression="close / delay(close, 20) - 1",
        direction=1, protocol_binding=binding, raw_output=output,
        data_version="data-v", code_version="code-v",
        acceptance_evidence={"decision_status": "accepted", "decision_id": "test-decision-1",
                             "evidence_track": "development"})
    loaded = library.load_output("factor_v1")
    assert card["date_range"] == ["2018-01-02", "2018-01-05"]
    assert loaded.shape == output.shape
    assert np.allclose(loaded.mean(axis=1), 0.0, atol=1e-6)
    with pytest.raises(FileExistsError):
        library.register(
            factor_id="factor_v1", expression="close / delay(close, 60) - 1",
            direction=1, protocol_binding=binding, raw_output=output,
            data_version="data-v", code_version="code-v",
            acceptance_evidence={"decision_status": "accepted", "decision_id": "test-decision-1",
                                 "evidence_track": "development"})
    changed_output = output.copy()
    changed_output.loc[dates[0], ["A", "D"]] = changed_output.loc[dates[0], ["D", "A"]].to_numpy()
    with pytest.raises(FileExistsError):
        library.register(
            factor_id="factor_v1", expression="close / delay(close, 20) - 1",
            direction=1, protocol_binding=binding, raw_output=changed_output,
            data_version="data-v", code_version="code-v",
            acceptance_evidence={"decision_status": "accepted", "decision_id": "test-decision-1",
                                 "evidence_track": "development"})
    with pytest.raises(ValueError):
        library.register(
            factor_id="factor_unreviewed", expression="close / delay(close, 20) - 1",
            direction=1, protocol_binding=binding, raw_output=output,
            data_version="data-v", code_version="code-v")


def test_novelty_calibration_and_dual_track_only_grant_draft_eligibility():
    gate = calibrate_novelty_gate(n_dates=40, n_stocks=60)
    assert gate["synthetic_signal_verification"]["status"] == "verified_positive_control"
    assert gate["synthetic_signal_verification"]["mean_daily_rankic"] > .2
    assert gate["selected"]["false_kill_rate"] == 0.0
    assert gate["selected"]["duplicate_pass_rate"] == 0.0
    allowed, reason = diversity_draft_gate(
        {"output": {"status": "computed", "novelty": 0.9}}, calibrated_gate=gate)
    assert allowed is True
    assert reason.endswith("confirmation_draft_only")


def test_frozen_incremental_comparison_uses_identical_folds_and_net_returns():
    dates = pd.bdate_range("2018-01-02", periods=30)
    codes = [f"S{i:02d}" for i in range(35)]
    rng = np.random.default_rng(8)
    labels = pd.DataFrame(rng.normal(size=(30, 35)), index=dates, columns=codes)
    base = pd.DataFrame(rng.normal(size=(30, 35)), index=dates, columns=codes)
    aug = base + .2 * labels
    binding = bind_protocol(
        "pku_csmar_exploration@1.0.0", universe_id="pku_all_a",
        universe_type="point_in_time", data_source="pku_csmar",
        date_start=str(dates.min().date()), date_end=str(dates.max().date()),
        code_hash="c", data_hash="d")
    contract = freeze_incremental_contract(
        protocol_binding=binding, baseline_factor_ids=["base"], candidate_id="new",
        folds=[{"fold_id": "f1", "start": "2018-01-02", "end": "2018-02-12"}],
        label_definition=binding["protocol"]["label"],
        cost_model={"version": "same"}, trading_rules={"version": "same"},
        evidence_track="development")
    br = pd.Series(rng.normal(scale=.01, size=30), index=dates)
    ar = br + .001
    result = evaluate_incremental_value(
        contract=contract, protocol_binding=binding,
        baseline_predictions={"f1": base}, augmented_predictions={"f1": aug},
        labels={"f1": labels}, baseline_net_returns={"f1": br},
        augmented_net_returns={"f1": ar})
    assert result["status"] == "computed"
    assert result["independent_evidence"] is False
    assert result["delta_mean_net_return"] > 0


def test_isolated_registry_contains_source_cards_and_license_policy():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "external_factor_registry"
    summary = json.loads((root / "import_summary.json").read_text(encoding="utf-8"))
    licenses = json.loads((root / "license_register.json").read_text(encoding="utf-8"))
    assert summary["cards"] == 336
    assert summary["translatable"] + summary["blocked"] == 336
    assert {x["spdx"] for x in licenses["records"]} == {"MIT"}
    assert licenses["policy"]["no_license"].startswith("copying")


def test_external_search_starts_are_licensed_unverified_and_rank_deduplicated():
    from pathlib import Path
    from certalpha.evaluation_protocol import content_hash
    root = Path(__file__).resolve().parents[1] / "external_factor_registry"
    catalog = json.loads((root / "search_seed_catalog.json").read_text(encoding="utf-8"))
    assert catalog["catalog_sha256"] == content_hash({
        k: v for k, v in catalog.items() if k != "catalog_sha256"})
    assert catalog["seed_count"] > 0
    assert len({x["rank_semantic_hash"] for x in catalog["seeds"]}) == catalog["seed_count"]
    assert all(x["license"] == "MIT" and x["source_status"] == "EXTERNAL_UNVERIFIED"
               and x["economic_hypothesis_status"] == "not_registered"
               for x in catalog["seeds"])
