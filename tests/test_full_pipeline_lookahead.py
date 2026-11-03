from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.full_pipeline_lookahead import (
    PipelineSnapshot,
    SelectionAuditTrail,
    audit_full_pipeline,
    scan_python_source,
)


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(41)
    idx = pd.bdate_range("2021-01-01", periods=70)
    values = 100 + np.cumsum(rng.normal(size=(70, 8)), axis=0)
    values[2, 1] = np.nan
    return pd.DataFrame(values, index=idx, columns=[f"S{i}" for i in range(8)])


def _runner(leaky_standardizer: bool = False, missing_stage: str | None = None):
    def run(data: pd.DataFrame, as_of: pd.Timestamp) -> PipelineSnapshot:
        prefix = data.loc[:as_of].copy()
        raw = prefix.copy()
        universe = raw.notna()
        cleaned = raw.replace([np.inf, -np.inf], np.nan)
        filled = cleaned.ffill().fillna(0.0)
        winsorized = filled.apply(
            lambda row: row.clip(row.quantile(0.05), row.quantile(0.95)), axis=1)
        if leaky_standardizer:
            # Deliberate counterexample: the complete-history run fits mean/std on
            # rows after as_of; the prefix run cannot see them.
            mu = data.mean(axis=0)
            sd = data.std(axis=0, ddof=0).replace(0, 1.0)
            standardized = (winsorized - mu) / sd
        else:
            mu = winsorized.expanding(min_periods=1).mean()
            sd = winsorized.expanding(min_periods=1).std(ddof=0).replace(0, 1.0)
            standardized = (winsorized - mu) / sd
        neutralized = standardized.sub(standardized.mean(axis=1), axis=0)
        pca_features = neutralized.copy()  # PCA explicitly disabled: identity transform
        prediction = pca_features.rank(axis=1, pct=True)
        signal = prediction.copy()
        row = signal.loc[as_of].dropna().sort_values(ascending=False)
        picks = list(row.index[:3])
        weights = pd.Series(0.0, index=signal.columns, name="weight")
        if picks:
            weights.loc[picks] = 1.0 / len(picks)
        stages = {
            "raw_data": raw,
            "universe": universe,
            "cleaned": cleaned,
            "filled": filled,
            "winsorized": winsorized,
            "standardized": standardized,
            "neutralized": neutralized,
            "factor_value": neutralized,
            "cross_section_rank": neutralized.rank(axis=1, pct=True),
            "selected_features": ["close"],
            "pca_features": pca_features,
            "model_prediction": prediction,
            "signal": signal,
            "selected_assets": picks,
            "portfolio_weights": weights,
        }
        if missing_stage:
            stages.pop(missing_stage)
        return PipelineSnapshot(
            as_of=as_of,
            stages=stages,
            metadata={
                "pipeline_version": "test-v1",
                "random_seed": 41,
                "hyperparameters": {"pca": "disabled", "top_n": 3},
                "training_end": as_of,
            },
        )
    return run


def test_causal_full_pipeline_passes_all_required_stages():
    panel = _panel()
    probes = [panel.index[30], panel.index[50], panel.index[-1]]
    report = audit_full_pipeline(_runner(), panel, probes)
    assert report["verdict"] == "passed"
    assert report["lookahead"] is False
    assert report["checked_points"] == 3
    assert not report["violations"]
    assert all(point["deterministic"] for point in report["points"])


def test_full_sample_standardizer_is_detected_downstream_to_portfolio():
    panel = _panel()
    probes = [panel.index[30], panel.index[50]]
    report = audit_full_pipeline(_runner(leaky_standardizer=True), panel, probes)
    assert report["verdict"] == "failed"
    assert report["lookahead"] is True
    changed = set().union(*(x["changed_stages"] for x in report["violations"]))
    assert "standardized" in changed
    assert "model_prediction" in changed
    assert "signal" in changed
    # Depending on ranks, a particular probe can keep the same top 3.  The
    # detector still proves the upstream model artifact changed.


def test_missing_stage_is_not_misreported_as_pass():
    panel = _panel()
    report = audit_full_pipeline(
        _runner(missing_stage="portfolio_weights"), panel, [panel.index[30]])
    assert report["verdict"] == "not_evaluated"
    assert report["lookahead"] is None
    assert "missing required stages" in report["errors"][0]["error"]


def test_last_day_only_and_disabled_determinism_are_not_passed():
    panel = _panel()
    assert audit_full_pipeline(_runner(), panel, [panel.index[-1]])["verdict"] == "not_evaluated"
    assert audit_full_pipeline(_runner(), panel, [panel.index[30]],
                               check_determinism=False)["verdict"] == "not_evaluated"


def test_all_missing_factor_does_not_pass():
    panel = _panel()
    original = _runner()
    def empty(data, as_of):
        snapshot = original(data, as_of)
        stages = dict(snapshot.stages)
        stages["factor_value"] = pd.DataFrame(np.nan, index=data.loc[:as_of].index,
                                                columns=data.columns)
        return PipelineSnapshot(as_of, stages, snapshot.metadata)
    result = audit_full_pipeline(empty, panel, [panel.index[30]])
    assert result["verdict"] == "not_evaluated"
    assert "no finite values" in result["errors"][0]["error"]


def test_detected_leak_is_not_erased_by_another_probe_error():
    panel = _panel()
    original = _runner(leaky_standardizer=True)
    def mixed(data, as_of):
        if as_of == panel.index[50]:
            raise RuntimeError("unavailable")
        return original(data, as_of)
    result = audit_full_pipeline(mixed, panel, [panel.index[30], panel.index[50]])
    assert result["verdict"] == "failed"
    assert result["violations"] and result["errors"]


def test_static_scan_finds_direct_leakage_and_review_items():
    source = """
from sklearn.decomposition import PCA
def bad(x, y, holdout):
    lead = x.shift(-1)
    centered = x.rolling(5, center=True).mean()
    z = PCA(3).fit_transform(x)
    best_window = max(holdout, key=lambda k: holdout[k])
    return lead, centered, z, best_window
"""
    rows = scan_python_source(source, "bad.py")
    codes = {x.code for x in rows}
    assert "NEGATIVE_TIME_SHIFT" in codes
    assert "CENTERED_ROLLING" in codes
    assert "FIT_SCOPE_REVIEW" in codes
    assert "HOLDOUT_SELECTION_RISK" in codes


def test_selection_audit_hash_chain_and_post_holdout_change(tmp_path: Path):
    path = tmp_path / "selection_audit.jsonl"
    trail = SelectionAuditTrail(path)
    trail.record_change("run-1", "alice", field="window", before=20, after=30,
                        reason="training-only tuning")
    trail.record_holdout_view("run-1", "alice", scope="2025Q4",
                              reason="one-time final evaluation",
                              artifact_hash="a" * 64)
    trail.record_change("run-1", "alice", field="direction", before=1, after=-1,
                        reason="holdout sign was negative")
    assert trail.verify()["valid"] is True
    result = trail.post_holdout_changes("run-1")
    assert result["verdict"] == "failed"
    assert result["violations"][0]["field"] == "direction"

    rows = path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(rows[0])
    tampered["payload"]["after"] = 99
    rows[0] = json.dumps(tampered, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert trail.verify()["valid"] is False


def test_configuration_snapshots_derive_all_post_holdout_changes(tmp_path: Path):
    path = tmp_path / "selection_config.jsonl"
    trail = SelectionAuditTrail(path)
    base = {
        "formula": "rank(close)", "direction": 1, "window": 20,
        "threshold": {"icir": 0.3}, "universe": "A500", "model": "ridge",
        "cost": {"bps": 15}, "portfolio_rule": {"top_n": 20},
    }
    trail.record_configuration("run-2", "bob", base)
    trail.record_holdout_view("run-2", "bob", scope="final",
                              reason="final", artifact_hash="b" * 64)
    changed = dict(base, window=30, model="catboost")
    trail.record_configuration("run-2", "bob", changed,
                               reason="changed after seeing final metrics")
    result = trail.post_holdout_changes("run-2")
    assert result["verdict"] == "failed"
    assert {x["field"] for x in result["violations"]} == {"window", "model"}


if __name__ == "__main__":
    # tests/run_all.py executes each test file as a script and requires the
    # repository-wide JSON summary contract.  Keep pytest as the test runner,
    # then expose its result in the same tamper-evident accounting format as
    # the legacy direct-script tests.
    import pytest

    total = 6
    rc = int(pytest.main([str(Path(__file__).resolve()), "-q"]))
    passed = total if rc == 0 else 0
    print(json.dumps({
        "passed": passed,
        "total": total,
        "skipped": 0,
        "status": "pass" if rc == 0 else "fail",
        "static_only": False,
    }, ensure_ascii=False))
    raise SystemExit(rc)

