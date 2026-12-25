"""Adversarial synthetic checks for prepared-data access and finite values."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import pku_data as data


def _seal(body):
    body = dict(body)
    body["manifest_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return body


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "prepared"
    root.mkdir()
    provenance = root / "provenance.json"
    provenance.write_text(json.dumps({"schema": "certalpha-pku-csmar-v1",
        "source_provider": "CSMAR", "raw_root": str(tmp_path / "data_csmar"),
        "retired_inputs": [], "security_scope": {"source": "CSMAR TRD_Dalyr.Markettype",
        "included_codes": [1, 4, 16, 32, 64], "unknown_or_missing": "excluded for that date"}}), encoding="utf-8")
    value = root / "sample.parquet"
    pd.DataFrame({"a": [1.0]}).to_parquet(value)
    entries = [{"rel": p.name, "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in (provenance, value)]
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(_seal({"files": entries})), encoding="utf-8")
    monkeypatch.setattr(data, "DATA", root)
    monkeypatch.setattr(data, "PROVENANCE_FILE", provenance)
    monkeypatch.setattr(data, "MANIFEST_FILE", manifest)
    monkeypatch.delenv("CERTALPHA_BATCH_DATA_MANIFEST", raising=False)
    data._VERIFIED.clear()
    yield root, value, manifest, provenance
    data._VERIFIED.clear()


def test_cached_file_still_rejects_changed_manifest(prepared):
    _, value, manifest, _ = prepared
    data.load_registered_parquet(value)
    doc = json.loads(manifest.read_text())
    doc["files"] = [e for e in doc["files"] if e["rel"] != value.name]
    doc.pop("manifest_sha256")
    manifest.write_text(json.dumps(_seal(doc)))
    with pytest.raises(RuntimeError, match="未登记"):
        data.load_registered_parquet(value)


def test_unscoped_old_dataset_cannot_be_read_as_a_share(prepared):
    _, value, _, provenance = prepared
    meta = json.loads(provenance.read_text())
    meta.pop("security_scope")
    provenance.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="全 A 市场类型"):
        data.load_registered_parquet(value)


def test_provenance_must_match_manifest(prepared):
    _, value, _, provenance = prepared
    data.load_registered_parquet(value)
    provenance.write_text(provenance.read_text() + " ")
    with pytest.raises(RuntimeError, match="来源信息"):
        data.load_registered_parquet(value)


def test_batch_manifest_must_pass_self_check(prepared, monkeypatch):
    root, value, _, _ = prepared
    batch = root / "batch.json"
    batch.write_text(json.dumps({"data_root": str(root), "files": [],
                                 "manifest_sha256": "faked"}))
    monkeypatch.setenv("CERTALPHA_BATCH_DATA_MANIFEST", str(batch))
    with pytest.raises(RuntimeError, match="自校验"):
        data.load_registered_parquet(value)
    with pytest.raises(RuntimeError, match="自校验"):
        data.batch_data_manifest_hash()


def test_coverage_and_training_mask_exclude_infinity():
    idx = pd.DatetimeIndex(["2020-01-02"])
    close = pd.DataFrame([[1.0, np.inf, 2.0]], index=idx)
    label = pd.DataFrame([[0.1, 0.2, np.inf]], index=idx)
    signal = pd.DataFrame([[np.inf, 2.0, 3.0]], index=idx)
    masks = data.build_training_mask(close, label)
    assert masks["train_valid"].iloc[0].tolist() == [True, False, False]
    assert data.coverage(signal, label).iloc[0] == pytest.approx(0.5)


def test_zero_missing_and_trade_masks_remain_separate():
    idx = pd.DatetimeIndex(["2020-01-02"])
    close = pd.DataFrame([[10.0, 20.0, 30.0, 40.0]], index=idx)
    label = pd.DataFrame([[0.0, np.nan, 0.1, 0.2]], index=idx)
    universe = pd.DataFrame([[True, True, True, False]], index=idx)
    source_trade = pd.DataFrame([[True, True, False, True]], index=idx)
    limits = pd.DataFrame([[0.0, 0.0, 0.0, 0.0]], index=idx)
    masks = data.build_training_mask(
        close, label, flag_limit_up=limits,
        universe_member=universe, is_tradable=source_trade)
    assert masks["label_valid"].iloc[0].tolist() == [True, False, True, True]
    assert masks["eval_valid"].iloc[0].tolist() == [True, False, True, False]
    assert masks["tradable"].iloc[0].tolist() == [True, True, False, False]
    assert masks["trade_valid"].iloc[0].tolist() == [True, True, False, False]


def test_limit_up_alone_cannot_certify_tradability():
    idx = pd.DatetimeIndex(["2020-01-02"])
    close = pd.DataFrame([[10.0]], index=idx)
    with pytest.raises(ValueError, match="is_tradable"):
        data.build_training_mask(close, flag_limit_up=close * 0)


def test_legacy_portfolio_filters_signal_without_future_label(monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pku_portfolio as portfolio

    idx = pd.bdate_range("2020-01-02", periods=3)
    prices = pd.DataFrame({"A": [10.0] * 3, "B": [10.0] * 3}, index=idx)
    scores = pd.DataFrame({"A": [2.0] * 3, "B": [1.0] * 3}, index=idx)
    eligibility = pd.DataFrame({"A": [False] * 3, "B": [True] * 3}, index=idx)
    no_limits = prices * 0
    result = portfolio.simulate(
        scores, prices, prices, prices * 1000, no_limits, no_limits,
        np.array([0]), "none", signal_eligibility=eligibility)
    assert result["cap_records"][0]["eligible_count"] == 1
    assert result["cap_records"][0]["selected_count"] == 1


def test_kline_rejects_override_and_reserved_period(monkeypatch, tmp_path):
    monkeypatch.setenv("PKU_KRONOS_PANEL", str(tmp_path / "other"))
    with pytest.raises(RuntimeError, match="已登记"):
        data.load_development_kline("2022-01-01")
    with pytest.raises(ValueError, match="保留区间"):
        data.load_development_kline(data.FINAL_VAL_START)


def test_execution_timing_requires_provenance_and_binding(prepared):
    _, _, manifest, provenance = prepared
    with pytest.raises(RuntimeError, match="时点未证明"):
        data.require_unlagged_market_prices()
    meta = json.loads(provenance.read_text())
    meta.update(asof_rule="after_close", market_price_lag_sessions=0,
                build_code_sha256={"synthetic": "a" * 64}, source_manifest_file_sha256="b" * 64)
    provenance.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="来源信息"):
        data.require_unlagged_market_prices()
    doc = json.loads(manifest.read_text())
    entry = next(x for x in doc["files"] if x["rel"] == "provenance.json")
    entry["sha256"] = hashlib.sha256(provenance.read_bytes()).hexdigest()
    entry["bytes"] = provenance.stat().st_size
    doc.pop("manifest_sha256")
    manifest.write_text(json.dumps(_seal(doc)))
    data.require_unlagged_market_prices()
