"""Offline storage contracts. All writes go into the test workspace."""
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from certalpha import csmar_loader as loader, research_cache, strategy_agent
from certalpha import multifactor_diagnostics as diag
from certalpha.evidence_archive import pack_evidence, read_evidence
from certalpha.score_store import write_scores, read_scores
from test_multifactor_p1 import market, request


def test_evidence_independent_and_exact(tmp_path):
    src = tmp_path / "src"
    folder = src / "000001"
    folder.mkdir(parents=True)
    raw = b'{ "a": 33 }\r\n' * 1000
    for filename in ("bars.json", "response.json", "field_provenance.json"):
        (folder / filename).write_bytes(raw)
    (folder / "accounts.sqlite3").write_bytes(b"not evidence")
    out = tmp_path / "archive"
    summary = pack_evidence(src, out)
    assert summary["verified"] == summary["files"] == 3
    assert summary["packed"] < len(raw)
    with sqlite3.connect(out / "index.sqlite3") as db:
        assert db.execute("select count(*) from blocks").fetchone()[0] == 1
    assert read_evidence(out, "000001/bars.json", hashlib.sha256(raw).hexdigest()) == raw
    assert (folder / "response.json").read_bytes() == raw
    with pytest.raises(ValueError):
        pack_evidence(src, out)
    with pytest.raises(ValueError):
        read_evidence(out, "000001/bars.json", "0" * 64)
    with pytest.raises(KeyError):
        read_evidence(out, "000001/accounts.sqlite3")
    (out / "evidence.zst").write_bytes(b"")
    with pytest.raises(ValueError):
        read_evidence(out, "000001/field_provenance.json")


def test_scores_roundtrip_new_and_legacy(tmp_path):
    dates = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=300).values, name="date")
    cols = pd.Index(["000001", "600519"], name="code")
    scores = {k: pd.DataFrame(float(i), index=dates, columns=cols)
              for i, k in enumerate(["manual", "equal", "rolling", "shrink"])}
    scores["rolling"].iloc[1, 1] = np.nan
    expected = pd.concat(scores, axis=1)
    for legacy in (False, True):
        path = tmp_path / f"{legacy}.parquet"
        if legacy:
            expected.to_parquet(path)
        else:
            write_scores(path, scores)
        pd.testing.assert_frame_equal(read_scores(path), expected, check_exact=True)
        for k in scores:
            pd.testing.assert_frame_equal(read_scores(path, k), scores[k], check_exact=True)
        with pytest.raises(KeyError):
            read_scores(path, "missing")
    with pytest.raises(ValueError):
        write_scores(tmp_path / "bad", {**scores, "new": scores["manual"].iloc[::-1]})


def test_trd_filter_and_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "CSMAR_DIR", tmp_path)
    folder = tmp_path / "TRD_Dalyr"
    folder.mkdir()
    pd.DataFrame(dict(Stkcd=["000001.SZ","000001.SZ","600519"],
                      Trddt=["2020-01-01","2020-01-02","2020-01-02"],
                      Markettype=[4,4,1], Dsmvtll=[1,2,3], unused=[1,1,1])).to_parquet(
                          folder / "2020_p000.parquet", index=False)
    got = loader.read_market("2020-01-02", "2020-01-02", ["Dsmvtll"], ["000001"])
    assert set(got) == {"Stkcd","Trddt","Markettype","Dsmvtll"}
    assert list(got.Dsmvtll) == [2]
    with pytest.raises(ValueError, match="no partitions"):
        loader.read_market("2021-01-01", "2021-02-01")


def test_single_stock_observation_projects_only_requested_code(tmp_path, monkeypatch):
    index = pd.bdate_range("2025-01-01", periods=30)
    columns = pd.MultiIndex.from_product([["close", "available_at", "has_market_row", "is_suspended", "unused"],
                                          ["600519", "000001"]])
    full = pd.DataFrame(1., index=index, columns=columns)
    path = tmp_path / "market.parquet"
    full.to_parquet(path)
    doc = tmp_path / "manifest.json"
    doc.write_text(json.dumps(dict(schema="strategy-market-bundle/v1", source="test", data_version="test",
                                   price_basis="raw", panel=dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))))
    monkeypatch.setenv("CERTALPHA_AGENT_DATA_BUNDLE", str(doc))
    projected, evidence = strategy_agent.load_market_bundle(["000001"])
    assert projected.shape == (30, 4)
    assert set(projected.columns.get_level_values(1)) == {"000001"}
    assert "unused" not in projected
    assert evidence["panel_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="指纹"):
        strategy_agent.load_market_bundle(["000001"])


def test_cache_result_revision_and_ablation(tmp_path, monkeypatch):
    pit = market(36)
    monkeypatch.setattr(diag, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(diag, "get_panel", lambda **kw: pit)
    monkeypatch.setattr(diag, "FACTORS", research_cache.FrameCache(2**20))
    payload = request()
    payload["factors"].append(dict(expression="amount", weight=1))
    first = diag.calculate(payload, use_cache=True)
    path = diag.cache_path(first["cache_key"])
    body = json.loads(path.read_bytes())
    body["result"]["window"]["end"] = "1900-01-01"
    path.write_text(json.dumps(body), encoding="utf8")
    assert not diag.calculate(payload, use_cache=True)["cache_hit"]
    payload["factors"][0]["weight"] = .7
    changed = diag.calculate(payload, use_cache=True)
    assert changed["cache_usage"]["factor_hits"] == 2
    assert changed["cache_key"] != first["cache_key"]
    payload["factors"].pop()
    assert diag.calculate(payload, use_cache=True)["cache_usage"]["factor_hits"] == 1
    pit.data.iloc[0, 0] += .1
    assert diag.calculate(payload, use_cache=True)["cache_usage"]["factor_hits"] == 0


def test_panel_cache_preflight_and_input_change(tmp_path, monkeypatch):
    from certalpha import pit_data
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return market(36)
    load.__module__ = pit_data.__name__
    monkeypatch.setattr(pit_data, "get_panel", load)
    monkeypatch.setattr(diag, "get_panel", load)
    monkeypatch.setattr(diag, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(research_cache, "PANELS", research_cache.FrameCache(2**20))
    path = tmp_path / "source"
    path.write_bytes(b"first")
    monkeypatch.setattr(research_cache, "source_key", lambda q: hashlib.sha256(path.read_bytes()).hexdigest())
    p = request()
    first = diag.calculate(p, use_cache=True)
    assert diag.calculate(p, use_cache=True)["cache_hit"]
    assert diag.calculate(dict(p,top_n=6), use_cache=True)["cache_usage"]["panel"] == "hit"
    assert len(calls) == 1
    path.write_bytes(b"other")
    assert diag.calculate(p, use_cache=True)["cache_key"] != first["cache_key"]
    assert len(calls) == 2
    it = iter(["third","fourth"])
    monkeypatch.setattr(research_cache, "source_key", lambda q: next(it))
    with pytest.raises(ValueError, match="数据版本"):
        diag.calculate(p, use_cache=True)

def test_unrequested_financial_conflict_remains_blocking(tmp_path, monkeypatch):
    from certalpha.financial_temporal_guard import FinancialTemporalError
    monkeypatch.setattr(loader, "CSMAR_DIR", tmp_path)
    base = pd.DataFrame(dict(Stkcd=["000001"]*2, Typrep=["A"]*2, Accper=["2023-12-31"]*2,
                             DeclareDate=["2024-03-30"]*2, IfCorrect=[0, 0]))
    tables = {
        "FS_Combas": base.iloc[:1].assign(A001000000=100., A002000000=40.),
        "FS_Comins": base.assign(B001100000=[55., 56.]),
        "FS_Comscfd": base.iloc[:1].assign(C001000000=10.),
        "FIN_PreDisclosure": base.iloc[:1].assign(Actudt="2024-03-30"),
    }
    for name, table in tables.items():
        (tmp_path / name).mkdir()
        table.to_parquet(tmp_path / name / "2023_p000.parquet", index=False)
    query = dict(dates=pd.to_datetime(["2024-04-01"]), codes=["000001"], fields={"debt_ratio"})
    with pytest.raises(FinancialTemporalError, match="CONFLICTING_VALUES"):
        loader.load_finance_panels_b(**query)
    frames, meta = loader.load_finance_panels_b(**query, quarantine_invalid=True)
    assert list(frames) == ["debt_ratio"] and frames["debt_ratio"].isna().all().all()
    assert meta["blocked_financial_versions"][0]["field"] == "revenue"
    tables["FS_Comins"].iloc[:1].to_parquet(tmp_path / "FS_Comins" / "2023_p000.parquet", index=False)
    frames, _ = loader.load_finance_panels_b(**query)
    assert frames["debt_ratio"].iat[0,0] == pytest.approx(.4)


def test_synthetic_single_factor_binds_real_prices(tmp_path):
    from certalpha.multifactor_synth import FactorValueCache, compute_single_factor
    pit = market(36)
    day = str(pit.data.index[-1].date())
    cache = FactorValueCache(tmp_path)
    first = compute_single_factor(cache, pit.data, "x", "close", 1, day)
    pit.data.loc[pit.data.index[-1], ("close","000001")] = 1234.
    revised = compute_single_factor(cache, pit.data, "x", "close", -1, day)
    assert first["000001"] == 1. and revised["000001"] == -1234.


def test_ntfs_in_place_restore(tmp_path):
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows-only transparent compression")
    from scripts.compress_forward_evidence import Ntfs
    path = tmp_path / "response.json"
    data = b'{"sample": 1234}\n' * 4096
    path.write_bytes(data)
    codec = Ntfs()
    try:
        digest, before, after = codec.change(path, False)
    except OSError as exc:
        if exc.winerror in (1, 50):
            pytest.skip("volume does not support NTFS compression")
        raise
    assert digest == hashlib.sha256(data).hexdigest() and after < before
    assert path.read_bytes() == data
    assert codec.change(path, True)[0] == digest
    assert path.read_bytes() == data
