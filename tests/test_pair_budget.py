"""Isolated coverage, turnover and submission identity regression cases."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import dual_track as dt
from certalpha.paired_evidence import paired_metrics, paired_turnover, verify_daily
from certalpha.research_campaign import settings_hash
from certalpha.unified_precheck import precheck, precheck_many
from scripts import workspace_server as ws


def test_turnover_never_sees_future_labels(tmp_path):
    dates = pd.bdate_range("2023-01-01", periods=65)
    rng = np.random.default_rng(11)
    parent = pd.DataFrame(rng.normal(size=(65,40)), index=dates)
    child = parent.copy()
    child.iloc[:4, :20] = np.nan
    labels = parent.copy()
    labels.iloc[-5:] = np.nan
    pair = paired_metrics(parent, labels, child, labels, dates, 5, folder=tmp_path)
    pair["turnover"] = paired_turnover(parent, child, 10, tmp_path)
    assert pair["dates"] == 60 and pair["turnover"]["days"] == 65
    assert pair["turnover"]["values"][0] == pair["turnover"]["values"][1]
    assert pair["rankic_delta"] == 0 and len(pair["segments"]) == 3
    assert verify_daily(tmp_path, pair)
    altered = copy.deepcopy(pair)
    altered["segments"][1]["rankic_delta"] += .01
    assert not verify_daily(tmp_path, altered)
    assert not verify_daily(tmp_path, dict(pair, sample_effect=.02))
    assert not verify_daily(tmp_path, dict(pair, turnover="bad proof"))
    pair["turnover"]["values"][0] += .01
    assert not verify_daily(tmp_path, pair)
    pair["turnover"]["values"][0] = pair["turnover"]["values"][1]
    pair["rankic"] = [.1,.1]
    assert not verify_daily(tmp_path, pair)


def test_coverage_can_explain_apparent_gain():
    days = pd.bdate_range("2022-01-01", periods=64)
    x = pd.DataFrame(np.tile(np.arange(24),(64,1)),index=days)
    labels = x.copy()
    labels.iloc[:4] *= -1
    pair = paired_metrics(x, labels, x.iloc[4:], labels.iloc[4:], days, 5)
    assert pair["original_rankic_delta"] == pytest.approx(.125)
    assert pair["sample_effect"] == pytest.approx(.125)
    assert pair["rankic_delta"] == 0
    assert all(s["rankic_delta"] == 0 for s in pair["segments"])


def test_zero_turnover_and_unavailable_roster():
    x = pd.DataFrame(np.tile(np.arange(24),(25,1)),index=pd.bdate_range("2023-02-01",periods=25))
    assert paired_turnover(x,x,10)["values"] == [0,0]
    x.iloc[3] = np.nan
    assert "reason" in paired_turnover(x,x,10)


FACTOR = dict(expression="rank(delay(close,20))", data_source="csmar", universe="hs300",
              start_date="2022-12-19",end_date="2023-06-15",avoid_repeat=True)


def register(reg, hyp, cap=2):
    dt.register_hypothesis(dict(title="audit",hypothesis="audit",viewed_windows=["test"],
                            exploration_budget={"max_trials":1,"family_max_trials":cap}),
                           track="exploratory", registry_path=str(reg), hyp_id=hyp)


def test_preview_is_readonly_and_unscoped_history_never_debits(tmp_path,monkeypatch):
    reg = tmp_path/"registry.jsonl"
    monkeypatch.setattr(ws,"HISTORY_FILE",tmp_path/"history.jsonl")
    register(reg,"a")
    dt.consume_exploration_trial("a","old",registry_path=str(reg))
    history = dict(runId="old",kind="prescreen",status="rejected",factor=FACTOR)
    ws.HISTORY_FILE.write_text(json.dumps(history))
    before = reg.read_bytes()
    result = ws._prescreen_budget(FACTOR, reg)
    assert result["reservations"] == 0 and result["unscoped_trials"] == 1
    assert result["settings_repeats"] == 1 and result["blocked"] == "duplicate_prescreen_settings"
    assert not ws._prescreen_budget(dict(FACTOR,avoid_repeat=False), reg)["blocked"]
    assert reg.read_bytes() == before
    reg.write_bytes(before.replace(b'audit',b'xxxxx'))
    with pytest.raises(ValueError):
        ws._prescreen_budget(FACTOR, reg)


def test_concurrent_same_scope_consumes_once(tmp_path,monkeypatch):
    reg = tmp_path/"registry.jsonl"
    monkeypatch.setattr(ws,"HISTORY_FILE",tmp_path/"history.jsonl")
    for name in ("a","b","c"):
        register(reg,name)
    def submit(h):
        try:
            dt.consume_exploration_trial(h,h,factor=FACTOR,registry_path=str(reg))
        except dt.GateBlocked as exc:
            return exc.code
        return "ok"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(submit,["a","b"])) == ["duplicate_prescreen_settings","ok"]
    v=ws._prescreen_budget(FACTOR,reg)
    assert v["remaining"]==1 and v["settings_repeats"]==1
    moved=dict(FACTOR,start_date="2023-01-03")
    assert ws._prescreen_budget(moved,reg)["blocked"] is None
    dt.consume_exploration_trial("c","c",factor=moved,registry_path=str(reg))
    assert ws._prescreen_budget(FACTOR,reg)["blocked"]=="family_budget_exhausted"
    assert dt.validate_registry(str(reg))["ok"]


@pytest.mark.parametrize("change", [
    dict(universe="zz1000"),dict(data_source="static"),dict(end_date="2023-06-16"),
    dict(params={"direction":-1}),dict(params={"trading_design":{"rebalance_days":10}}),
    dict(prescreen_options={"preset":"explore","rationale":"test"})])
def test_same_formula_different_settings(change):
    hist=[dict(runId="prior",kind="prescreen",status="success",factor=FACTOR)]
    assert settings_hash(FACTOR) == settings_hash(dict(FACTOR,start_date="20221219"))
    assert not precheck(FACTOR,"prescreen",history_rows=hist)["allowed"]
    assert precheck(dict(FACTOR,**change),"prescreen",history_rows=hist)["allowed"]


def test_batch_dedup_uses_same_scope_even_without_explicit_ast():
    entries = [FACTOR, dict(FACTOR, start_date="2023-01-01"), dict(FACTOR, start_date="20221219")]
    results = precheck_many(entries, "prescreen")
    assert [row["status"] for row in results] == ["queued", "queued", "duplicate"]
    assert not precheck(FACTOR, "prescreen", seen_hashes={results[0]["checks"]["current_hash"]})["allowed"]


def test_failed_reservation_is_counted_once_and_never_treated_as_evidence(tmp_path, monkeypatch):
    reg = tmp_path/"registry.jsonl"
    monkeypatch.setattr(ws, "HISTORY_FILE", tmp_path/"history.jsonl")
    register(reg, "a")
    dt.consume_exploration_trial("a", "one", factor=FACTOR, registry_path=str(reg))
    rows = [dict(runId="one", kind="prescreen", status=status, evaluated=False, factor=FACTOR)
            for status in ("failed", "interrupted")]
    ws.HISTORY_FILE.write_text("\n".join(map(json.dumps, rows)))
    result = ws._prescreen_budget(FACTOR, reg)
    assert result["failed_reservations"] == result["settings_repeats"] == 1
    assert result["failed_run_ids"] == ["one"] and result["completed_matches"] == 0
    assert result["remaining"] == 1 and result["blocked"] == "duplicate_prescreen_settings"
    assert ws._prescreen_budget(dict(FACTOR, end_date="2023-06-16"), reg)["failed_reservations"] == 0
