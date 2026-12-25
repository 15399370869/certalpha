"""Two P0 regressions independent of any proprietary market files."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import csmar_loader as loader, index_pit_v1, pit_data
from certalpha.pit_sources import CURRENT, LEGACY, daily_mask, validate_members


@pytest.mark.parametrize("reverse",[False,True])
def test_simultaneous_disclosure_and_restatement(monkeypatch,reverse):
    records = [
        ("2023-03-31","2023-04-25",0,10.,100.),
        ("2023-06-30","2023-08-20",0,20.,110.),
        ("2023-09-30","2023-10-25",0,30.,120.),
        ("2023-12-31","2024-04-28",0,70.,130.),
        ("2024-03-31","2024-04-28",0,50.,150.),
        ("2023-12-31","2024-05-08",1,80.,135.),
        ("2023-03-31","2024-05-10",1,12.,120.),
    ]
    if reverse:
        records.reverse()
    frame=pd.DataFrame(records,columns=["Accper","DeclareDate","IfCorrect","B002000101","A003100000"])
    frame["C001000000"]=2*frame.B002000101
    frame["Typrep"]="A"
    frame["Stkcd"]="000001"
    def source(name):
        if name=="FIN_PreDisclosure":
            return pd.DataFrame(columns=["Stkcd","Accper","Actudt"])
        return frame.copy()
    monkeypatch.setattr(loader,"_load_table",source)
    days=pd.to_datetime(["2024-04-26","2024-04-29","2024-05-07","2024-05-08","2024-05-10"])
    out,meta=loader.load_finance_panels_b(days,["000001"])
    assert meta["simultaneous_periods"]["net_profit"]==1
    np.testing.assert_allclose(out["net_profit"].iloc[:,0],[np.nan,110,110,120,118])
    np.testing.assert_allclose(out["ocf"].iloc[:,0],[np.nan,220,220,240,236])
    np.testing.assert_allclose(out["equity_parent"].iloc[:,0],[120,150,150,150,150])
    np.testing.assert_allclose(out["roe"].iloc[:,0],[np.nan,.88,.88,.96,118/135],rtol=1e-6)
    prefix,_=loader.load_finance_panels_b(days[:3],["000001"])
    for k in ("net_profit","ocf","equity_parent","roe"):
        pd.testing.assert_frame_equal(prefix[k],out[k].iloc[:3])
    old,_=loader.load_finance_panels_b(days,["000001"],pit_version=LEGACY)
    assert old["equity_parent"].iat[-1,0]==120.
    # Legacy selected the final input row: Q1 without its annual leg
    # yields NaN, whereas the reversed order yielded the annual TTM.
    if reverse:
        assert old["net_profit"].iat[1,0]==70
    else:
        assert pd.isna(old["net_profit"].iat[1,0])


def test_bad_stocks_do_not_get_fabricated():
    for members in (None, ["000001"]*300, ["000001"], ["X"]):
        with pytest.raises(ValueError):
            validate_members("000300","2025-01-02",members)


@pytest.fixture
def roster(monkeypatch):
    names = [str(i).zfill(6) for i in range(301)]
    data=pd.DataFrame(dict(day=["2025-01-02","2025-01-03"],research_ok=[True,True],
                           issue=["",""],members=[names[:300],names[1:]]))
    monkeypatch.setattr(index_pit_v1,"snapshot",lambda:{"rosters":{"000300.parquet":"x"}})
    monkeypatch.setattr(index_pit_v1,"checked",lambda p,h:p)
    monkeypatch.setattr(pd,"read_parquet",lambda *a,**k:data)
    return data


def test_roster_transitions_and_blocked_days(roster):
    days=pd.DatetimeIndex(roster.day)
    mask=daily_mask(days,None,"000300")
    assert mask.shape==(2,301) and mask["000000"].tolist()==[True,False]
    assert mask["000300"].tolist()==[False,True]
    assert mask.attrs["universe_coverage"]["membership_complete"]
    partial=daily_mask(days,mask.columns[:300],"000300")
    assert not partial.attrs["universe_coverage"]["membership_complete"]
    with pytest.raises(ValueError):
        daily_mask(days+pd.Timedelta(days=1),None,"000300")
    roster.loc[1,"research_ok"]=False
    with pytest.raises(ValueError):
        daily_mask(days,None,"000300")


def test_no_fallback_when_source_changed(monkeypatch):
    def failed():
        raise ValueError("drift")
    monkeypatch.setattr(index_pit_v1,"snapshot",failed)
    with pytest.raises(ValueError,match="drift"):
        loader.universe_mask_from_events(pd.to_datetime(["2026-01-05"]),None)
    with pytest.raises(ValueError):
        loader.universe_mask_from_events([],None,pit_version="typo")


def test_query_contract_preopen_hash_and_legacy(roster,monkeypatch):
    days=pd.DatetimeIndex(roster.day)
    mask=daily_mask(days,None,"000300")
    frame=pd.DataFrame(True,index=days,columns=mask.columns)
    bundle=SimpleNamespace(close=frame,universe_mask=mask,universe_type="point_in_time")
    monkeypatch.setattr(pit_data,"_load_base_bundle",lambda *a:(bundle,days[0]))
    monkeypatch.setattr(pit_data,"_market_rows",lambda *a:pd.DataFrame())
    monkeypatch.setattr(pit_data,"_market_panels",lambda *a:{})
    def query(version):
        return pit_data.get_panel(["universe_member"],"hs300",*days,pit_version=version)
    now, old=query(CURRENT),query(LEGACY)
    assert now.field("universe_member").iloc[0].isna().all()
    assert now.field("universe_member").at[days[1],"000000"]
    assert not old.field("universe_member").at[days[1],"000000"]
    assert now.metadata["universe_coverage"]["status"]=="LAGGED_SIGNAL_ONLY"
    assert now.metadata["query_hash"]!=old.metadata["query_hash"]
    assert now.contracts["universe_member"].available_at=="market_close"
    assert old.contracts["universe_member"].available_at=="effective_open"


def test_diagnostics_loads_finance_only_as_needed(monkeypatch):
    from certalpha import multifactor_diagnostics as diagnostics
    class Requested(Exception):
        pass
    seen=[]
    def load(**kwargs):
        seen.append(kwargs)
        raise Requested()
    monkeypatch.setattr(diagnostics,"get_panel",load)
    for expr in ("rank(close)", "rank(roe)", "rank(ocf/total_mv)"):
        with pytest.raises(Requested):
            diagnostics.calculate(dict(universe="hs300",start="2025-01-01",end="2025-05-16",
                top_n=30,horizon=5,rebalance_days=5, factors=[
                dict(name="first",expression=expr,weight=.5),
                dict(name="second",expression="rank(volume)",weight=.5)]))
    assert "roe" not in seen[0]["fields"] and "quarantine_invalid" not in seen[0]
    assert "roe" in seen[1]["fields"] and seen[1]["quarantine_invalid"] is True
    assert "ocf" in seen[2]["fields"] and seen[2]["quarantine_invalid"] is True
    for pool in ("zz500", "pit_v1:hs300"):
        with pytest.raises(Requested):
            diagnostics.calculate(dict(universe=pool, start="2025-01-01", end="2025-05-16",
                top_n=30, horizon=5, rebalance_days=5,
                factors=[dict(name="first", expression="rank(roe)", weight=1.)]))
        assert "roe" in seen[-1]["fields"] and "industry" not in seen[-1]["fields"]
        assert "quarantine_invalid" not in seen[-1]


def test_snapshot_and_old_seed_cannot_be_mixed():
    with pytest.raises(ValueError,match="legacy seed"):
        loader.universe_mask_from_events([],None,snapshot={},pit_version=CURRENT)
    with pytest.raises(ValueError,match="immutable"):
        pit_data.get_panel(["close"],"pit_v1:hs300","2025-01-01","2025-01-02",pit_version=LEGACY)


def test_quarantine_survives_delayed_expression(monkeypatch):
    from test_multifactor_p1 import market, request
    from certalpha import multifactor_diagnostics as diag

    pit = market(36)
    dates = pit.data.index
    roe = pit.field("close").copy()
    roe.loc[dates[5]:, "000024"] = np.nan
    pit.data = pd.concat([pit.data, pd.concat({"roe": roe}, axis=1)], axis=1)
    pit.metadata["finance"] = {"blocked_financial_versions": [
        {"code": "000024", "effective_date": str(dates[i].date())} for i in (10, 5)]}
    monkeypatch.setattr(diag, "get_panel", lambda **kw: pit)
    payload = request()
    payload.update(max_dates=None, factors=[dict(expression="delay(roe, 1)", weight=1.)],
                   start=str(dates[5].date()))
    # Use the exact first affected rebalance, when yesterday's value is finite.
    result = diag.calculate(payload)
    first = result["target_snapshots"][0]
    assert first["date"] == str(dates[5].date())
    assert "000024" not in {row["instrument"] for row in first["targets"]}
    assert result["coverage"]["mean_market_stocks"] == 24
    assert result["coverage"]["mean_stocks"] == 23
    assert result["label"]["mean_labeled"] == 23
