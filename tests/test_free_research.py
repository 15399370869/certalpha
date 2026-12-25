import json
import numpy as np
import pandas as pd
import pytest
from certalpha import free_hub as hub,free_sources as src,forecast_dates as fd
from certalpha.free_catalog import blob


def test_forecasts_dates_horizons_duplicates_and_window():
    a = "2024-12-31"
    data = pd.DataFrame([
        ("a","2024-01-01","i",a,1),("a","2024-01-01","i","2025-12-31",50),
        ("b","2024-01-01","j",a,5),("c","2024-01-02","i",a,3),
        ("d","2024-01-03","i",a,9),("e","2024-01-03","i",a,7),
        ("f","2024-01-04","k",None,77),
    ],columns=["ReportID","DeclareDate","InstitutionID","Fenddt","Feps"])
    data["Stkcd"]="000001"
    out=fd.panels(data,pd.to_datetime(["2023-12-31","2024-01-01","2024-01-02",
                   "2024-01-03","2024-01-04","2024-03-31","2025-01-01"]),["000001","000002"])
    np.testing.assert_allclose(out["rpt_cnt_3m"].iloc[:,0],[np.nan,2,3,5,6,4,0])
    np.testing.assert_allclose(out["report_active_days_90d"].iloc[:,0],[np.nan,1,2,3,4,3,0])
    np.testing.assert_allclose(out["eps_fwd"].iloc[:,0],[np.nan,3,4,5,5,np.nan,np.nan])
    assert all(df["000002"].isna().all() for df in out.values())


def test_recovery_is_bound_to_source(tmp_path):
    old,new,cache=(tmp_path/n for n in ("old","new","cache"))
    old.mkdir()
    new.mkdir()
    df=pd.DataFrame([dict(Stkcd="000001",ReportID="a",InstitutionID="i",DeclareDate="2024-01-01",Feps=2,Fenddt=None)])
    df.to_parquet(old/"x.parquet")
    df.assign(Fenddt="2024-12-31").to_parquet(new/"x.parquet")
    meta=fd.publish(old,new,"registered",cache)
    assert fd.read(old,cache)[0].Fenddt.iloc[0]=="2024-12-31"
    (cache/(meta["files"]["x.parquet"][1]+".parquet")).write_bytes(b"x")
    with pytest.raises(ValueError):
        fd.read(old,cache)
    df.assign(Feps=7).to_parquet(old/"x.parquet")
    assert fd.read(old,cache)[0].Fenddt.isna().all()
    with pytest.raises(ValueError):
        fd.publish(old,new,"registered",cache)


def test_doi_merge_conflicts():
    def paper(d,v=None):
        return ("Example","https://doi.org/"+d,"https://example.org/","2022",v)
    result=src.merge({"A":[paper("10.1234/AB")],"B":[paper("10.1234/ab"),paper("10.1234/c")]})
    assert len(result)==2 and len(result[0]["origins"])==2
    assert len(src.merge({"A":[paper("10.1234/AB","v1"),paper("10.1234/AB","v2")]}))==2
    assert not src.doi("https://bad.invalid/")
    with pytest.raises(ValueError):
        blob(json.dumps({"content":"YQ==","size":1,"sha":"bad"}))


def test_no_silent_fallback_or_mislabel(monkeypatch):
    def provider(k,q):
        if k=="OpenAlex":
            raise ValueError("HTTP 429")
        return [("T","10.1234/abc","https://example.org","2022",None)]
    monkeypatch.setattr(src,"search_one",provider)
    r=src.search("public")
    assert len(r["rows"])==1 and r["states"]["OpenAlex"]=="HTTP 429"
    def get(url):
        data=dict(doi="10.1234/a",title="Wrong",is_retracted=True) if url.startswith(src.OA) else dict(
            message=dict(DOI="10.1234/a",title=["Correct"]))
        return json.dumps(data).encode()
    monkeypatch.setattr(src,"fetch",get)
    p=src.verify_paper("10.1234/a")
    assert not p["title_match"] and len(p["alerts"])==2


def test_official_events_filter_and_duplicate(monkeypatch):
    item=dict(secCode="000651",announcementTitle="公告",announcementId="123",
              adjunctUrl="finalpage/2024-01-01/123.PDF",announcementTime=1704038400000)
    monkeypatch.setattr(src,"fetch",lambda *a,**k:json.dumps(dict(announcements=[
        item,item,dict(item,announcementId="888",adjunctUrl="https://x"),dict(item,secCode="000002")])).encode())
    out=src.disclosures("fulltext","2024-01-01","2024-01-02","000651,abc")
    assert len(out["rows"])==1 and out["rows"][0]["precision"]=="date"
    assert not src.disclosures("relation","2024-01-02","2024-01-03")["rows"]


def test_near_is_advisory_excludes_sealed():
    f=dict(expression="rank(delay(close,5))",family="momentum")
    r=dict(runId="a",kind="prescreen",status="rejected",factor=f)
    history=[r,r,dict(r,runId="b",kind="confirm"),dict(r,runId="c",demo=True),
             dict(r,runId="d",evaluation_only=True),dict(r,runId="e",status="failed",
             factor=dict(expression="rank(delay(close,10))"))]
    assert hub.near(f,history)["counts"]=={"同公式":1,"同结构不同窗口":1}
    assert {x["group"] for x in hub.failures(history)}=={"预筛拒绝","运行异常"}
