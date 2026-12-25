"""Reference reruns, exposure attribution and archive-only stock comparisons."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
import pytest

from certalpha import paired_style as ps, stock_benchmarks as bench, stock_chat_plan as plan
from certalpha import branch_memory as bm


def test_latest_replaces_predecessor_not_other_costs(monkeypatch):
    monkeypatch.setattr("certalpha.kb_indexer._current_profile",lambda p:True)
    monkeypatch.setattr("certalpha.kb_indexer._feedback_eligible",lambda *a:True)
    def make(n,cost="a"):
        scope=dict(cost_assumption={"cost_hash":cost},data_version="v",data_start="x",data_end="y",
                   protocol_hash="p",code_version=str(n))
        return dict(run_id=str(n),context=scope,comparison={},label_available="2022-01-01",
                    family="reversal",status="success" if n==1 else "rejected",finished_at=str(n),
                    attribution_ready=n!=2,design=dict(direction=1,trading_design={"top_n":20}),
                    expression="rank(delay(close,20)/close)")
    p=dict(experiment_observations=[make(1),make(2),make(3,"b")])
    rows=bm.select_cases(p,{},"2023-01-01")
    assert {r["run_id"] for r in rows}=={"2","3"}
    assert len(p["experiment_observations"])==3


def test_style_roundoff_does_not_change_tied_ranks():
    frame=pd.DataFrame([[0.05,0.05+1e-15,0.050001],[5e-8,5e-8+1e-22,5.0001e-8]])
    normalized=ps._stable_scores(frame,pd.Series([1.,1e-6]))
    assert normalized.rank(axis=1).values.tolist()==[[1.5,1.5,3.],[1.5,1.5,3.]]


def panels(monkeypatch):
    ix=pd.bdate_range("2023-01-03",periods=32)
    names=[str(n).zfill(6) for n in range(24)]
    rng=np.random.default_rng(18)
    def frame():return pd.DataFrame(rng.normal(size=(32,24)),index=ix,columns=names)
    x,z,y,size=frame(),frame(),frame(),frame()
    size.iloc[:,0]=np.nan
    industry=pd.DataFrame([["a"]*12+["b"]*12]*32,index=ix,columns=names)
    monkeypatch.setattr(ps,"exposures",lambda *a:(size,industry,{"p":"h"}))
    return x,z,y,x.notna()


def test_increment_and_no_label_leakage(tmp_path,monkeypatch):
    x,z,y,mask=panels(monkeypatch)
    y.iloc[-1,:]=np.nan
    z.iloc[:,1]=np.nan
    evidence=[]
    def execute(scores):
        assert scores.iloc[:,:2].isna().all().all()
        assert scores.iloc[-1,2:].notna().all()
        evidence.append(scores)
        return dict(identity={"cost_hash":"a"},dates=["d"],initial_cash_cents=1,
                    complete=True,sha256="a"*64),len(evidence)/100.,"p"
    style=ps.branch_styles(x,z,y,mask,tmp_path,folder=tmp_path,execute=execute)
    assert style["dates"]==31 and style["cells"]==31*22
    assert len(evidence)==8
    for m in ("rankic","net"):
        assert sum(style[m+"_effects"].values())==pytest.approx(style[m+"_delta"]["raw"])
        assert style[m+"_effects"]["remaining"]==style[m]["child"]["joint"]-style[m]["parent"]["joint"]
    assert ps.verify_style(tmp_path,style)
    (tmp_path/"paired_styles.csv").write_bytes(b"changed")
    assert not ps.verify_style(tmp_path,style)


def test_rankic_survives_blocked_trade_and_stale_inputs(tmp_path,monkeypatch):
    x,z,y,mask=panels(monkeypatch)
    def bad(*a):raise ValueError("E004_UNIT")
    r=ps.branch_styles(x,z,y,mask,tmp_path,execute=bad)
    assert "net" not in r and "E004_UNIT" in r["net_reason"] and len(r["rankic_delta"])==4
    with pytest.raises(ValueError,match="版本"):
        ps.signal_styles({"x":x},y,mask,tmp_path,expected=[{"p":"wrong"}])
    m=mask.copy()
    m.iloc[10:,:]=False
    assert ps.branch_styles(x,z,y,m,tmp_path)["status"]=="insufficient"


def archive(tmp_path):
    p=tmp_path/"certalpha_runs/market_tools/runs/fixed"
    p.mkdir(parents=True)
    ix=pd.date_range("2026-01-05",periods=3)
    days=[str(d.date()) for d in ix]
    ms=[int(d.tz_localize("Asia/Shanghai").timestamp()*1000) for d in ix]
    series=[dict(date=d,close=v,raw_close=v) for d,v in zip(days,[10,11,12])]
    tickers=[f"{n:06d}" for n in range(1,8)]
    sectors=tmp_path/"data_csmar/STK_INDUSTRYCLASS"
    sectors.mkdir(parents=True)
    rows=[dict(Symbol=s,IndustryCode="340101",IndustryClassificationID="P0218",ImplementDate="2022-01-01") for s in tickers]
    rows.extend([dict(rows[-1],IndustryCode="240101",ImplementDate=days[1]),
                 dict(rows[0],IndustryCode="240101",ImplementDate="2026-02-01")])
    pd.DataFrame(rows).to_parquet(sectors/"2022_p000.parquet")
    raw=[dict(thscode=s+".SZ",date_ms=d,close_price=v,currency="CNY",interval="1d",adjusted="none")
         for s in tickers for d,v in zip(ms,[10.,10.,10.] if s!="000001" else [10.,11.,12.])]
    pd.DataFrame(raw).to_parquet(p/"market_history.parquet")
    pd.DataFrame([dict(thscode="000002.SZ",ex_date_ms=ms[1],**dict.fromkeys(bench.FIELDS,0.))]).to_parquet(p/"adjustment-factors.parquet")
    index=dict(request=dict(tool="get_a_share_index_prices_historical",arguments=dict(thscode="000300.SH")),
               response=dict(code=0,data=dict(thscode="000300.SH",interval="1d",adjust=None,
                            item=[dict(date_ms=t,close_price=c) for t,c in zip(ms,[100.,101.,105.])])))
    (p/"raw_001.json").write_text(json.dumps(index))
    manifest={f.name:sha256(f.read_bytes()).hexdigest() for f in p.iterdir()}
    (p/"manifest.json").write_text(json.dumps(manifest))
    return p,dict(name="测试",code="000001.SZ",date=days[-1],run="fixed",chart=series,sections=[],summary="无")


def test_benchmark_exact_alignment_and_frozen_chart(tmp_path,monkeypatch):
    from certalpha import stock_daily_review, observation_refs, chat_charts
    monkeypatch.setattr(stock_daily_review,"ROOT",tmp_path)
    folder,report=archive(tmp_path)
    q="近2日沪深300和行业超额"
    answer,r=plan.analyze(report,q)
    assert "+15.00 个百分点" in answer and "+20.00 个百分点" in answer
    item=r["windows"][0]["comparison"]
    assert item["proof"]["同行等权"]["min"]==5 and item["proof"]["同行等权"]["max"]==6
    ref=observation_refs.archive(tmp_path,dict(report=r,subagent=dict(taskId="c"*32,parentRef="x")))["observationRef"]
    charts=chat_charts.select(tmp_path,[dict(role="user",childRole="stock-inquiry",text=q)],dict(text=answer,observationRefs=[ref]))
    assert len(charts)==1 and charts[0]["columns"]==["日期","个股","沪深300","同行等权"]
    assert charts[0]["rows"][-1][1:]==pytest.approx([20.,5.,0.])
    assert charts[0]["rows"][0][1:]==[0.,0.,0.]
    (folder/"raw_001.json").write_bytes(b"wrong")
    text,scoped=plan.analyze(report,q)
    assert "超额证据不足" in text
    assert "沪深300" not in scoped["windows"][0]["comparison"]["chart"]["columns"]
    assert plan.followup("那和沪深300比呢？")


def test_unavailable_index_does_not_fall_back(tmp_path):
    _,r=archive(tmp_path)
    t,c=bench.compare(r,"相对中证500",r["chart"][1:],r["chart"][0],tmp_path)
    assert "沪深300" not in t and "中证500" in t and "超额证据不足" in t
    assert "沪深300" not in c["chart"]["columns"]
    assert bench.compare(r,"超额",r["chart"],None,tmp_path)[1] is None
