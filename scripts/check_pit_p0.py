"""Read-only actual-source parity checks. No changes to saved experiments."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

from certalpha import csmar_loader as c, index_pit_v1 as v
from certalpha.pit_sources import LEGACY, CURRENT

OUT = Path("outputs/p0_pit_1212")


REF = "049a99db7cb85924c484a0d93b5236cc399a33af28fda572500d2970bca159f6"


def reference():
    # Compare the CSMAR-only version chain with its original period snapshot.
    # Later multi-source supplements are a distinct input contract.
    info = json.loads(v.checked(v.BASE/"alignment"/"snapshot.json",REF).read_text("utf8"))
    if info["anchor"] != c.csmar_data_anchor():
        raise ValueError("financial reference anchor changed")
    return info


def original_fields(fields, dates, codes, info):
    rows = pd.Index(info["days"]).get_indexer(dates.strftime("%Y-%m-%d"))
    cols = pd.Index(info["codes"]).get_indexer(codes)
    if min(rows.min(), cols.min()) < 0:
        raise ValueError("reference has missing dates or stocks")
    out = {}
    for field in fields:
        name = field + ".npy"
        src = v.checked(v.BASE/"alignment"/"periods"/name, info["finance"][name])
        values = np.load(src, mmap_mode="r", allow_pickle=False)
        out[field] = pd.DataFrame(values[np.ix_(rows, cols)], index=dates,columns=codes)
    return out


def finance():
    base = Path("outputs/mf_opt_1212")
    sha = json.loads((base/"finance.json").read_text("utf8"))["file_sha256"]
    old = pd.read_parquet(v.checked(base/"finance.parquet", sha))
    dates = old.index[old.index<=v.LAST]
    codes = list(old["roe"].columns)
    info = reference()
    fields = ["net_profit","equity_parent","ocf","roe","total_assets","revenue"]
    new, meta = c.load_finance_panels_b(dates,codes,quarantine_invalid=True)
    frozen = original_fields(fields,dates,codes,info)
    audit = dict(source=CURRENT, snapshot=REF, stocks=len(codes), dates=len(dates),
                 start=str(dates[0].date()), end=str(dates[-1].date()),
                 quarantined=len(set(r["code"] for r in meta["blocked_financial_versions"])),
                 same_day_extra_periods=meta["simultaneous_periods"], fields={})
    for k in fields:
        a,b=new[k],frozen[k]
        ok=np.isclose(a,b,equal_nan=True,rtol=1e-6,atol=1e-8)
        mismatch = np.argwhere(~ok)
        audit["fields"][k]=dict(cells=ok.size, differences=len(mismatch),
            missing=int(a.isna().sum().sum()), examples=[
                [str(dates[i].date()),codes[j],str(a.iat[i,j]),str(b.iat[i,j])] for i,j in mismatch[:3]])
    t=old["roe"].loc[dates]
    audit["lagged_roe"] = dict(legacy_available=int(t.notna().sum().sum()),
                               current_available=int(new["roe"].shift(1).notna().sum().sum()))
    print(audit["fields"])
    (OUT/"finance.json").write_text(json.dumps(audit,indent=2))
    if any(r["differences"] for r in audit["fields"].values()):
        raise ValueError("financial parity mismatch")


def members():
    info = v.snapshot()
    result={}
    for code,n in [("000852",1000),("000300",300),("000510",500)]:
        f = code+".parquet"
        t = pd.read_parquet(v.checked(v.BASE/"v1"/f,info["rosters"][f]))
        t=t[t.day.ge("2024-10-08") & t.day.le("2026-12-11")]
        assert len(t) == 532, "incomplete trading calendar"
        dates = pd.DatetimeIndex(t.day)
        mask = c.universe_mask_from_events(dates,None,code)
        assert mask.sum(axis=1).eq(n).all()
        for i,members in enumerate(t.members):
            assert set(mask.columns[mask.iloc[i].values])==set(members)
        legacy=c.universe_mask_from_events(dates[:480],None,code,pit_version=LEGACY)
        diff=(mask.iloc[:480].astype(int).sub(legacy.astype(int),fill_value=0)).abs().sum()
        result[code]=dict(days=len(t),start=t.day.iat[0],end=t.day.iat[-1],members=n,
            sha256=info["rosters"][f],legacy_480_changes=diff[diff>0].to_dict())
        print(code,len(t),n,"changes",len(diff[diff>0]),flush=True)
    (OUT/"members.json").write_text(json.dumps(result,indent=2))


def integrated():
    from certalpha.pit_data import get_panel
    q=dict(fields=["roe","ocf","net_profit","close","universe_member"],universe='zz1000',start='2026-04-27',end='2026-04-30',asof_rule='after_close',quarantine_invalid=True)
    info=reference()
    p=get_panel(**q)
    p.data.to_parquet(OUT/"integrated.parquet")
    m=p.field('universe_member')
    assert m.sum(axis=1).eq(1000).all()
    assert "001872" not in m.columns
    print('universe passed',p.data.shape,flush=True)
    fields=['roe','ocf','net_profit']
    f=original_fields(fields,p.data.index,list(m.columns),info)
    for k in fields: np.testing.assert_allclose(p.field(k),f[k],equal_nan=True,rtol=1e-6,atol=1e-8)
    print('financial fields passed',flush=True)
    r=p.metadata
    (OUT/'integrated.json').write_text(json.dumps(dict(query=r['query'],query_hash=r['query_hash'],coverage=r['universe_coverage'],dates=list(m.index.strftime('%Y-%m-%d')),counts=m.sum(axis=1).tolist(),finance=fields),default=str,indent=2))


def diagnostics():
    from certalpha.multifactor_diagnostics import calculate
    q=dict(universe='hs300',start='2026-04-01',end='2026-05-29',top_n=30,horizon=5,rebalance_days=5,
           factors=[dict(name='ROE',expression='rank(roe)',weight=.5),dict(name='CFP',expression='rank(ocf/total_mv)',weight=.5)])
    r=calculate(q,progress=lambda s,frac:print(s,flush=True))
    print(r["pit_evidence"],r["coverage"],r["window"],flush=True)
    assert r["pit_evidence"]["source_version"]=="periods_roster_v2" and r["pit_evidence"]["roster_sha256"]
    assert r["pit_evidence"]["financial_incidents"]>0
    assert r['coverage']['mean_stocks'] < r['coverage']['mean_market_stocks']
    cutoffs = r['pit_evidence']['quarantine_from']
    for day in r["target_snapshots"]:
        assert len(day["targets"]) == q["top_n"]
        for item in day["targets"]:
            assert day["date"] < cutoffs.get(item["instrument"], "9999-12-31")
    (OUT/"diagnostics.json").write_text(json.dumps(dict(payload=q,result=r),default=str,ensure_ascii=False,allow_nan=False),encoding='utf8')


def pinned():
    from certalpha.multifactor_diagnostics import calculate
    from pathlib import Path
    import json
    q=json.loads(Path('outputs/p0_pit_1212/diagnostics.json').read_text('utf8'))["payload"]
    q["universe"]="pit_v1:hs300"
    r=calculate(q,progress=lambda s,frac:print(s,flush=True))
    assert r['pit_evidence']['snapshot_sha256'] and r['pit_evidence']['source_version']=='index-alignment/v1.1'
    assert r['window']['n_dates']==7
    print(r['coverage'])
    Path('outputs/p0_pit_1212/pinned.json').write_text(json.dumps(dict(payload=q,result=r),default=str,ensure_ascii=False,allow_nan=False),encoding='utf8')


def legacy():
    from pathlib import Path
    import json,hashlib,pandas as pd
    from certalpha.pit_data import get_panel
    base=Path("outputs/mf_opt_1212")
    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    old=json.loads((base/"hs300.json").read_text('utf8'))
    assert digest(base/"hs300.parquet")==old["file_sha256"]
    q=old["query"]
    p=get_panel(fields=q["fields"],start=q["start"],end=q["end"],universe="hs300",asof_rule=q["asof_rule"],adjustment=q["adjustment"],classification_id=q["classification_id"],pit_version="legacy_v1")
    result=dict(old=old["query_hash"],current=p.metadata["query_hash"],changes=[k for k in q if q[k]!=p.metadata["query"].get(k)],shape=list(p.data.shape))
    print(result)
    pd.testing.assert_frame_equal(pd.read_parquet(base/"hs300.parquet"),p.data,check_exact=True,check_freq=False)
    result.update(equal=True)
    run=json.loads(Path("outputs/mf_cost_1212/primary/run.json").read_text('utf8'))
    result['cost_replay_drift']={k:dict(expected=v,actual=digest(Path(k))) for k,v in run["files"].items() if Path(k).is_file() and digest(Path(k))!=v}
    print(list(result["cost_replay_drift"]))
    Path("outputs/p0_pit_1212/legacy.json").write_text(json.dumps(result,indent=2))
    assert result["old"]==result["current"]


def attribution():
    """Replay the May 12 boundary with the same membership and market caps."""
    from certalpha.pit_data import get_panel
    from certalpha.multifactor_synth import ranked_composite

    day='2026-05-12'
    pit=get_panel(['ocf','roe','total_mv','universe_member'],'pit_v1:hs300',day,day,asof_rule="after_close")
    m=pit.field('universe_member').iloc[0].astype(bool)
    orig=original_fields(['ocf','roe'],pit.data.index,list(m.index),reference())
    mv=pit.field('total_mv').iloc[0]
    result={}
    for fld in orig:
        old,new=orig[fld].iloc[0],pit.field(fld).iloc[0]
        changed=m & ~np.isclose(old,new,rtol=1e-6,atol=1e-8,equal_nan=True)
        result[fld]=dict(original=int(old.notna().sum()),supplemented=int(new.notna().sum()),changed=changed[changed].index.tolist())
    for key, fields in [('diagnostics',orig),('pinned',{k:pit.field(k) for k in orig})]:
        s=ranked_composite([fields['roe'].iloc[0],fields['ocf'].iloc[0]/mv],[.5,.5],m)
        target=json.loads((OUT/(key+'.json')).read_text("utf8"))['result']['target_snapshots'][5]
        assert target['date']==day
        delta=max(abs(row['score']-s[row['instrument']]) for row in target['targets'])
        result[key]=dict(max_error=delta,cutoff=s.nlargest(32).iloc[28:].to_dict())
    print(str(result)[:1300])
    assert max(result[k]['max_error'] for k in ('diagnostics','pinned'))<1e-10
    (OUT/'attribution.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    {"finance":finance,"members":members,"integrated":integrated,
     "diagnostics":diagnostics,"pinned":pinned,"legacy":legacy,"attribution":attribution}[sys.argv[1]]()
