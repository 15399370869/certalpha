"""Additional matched execution attempts on the pinned ten-index snapshot."""
import argparse
import gzip
import json
import pandas as pd
import numpy as np

from certalpha.index_pit_v1 import get_versioned
from certalpha.pit_data import get_corporate_actions
from certalpha.portfolio_execution import REQUIRED_FIELDS,run_portfolio_execution
from certalpha.execution_data_quality import require_execution_panel
from certalpha.mf_opt import neutral, paired_replays
from certalpha.csmar_loader import load_index_close_b
from scripts.mf_opt_stability import scores
from scripts.prepare_mf_opt import ROOT, START, digest, read
from scripts.run_mf_cost_study import REGISTRY,POLICY
from certalpha.mf_cost_study import relative


def run(key,out,skip,cash):
    start,end,first=("2022-11-01","2024-12-06","2023-01-03") if key=="hs300" else (
        "2024-10-08","2026-09-11",START)
    pit=get_versioned(sorted(REQUIRED_FIELDS|{"limit_status_known"}),"pit_v1:"+key,
                      start,end,"after_close","csmar_total_return",0)
    (out/"meta.json").write_text(json.dumps(pit.metadata,default=str))
    data=pd.DataFrame(pit.data,copy=False)
    src=ROOT/f"{key}.parquet"
    if digest(src)!=read(ROOT/f"{key}.json")["file_sha256"]:
        raise ValueError("data drift")
    group=pd.read_parquet(src)["industry"].reindex(index=data.index,columns=data["close"].columns)
    group=group.apply(lambda c:c.astype("string").str.extract(r"^(\d{2})\d{4}$",expand=False))
    base=scores(data).where(group.notna())
    signal=base.loc[first:].iloc[skip*10:-10:10]
    first = str(signal.index[0].date())
    i=data.index.get_loc(signal.index[0])
    warm = 20 if cash else 0
    book=data.iloc[i-warm:i+len(signal)*10+1]
    active=book.index[warm:]
    # Cash-only lead-in follows scripts/run_multifactor_pilot.py. Check all member
    # cells including the warmup; no imputation or trades allowed during that window.
    if cash:
        lead = data.iloc[i-20:i]
        bad=lead["universe_member"] & lead["close"].isna() & ~lead["is_suspended"]
        if bad.any().any():
            raise ValueError("unexplained warm-up gaps")
    book.attrs["universe_coverage"]=pit.metadata["universe_coverage"]
    quality=require_execution_panel(book)
    (out/"quality.json").write_text(json.dumps(quality,default=str))
    events=get_corporate_actions(codes=base.columns,start=str(book.index[0].date()),end=str(book.index[-1].date()))
    (out/"events.json").write_text(json.dumps(events,default=str))
    bench=load_index_close_b("000300" if key=="hs300" else "000852").reindex(active)
    if not bench.gt(0).all():
        raise ValueError("benchmark gap")
    stats,nav=[],{}
    for name,s in [("manual",signal),("industry",neutral(signal,group.loc[signal.index]))]:
        if s.count(axis=1).min()<30:
            raise ValueError("insufficient scores")
        obj=run_portfolio_execution(s.reindex(book.index),book,history_panel=None if cash else data.iloc[i-20:i],
            corporate_actions=events["rows"], protocol_registry_path=str(REGISTRY),
            **dict(POLICY,rebalance_days=10))
        if obj["execution_evidence"]["state_uncertainties"] or obj["execution_evidence"]["state_conflicts"]:
            raise ValueError("unknown state")
        with gzip.open(out/f"{name}.json.gz","wt",encoding="utf8",compresslevel=2) as f:
            json.dump(obj,f,default=str)
        j=obj["trade_journal"]
        daily=pd.DataFrame(j["daily"])
        if (daily.fill_count.iloc[:warm].sum() or
                not daily.equity_cents.iloc[:warm].eq(j["initial_cash_cents"]).all()):
            raise ValueError("non-cash warm-up")
        daily=daily.iloc[warm:]
        v=pd.Series(np.r_[j["initial_cash_cents"],daily.equity_cents]/j["initial_cash_cents"],index=active)
        if not np.isclose(v.iloc[-1]-1,obj["summary"]["net_return"],atol=1e-10,rtol=0):
            raise ValueError("NAV mismatch")
        nav[name]=v
        stats.append(dict(method=name,net=v.iloc[-1]-1,mdd=(v/v.cummax()-1).min(),
             turnover=obj["summary"]["turnover"],cost=obj["cost_detail"]["total_cny"],
             start=active[0],end=book.index[-1],periods=len(signal),**relative(v,bench)))
        print(key,name,stats[-1],flush=True)
    frame=pd.DataFrame(nav)
    frame.to_csv(out/"nav.csv")
    paired_replays(frame,[("industry","manual")],10).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(stats).to_csv(out/"summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("key",choices=["hs300","zz1000"])
    p.add_argument("--skip",type=int,choices=[0,2],default=0)
    p.add_argument("--cash",action="store_true")
    args=p.parse_args()
    key=args.key
    out=ROOT/("secondary_"+key+("_later" if args.skip else "")+("_cash" if args.cash else ""))
    out.mkdir(exist_ok=False)
    try:
        run(key,out,args.skip,args.cash)
    except Exception as ex:
        (out/"BLOCKED.txt").write_text(str(ex),encoding="utf8")
        raise
