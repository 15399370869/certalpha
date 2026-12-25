"""Compare two financial sources on identical dates. No changes to the frozen loader."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from certalpha.score_store import read_scores, write_scores

from certalpha.index_pit_v1 import finance, snapshot, PIN, LAST
from certalpha.mf_opt import financial_scores, paired_replays
from certalpha.mf_cost_study import paired_net
from scripts.run_mf_opt import BASE,ROOT,checked_base,base_scores,read,digest,REGISTRY,run_portfolio_execution,POLICY,load_result,RULES
import gzip


def run(key):
    out=ROOT/"replay_snapshot"
    matrix=read_scores(out/"scores.parquet", key)
    panel=checked_base()
    first=panel.index.get_loc(matrix.index[0])
    book=panel.iloc[first:first+len(matrix)*5+1]
    book.attrs["universe_coverage"]=read(BASE/"pit.json")["universe_coverage"]
    events=[r for r in read(BASE/"actions.json")["rows"]
            if book.index[0]<pd.Timestamp(r["ex_date"])<=book.index[-1]]
    result=run_portfolio_execution(matrix.reindex(book.index),book,history_panel=panel.iloc[first-20:first],
        corporate_actions=events,protocol_registry_path=str(REGISTRY),**POLICY,
        target_allocator=RULES["plain"],allocation_identity=dict(algorithm="rank_buffer_v1",keep=30,band=0,count=30))
    ev=result["execution_evidence"]
    if result["execution_data_quality"]["problems"] or ev["state_uncertainties"] or ev["state_conflicts"]:
        raise ValueError("blocked evidence")
    with gzip.open(out/f"{key}.json.gz","wt",encoding="utf8",compresslevel=2) as f:
        json.dump(result,f,default=str)
    print(key,result["summary"]["net_return"],flush=True)


def main():
    out=ROOT/"replay_snapshot"
    out.mkdir(exist_ok=False)
    info=snapshot()
    panel=checked_base().loc[:LAST]
    cols=panel["close"].columns
    dates=panel.loc["2024-12-09":].index[:-5:5]
    raw=finance(["roe","equity_parent","ocf"],panel.index,list(cols),info)
    f=pd.concat({k:v.shift(1) for k,v in raw.items()},axis=1)
    manual=base_scores()["manual"].loc[dates]
    methods=financial_scores(manual,panel,f)
    scores=pd.concat(methods,axis=1)
    write_scores(out/"scores.parquet", methods)
    legacy=read_scores(ROOT/"replay_finance/scores.parquet").loc[dates]
    rows=[]
    for tag, m in [("original",legacy),("snapshot",scores)]:
        n=m["matched"].count(axis=1)
        rows.append(dict(source=tag,mean=n.mean(),minimum=n.min(),maximum=n.max()))
    pd.DataFrame(rows).to_csv(out/"support.csv",index=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,methods))
    results=[load_result(out,k,k,"plain",5) for k in methods]
    nav=pd.concat([r[0] for r in results],axis=1)
    nav.to_csv(out/"nav.csv",index_label="date")
    pd.DataFrame([r[2] for r in results]).to_csv(out/"summary.csv",index=False)
    paired_replays(nav,[(k,"matched") for k in methods if k!="matched"],5).to_csv(out/"paired.csv",index=False)
    orig=pd.read_csv(ROOT/"replay_finance/nav.csv",index_col="date",parse_dates=["date"]).loc[nav.index]
    a=[]
    for tag,m in [("original",orig),("snapshot",nav)]:
        for k in methods:
            a.append(dict(source=tag,model=k,net=m[k].iloc[-1]-1,
                          gain=m[k].iloc[-1]-m.matched.iloc[-1],**paired_net(m[k],m.matched)))
    pd.DataFrame(a).to_csv(out/"versions.csv",index=False)
    (out/"audit.json").write_text(json.dumps(dict(snapshot_sha256=PIN,extra_trading_day_lag=1,
        score_store_sha256=digest(Path("certalpha/score_store.py")),
        files={p.name:digest(p) for p in out.iterdir()}),indent=2))


if __name__=="__main__":
    main()
