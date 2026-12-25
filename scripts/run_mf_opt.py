"""Research-only cash execution tests. No writes to the live accounts."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse
import gzip
import json

import numpy as np
import pandas as pd
from certalpha.score_store import read_scores, write_scores

from certalpha.mf_opt import BufferAllocator, financial_scores, paired_replays
from certalpha.mf_cost_study import relative
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.trade_journal import validate_journal
from scripts.prepare_mf_opt import BASE, ROOT, START, END, checked_base, read, digest
from scripts.run_mf_cost_study import POLICY, REGISTRY

PRIMARY = BASE.parent/"primary"
RULES = dict(plain=BufferAllocator(30,0), buffer=BufferAllocator(45,0),
             band=BufferAllocator(30,.005), both=BufferAllocator(45,.005))


def base_scores():
    path = PRIMARY/"scores.parquet"
    hashes = read(PRIMARY/"run.json")["files"]
    if digest(path)!=hashes[str(path)] or digest(BASE/"manifest.json")!=hashes[str(BASE/"manifest.json")]:
        raise ValueError("baseline drift")
    old = read_scores(path)
    return {k:old[k] for k in ["manual","industry"]}


def replay(job):
    root, name, source, rule, step = job
    path = root/f"{name}.json.gz"
    score = read_scores(root/"scores.parquet", source)
    panel = checked_base()
    first = panel.index.get_loc(START)
    book = panel.iloc[first:]
    book = book.iloc[:((len(book)-1)//step)*step+1]
    book.attrs["universe_coverage"] = read(BASE/"pit.json")["universe_coverage"]
    events = [r for r in read(BASE/"actions.json")["rows"]
              if book.index[0]<pd.Timestamp(r["ex_date"])<=book.index[-1]]
    allocator = RULES[rule]
    policy = dict(POLICY,rebalance_days=step)
    result = run_portfolio_execution(score.loc[book.index[:-1:step]].reindex(book.index),book,
        history_panel=panel.iloc[first-20:first],corporate_actions=events,
        protocol_registry_path=str(REGISTRY),**policy,target_allocator=allocator,
        allocation_identity=dict(algorithm="rank_buffer_v1", **asdict(allocator)))
    ev = result["execution_evidence"]
    if result["execution_data_quality"]["problems"] or ev["state_uncertainties"] or ev["state_conflicts"]:
        raise ValueError("blocked execution states")
    with gzip.open(path,"wt",encoding="utf8",compresslevel=2) as file:
        json.dump(result,file,ensure_ascii=False,default=str)
    print("finished",name,result["summary"]["net_return"],flush=True)


def load_result(path, name, source, rule, step):
    with gzip.open(path/f"{name}.json.gz","rt",encoding="utf8") as file:
        result=json.load(file)
    journal = result["trade_journal"]
    validate_journal(journal)
    days = pd.DataFrame(journal["daily"])
    nav = pd.Series(np.r_[journal["initial_cash_cents"],days.equity_cents]/journal["initial_cash_cents"],
                    index=pd.to_datetime([journal["initial_date"],*days.date]),name=name)
    bench = pd.read_csv(BASE/"benchmark.csv",parse_dates=["date"],index_col=0).iloc[:,0].loc[:nav.index[-1]]
    if not nav.index.equals(bench.index):
        raise ValueError("benchmark gap")
    s = result["summary"]
    trades = pd.DataFrame(journal["trades"])
    amounts = trades.fill_qty*trades.ref_price_cents
    fee = trades[["commission_cents","stamp_tax_cents","slippage_cents","impact_cents"]].sum().sum()
    np.testing.assert_allclose([s["turnover"],result["cost_detail"]["total_cny"],s["net_return"]],
        [amounts.sum()/journal["initial_cash_cents"],fee/100,nav.iloc[-1]-1],rtol=0,atol=1e-9)
    decisions=result["allocation"]["decisions"]
    history=[]
    targets = [day["targets"] for day in journal["days"] if day["targets"]]
    if len(decisions)!=len(nav.index[:-1:step]) or len(decisions)!=len(targets):
        raise ValueError("rebalance mismatch")
    last = set()
    for row, executed, day in zip(decisions,targets,nav.index[:-1:step]):
        w = row["weights"]
        d = row["diagnostics"]
        if (str(day.date())!=row["date"] or w!={t["instrument"]:t["weight"] for t in executed}
                or len(w)!=30 or not np.isclose(sum(w.values()),1)
                or any(w[c]!=d["previous"][c] for c in d["locked"])):
            raise ValueError("target mismatch")
        history.append(dict(name=name,date=day,extra_held=d["outside_top"],locks=len(d["locked"]),
            releases=len(d["released"]),small_changes=len(d["sub_band_changes"]),
            replaced=len(set(w)-last) if last else np.nan,max_weight=max(w.values())))
        last = set(w)
    log = pd.DataFrame(history)
    return nav, log, dict(name=name,source=source,rule=rule,step=step,periods=len(log),
        start=nav.index[0],end=nav.index[-1],gross=s["gross_return"],net=s["net_return"],
        **relative(nav,bench),mdd=(nav/nav.cummax()-1).min(),turnover=s["turnover"],
        cost=fee/100,fills=len(trades),unfilled=s["unfilled_weight"],cash=s["cash_weight"],
        avg_replaced=log.replaced.mean(),locks=log.locks.sum(),releases=log.releases.sum(),
        small_changes=log.small_changes.sum(),max_weight=log.max_weight.max())


def study(group, root, workers):
    scores=base_scores()
    if group=="finance":
        src=root/"finance.parquet"
        if digest(src)!=read(root/"finance.json")["file_sha256"]:
            raise ValueError("financial source drift")
        scores=financial_scores(scores["manual"],checked_base(),pd.read_parquet(src))
        tasks=[(s,s,"plain",5) for s in scores]
        pairs=[(s,"matched") for s in scores if s!="matched"]
    elif group=="ten":
        tasks=[(s,s,"plain",10) for s in scores]
        pairs=[("industry","manual")]
    else:
        tasks=[(s+"_"+r,s,r,5) for r in RULES for s in scores]
        pairs=[(s+"_"+r,s+"_plain") for s in scores for r in ("buffer","band","both")]
        pairs += [(s+"_both",s+"_buffer") for s in scores]+[("industry_plain","manual_plain")]
    out=root/("replay_"+group)
    out.mkdir(parents=True,exist_ok=False)
    write_scores(out/"scores.parquet", scores)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(replay,[(out,*task) for task in tasks]))
    items=[load_result(out,*task) for task in tasks]
    nav=pd.concat([r[0] for r in items],axis=1)
    if group=="turnover":
        old=pd.read_csv(PRIMARY/"nav.csv",index_col="date",parse_dates=["date"])
        for s in scores:
            np.testing.assert_allclose(nav[s+"_plain"],old[s],rtol=0,atol=1e-12)
    nav.to_csv(out/"nav.csv",index_label="date")
    pd.concat([r[1] for r in items]).to_csv(out/"decisions.csv",index=False)
    pd.DataFrame([r[2] for r in items]).to_csv(out/"summary.csv",index=False)
    paired_replays(nav,pairs,tasks[0][-1]).to_csv(out/"paired.csv",index=False)
    files = [Path(__file__),Path("certalpha/mf_opt.py"),Path("certalpha/score_store.py"),REGISTRY,BASE/"manifest.json",
             PRIMARY/"run.json",*out.iterdir()]
    if group=="finance":
        files += [root/"finance.json",root/"finance.parquet"]
    (out/"audit.json").write_text(json.dumps({str(p):digest(p) for p in files},indent=2))
    print("verified",group,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["turnover","ten","finance"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    study(args.group,args.root,args.workers)
