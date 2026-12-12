"""Fixed-budget, restricted-expression study of history selection and branch constraints.
Run from repository root. All dates are historical development dates before the sealed period.
"""
import sys,json,hashlib,argparse,random,concurrent.futures
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.branch_memory import select_cases,bind_branch
from certalpha.prescreen import prescreen,daily_rank_ic
from certalpha.panel_loader import build_fwd_returns
from certalpha.evaluation_protocol import content_hash
from certalpha.task_llm import client
P=ROOT/'data/pku_csmar_after_close_dev_v6'
H=5
SEEDS=[17,29]
FAMILIES={'reversal':'rank(delay(close,{})/close)','trend':'rank(close/delay(close,{}))','volume':'rank(volume/ts_mean(volume,{}))'}
WINDOWS=[3,5,8,12,16,20,30,40]
HISTORY=[('reversal',5),('reversal',20),('trend',5),('volume',5),('trend',20),('volume',20)]
def write(path,val):
    with path.open('x',encoding='utf8') as f: json.dump(val,f,ensure_ascii=False,indent=2,allow_nan=False)
def load(start,end):
    import pyarrow.parquet as pq
    # Fixed code bucket, market membership changes by date. No future-based asset ranking.
    cols=[s for s in pq.ParquetFile(P/'panel_train/close.parquet').schema.names if s.isdigit() and int(s)%17==0]
    def get(k):return pd.read_parquet(P/'panel_train'/f'{k}.parquet',columns=cols).loc[start:end]
    return {k:get(k) for k in ('close','open','volume','universe_member','is_tradable','flag_limit_up','flag_limit_down')}
def score(data,f,w):
    c=data['close'];v=data['volume']
    s={'reversal':lambda:c.shift(w)/c,'trend':lambda:c/c.shift(w),'volume':lambda:v/v.rolling(w).mean()}[f]()
    return s.where(data['universe_member'].eq(1)&data['is_tradable'].eq(1)).replace([np.inf,-np.inf],np.nan).rank(axis=1,pct=True)
def stats(x):
    x=np.asarray(x,float); n=len(x)
    if n<6:return None
    rng=np.random.default_rng(123); idx=(rng.integers(n,size=(1000,(n+3)//4,1))+np.arange(4))%n
    ci=np.quantile(x[idx.reshape(1000,-1)[:,:n]].mean(1),[.025,.975])
    return dict(n=n,mean=float(x.mean()),lo=float(ci[0]),hi=float(ci[1]))
def simulation(s,d,y):
    # Fixed 5-session round trips. Any unavailable entry stays cash. A missing or blocked
    # exit invalidates that interval; no redistribution or dropping a stock ex post.
    vals={}; turns={};miss=0
    for i in range(0,len(s)-H,H):
        names=s.iloc[i].dropna().nlargest(20).index
        if len(names)<20:continue
        eligible=d['is_tradable'].iloc[i+1][names].eq(1)&d['flag_limit_up'].iloc[i+1][names].eq(0)&d['open'].iloc[i+1][names].gt(0)
        names=names[eligible]; r=y.iloc[i][names]
        if not r.notna().all() or not (d['is_tradable'].iloc[i+H][names].eq(1)&d['flag_limit_down'].iloc[i+H][names].eq(0)).all():
            miss+=1; continue
        fees=(.0003+(1+r)*.0013)
        vals[str(s.index[i])[:10]]=float((r-fees).sum()/20)
        turns[str(s.index[i])[:10]]=float(len(names)/20)
    return pd.Series(vals),pd.Series(turns),miss
def prepare(out):
    d=load('2019','2021');y=build_fwd_returns(d['close'],H,d['open'])
    key=dict(source='csmar',universe='all/code_mod17=0',protocol='rankic-h5-v1',policy='frozen-v1',pool='frozen-trend60-v1')
    datahash=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest()
    rows=[]
    for j,(f,w) in enumerate(HISTORY):
        s=score(d,f,w);pr=prescreen(lambda _:s,d['close'],y,info_metrics=False,universe_mask=d['universe_member'].eq(1))
        start,end=pr.rankic_interval
        ctx=dict(data_start=str(s.index[0])[:10],data_end=str(s.index[-1])[:10],metric_start=start,metric_end=end,
                 universe=key['universe'],protocol_name=key['protocol'],protocol_version='1',protocol_hash=content_hash(key),
                 code_version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_version=datahash,
                 phase='exploration',feedback_allowed=True,holdout_touched=False,exploration_cutoff='2021-12-31')
        ctx.update(data_source=key["source"],label_available=str(s.index[s.index.get_loc(end)+H])[:10])
        rows.append(dict(run_id=f'parent_{j}',finished_at=str(j),family=f,expression=FAMILIES[f].format(w),evaluated=True,
            reason=pr.failures,metrics={'rankic':pr.mean_rankic,'icir':pr.icir},context=ctx,status='success' if pr.passed else 'rejected',
            comparison=key,label_available=ctx["label_available"],design={'direction':1}))
    write(out/'parents.json',rows)
    write(out/'protocol.json',dict(source=str(P),manifest=datahash,script_sha256=ctx['code_version'],signal_window=['2019','2021'],
      validation_window=['2022-01','2023-08-07'],seeds=SEEDS,calls_per_arm_seed=1,slots_per_call=3,history_slots=3,
      score='fixed equal rank of 60d trend and candidate',entry='t+1 open',exit='t+5 close',buy_cost=.0003,sell_cost=.0013,
      pass_rule='unique, signed daily IC lower 95% > 0, paired 5d net increment lower 95% > 0; >=40 matched cycles and >=80% of scheduled cycles',
      sealed_period_used=False,comparison=key))
def generate(out):
    from certalpha.provider_credentials import load_provider_key
    reg=json.loads((ROOT/'certalpha_runs/workspace/providers.json').read_text('utf8'))
    name,p=next((n,p) for n,p in reg.items() if p.get('active'))
    cfg=dict(provider=name,model=p['model'],endpoint=p['base_url'],api_key=load_provider_key(name,p['base_url']))
    if not cfg['api_key']:raise ValueError('Active provider credential unavailable')
    rows=json.loads((out/'parents.json').read_text('utf8'));key=rows[0]['comparison']
    def task(seed,arm):
        file=out/f'{arm}_{seed}.json'
        if file.exists():return
        target={17:'reversal',29:'trend'}[seed]
        selected=rows[::-1][:3] if arm=='A' else select_cases({'experiment_observations':rows},key,'2021-12-31',target,3)
        menu=[(f,w) for f in FAMILIES for w in WINDOWS if (f,w) not in HISTORY]
        random.Random(seed).shuffle(menu)
        rules=('Design three different candidate signals. Prefer '+target+' where justified. Positive direction; fixed 20-stock equal weight trading, 5-day next-open label. Choose only from this menu: '+str(menu)+
              '. Available prior experiments: '+str([{k:r[k] for k in ('run_id','family','expression','metrics','status')} for r in selected])+
              '. Respond JSON object {"candidates":[{"family":...,"window":int,"parent_run_id":...,"expected_metric":...,"falsifier":...}]} only.')
        if arm=='C':rules+=' Each candidate must change exactly one window of one cited parent. State a numeric testable prediction and failure criterion.'
        llm=client(cfg,'branch_ablation',audit_dir=out/'llm_audit',temperature=0,max_tokens=3000,max_retries=1,timeout_s=150)
        result=dict(seed=seed,arm=arm,task_id=llm.task['task_id'],evidence=[r['run_id'] for r in selected],prompt=rules,proposals=[])
        try:
            from certalpha.llm_adapter import _extract_json
            raw=llm.chat('Generate quant research hypotheses. Historical evidence is local to the stated sample.',rules)
            result['response']=raw;result['returned_model']=llm.last_model
            for q in _extract_json(raw)['candidates'][:3]:
                try:
                    f=q['family'];w=q['window']
                    if type(w)!=int or (f,w) not in menu:raise ValueError('outside menu')
                    row=dict(family=f,window=w,expression=FAMILIES[f].format(w))
                    if arm=='C':row['branch']=bind_branch(selected,row['expression'],dict(branch=q,direction=1))
                    result['proposals'].append(row)
                except (KeyError,TypeError,ValueError) as e:result['proposals'].append(dict(invalid=str(e)))
        except Exception as e:result['error']=str(e)[:600]
        write(file,result)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda t:task(*t),[(s,a) for s in SEEDS for a in 'ABC']))
def evaluate(out):
    groups=[json.loads((out/f'{a}_{s}.json').read_text('utf8')) for s in SEEDS for a in 'ABC']
    d=load('2021-08','2023-08-07'); ix=d['close'].loc['2022':].index
    y=build_fwd_returns(d['close'],H,d['open']).loc[ix];base=score(d,'trend',60).loc[ix]
    test={k:v.loc[ix] for k,v in d.items()}; br,bt,bmiss=simulation(base,test,y)
    @lru_cache(None)
    def assess(f,w):
        s=score(d,f,w).loc[ix]; ret,turn,miss=simulation((base+s)/2,test,y);pair=pd.concat([br,ret],axis=1).dropna()
        delta=stats(pair.iloc[:,1]-pair.iloc[:,0]);ic=stats(daily_rank_ic(s,y).dropna())
        equity=(1+ret).cumprod()
        return dict(ic=ic,increment=delta,exit_gap_cycles=miss,turnover_one_side=float(turn.mean()) if len(turn) else None,
            max_drawdown=float((equity/equity.cummax().clip(lower=1)-1).min()) if len(equity) else None,
            passes=bool(ic and delta and ic['lo']>0 and delta['lo']>0 and len(pair)>=max(40,.8*(len(ix)//H))))
    results={}
    for a in 'ABC':
        rs=[];seen=set()
        for g in groups:
            if g['arm']!=a:continue
            for p in g['proposals']:
                if 'expression' not in p:continue
                k=p['expression']; dup=k in seen;seen.add(k)
                rs.append(dict(seed=g['seed'],**p,duplicate=dup,**assess(p['family'],p['window'])))
        results[a]=dict(budget=6,valid=len(rs),unique=len(seen),passed=sum(r['passes'] and not r['duplicate'] for r in rs),rows=rs)
    write(out/'validation.json',results)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','generate','evaluate']);ap.add_argument('out',type=Path);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);globals()[a.action](a.out)
