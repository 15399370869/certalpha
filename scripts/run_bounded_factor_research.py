"""Local autoresearch-style factor campaign. Run from any directory, new output only."""
import argparse,csv,hashlib,html,json,os,sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.branch_memory import window_edit
from certalpha.bounded_factor_research import Policy,compare,run
from certalpha.search_evidence_journal import digest
from certalpha.holdout import MINING_END
from run_branch_ablation import P,H,FAMILIES,load,score,simulation,daily_rank_ic,build_fwd_returns

POLICY=Policy()
PROTOCOL=dict(schema='certalpha.bounded-factor-research/v1',policy=asdict(POLICY),
    search=['2019-01-01','2020-12-31'],audit=['2021-01-01','2021-12-31'],
    warmup='120 calendar days before each period, discard warmup scores',
    source=P.name,universe='CSMAR daily members, code modulo 17 equals zero',
    editable='one reversal lookback only',fixed_model='0.5 rank trend(60) + 0.5 rank reversal(w)',
    top_k=20,horizon=5,buy_cost=.0003,sell_cost=.0013,entry='next open',exit='fifth close',
    unavailable_entry='cash',unavailable_exit='cycle unavailable; paired complete cycles only',
    keep='both root and incumbent mean paired net gains >=5 bp per cycle; positive raw signed candidate RankIC, loss <=0.0025 against both',
    audit_authority='historical development diagnostic only, no selection or admission')
def dump(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    m={r['rel']:r['sha256'] for r in json.loads((P/'manifest.json').read_text('utf8'))['files']}
    keys=['close','open','volume','universe_member','is_tradable','flag_limit_up','flag_limit_down']; out={}
    for k in keys:
        rel='panel_train/'+k+'.parquet';out[rel]=sha(P/rel)
        if out[rel]!=m[rel]:raise ValueError('data fingerprint mismatch: '+rel)
    return out
def evaluator(start,end):
    if end>MINING_END or start>end:raise ValueError('invalid development dates')
    dates=str((pd.Timestamp(start)-pd.Timedelta(days=120)).date())
    d=load(dates,end);ix=d['close'].loc[start:end].index
    if len(ix)<100 or ix[-1]>pd.Timestamp(end):raise ValueError('invalid data window')
    sliced={k:v.loc[ix] for k,v in d.items()};y=build_fwd_returns(sliced['close'],H,sliced['open'])
    base=score(d,'trend',60).loc[ix];schedule=pd.Index([str(ix[i])[:10] for i in range(0,len(ix)-H,H)])
    @lru_cache(None)
    def ev(w):
        signal=score(d,'reversal',w).loc[ix];net,_,_=simulation((signal+base)/2,sliced,y)
        return dict(ic=daily_rank_ic(signal,y).dropna(),net=net,schedule=schedule)
    return ev
def report(out,events,summary):
    rows=[r for r in events if r['kind']=='decision'];cols=['trial','parent','window','status','reason','incumbent','n_pairs','n_scheduled','parent_net_delta','root_net_delta','child_ic']
    with (out/'results.tsv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,delimiter='\t',extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    reasons={'net_gain_below_minimum':'成本后增量未达到门槛','ic_guard_failed':'RankIC 条件未满足',
        'development_thresholds_met':'探索段达到保留条件','too_few_common_observations':'配对观测不足','different_ic_dates':'IC 日期不一致'}
    def bp(v):return '—' if v is None else f'{v*10000:+.2f}'
    body=[]
    for row in rows:
        cells=[row['trial'],row.get('parent','—'),row['window'],row['status'],row.get('n_pairs','—'),
               bp(row.get('parent_net_delta')),reasons.get(row.get('reason'),row.get('reason','起始基线'))]
        body.append('<tr>'+''.join('<td>'+html.escape(str(cell))+'</td>' for cell in cells)+'</tr>')
    audit=summary['audit']
    conclusion=('未更换父版本' if audit['status']=='unchanged_baseline' else
                '复核期达到同一组门槛' if audit['status']=='keep' else '复核期未达到保留门槛')
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>因子迭代实验记录</title><style>body{{font:16px/1.7 system-ui;max-width:900px;margin:4vh auto;padding:1rem;color:#173147}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #ccd8da;padding:6px}}h1{{font-size:1.8rem}}section{{overflow-x:auto}}strong{{color:#174f58}}</style><h1>因子迭代实验记录</h1><p>2019–2020 年探索，2021 年历史复核。初始窗口为 {POLICY.baseline} 日，探索期结束时为 {summary['incumbent']} 日。</p><h2>每次只改变反转窗口</h2><section><table><tr><th>轮次</th><th>父窗口</th><th>试验窗口</th><th>决定</th><th>配对周期</th><th>相对父版本净增量（基点）</th><th>依据</th></tr>{''.join(body)}</table></section><p>keep 表示下一轮沿该版本继续，discard 表示下一轮仍从原父版本出发。每期 5 个交易日，1 基点为 0.01 个百分点。</p><h2>冻结后的复核</h2><p><strong>{conclusion}</strong>。相对原始基线的平均五日成本后增量为 {bp(audit.get('root_net_delta'))} 基点，配对 {audit['n_pairs']} / {audit['n_scheduled']} 期。</p><p>CSMAR 开发面板按代码模 17 取固定子集并按日应用成员条件。因子与固定 60 日趋势信号各占一半。固定前 20 只等权，买卖成本分别为 3、13 基点。无法确认退出的周期不进入配对估计；剩余日期可能有选择偏差。历史复核期在以前的研究中已用过，不构成独立前向结果。此页只读，不影响模拟账户。</p></html>"""
    (out/'report.html').write_text(page,'utf8')
def main(out,proposer="nearest"):
    out.mkdir(parents=True,exist_ok=False)
    code=[Path(__file__),ROOT/'scripts/run_branch_ablation.py']+[ROOT/'certalpha'/s for s in ('bounded_factor_research.py','branch_memory.py','panel_loader.py','prescreen.py','holdout.py','search_evidence_journal.py','bounded_research_verify.py','bounded_agent_proposer.py')]
    contract=dict(PROTOCOL,proposer=proposer,inputs=inputs(),code={str(p.relative_to(ROOT)):sha(p) for p in code},runtime=dict(python=sys.version,pandas=pd.__version__))
    dump(out/'protocol.json',contract);events=[];tail=digest(contract)
    from certalpha.bounded_agent_proposer import AgentProposer
    agent=AgentProposer(sys.stdin,sys.stdout) if proposer=='stdio' else None
    def emit(kind,data):
        nonlocal tail
        row=dict(kind=kind,**data,previous=tail,utc=datetime.now(timezone.utc).isoformat());tail=digest(row);row['sha256']=tail
        with (out/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        events.append(row)
        if agent:agent.record(kind,data)
    expr=FAMILIES['reversal'].format
    def describe(p,c):
        edit=window_edit(expr(p),expr(c))
        if agent:return dict(edit=edit,formula=expr(c),hypothesis=agent.plan['hypothesis'],falsifier=agent.plan['falsifier'])
        return dict(edit=edit,formula=expr(c),hypothesis='change reversal horizon to improve paired five-session net return',falsifier='do not retain if either paired improvement is below 5 bp or the signed IC guard fails')
    try:
        incumbent=run(POLICY,evaluator(*PROTOCOL['search']),emit,describe,**({'proposer':agent} if agent else {}))
    except Exception as exc:
        emit('aborted',dict(reason=type(exc).__name__))
        raise
    emit('freeze',dict(incumbent=incumbent,formula=expr(incumbent)))
    check=evaluator(*PROTOCOL['audit']);r=check(POLICY.baseline)
    status,reason,stats=compare(POLICY,r,r,check(incumbent))
    audit=dict(status='unchanged_baseline' if incumbent==POLICY.baseline else status,reason=reason,**stats)
    emit('audit',audit)
    summary=dict(incumbent=incumbent,audit=audit,tail_sha256=tail,spent=POLICY.budget,external_calls=0,pool_admitted=False)
    dump(out/'summary.json',summary)
    from certalpha.bounded_research_verify import verify
    dump(out/'verification.json',verify(out))
    report(out,events,summary);print(json.dumps(summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--proposer',choices=['nearest','stdio'],default='nearest');args=ap.parse_args();main(args.out.resolve(),args.proposer)
