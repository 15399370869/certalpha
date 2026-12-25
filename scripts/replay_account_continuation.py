"""Dated historical replay using the original account implementation and source ledgers."""
import argparse,csv,json,hashlib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from replay_account_opening_week import C,O,R,ROOT,actions,digest,read,runtime,save,run_portfolio_execution
from certalpha.forward_market_inputs import price_limits
from certalpha.public_factor_values import PublicFactorEvaluator

RESULT=O/'continuous';RESULT.mkdir(exist_ok=True)
class FrozenPanel(pd.DataFrame):
    """The same read-only field cache used in the original November replay."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        object.__setattr__(self,'_projections',{})
    def __getitem__(self,key):
        if isinstance(key,str) and key in self._projections:return self._projections[key]
        result=super().__getitem__(key)
        if isinstance(key,str) and isinstance(result,pd.DataFrame):self._projections[key]=result
        return result
def parquet_fields(day):
    bundle=read(R/day/'source_bound_bundle.json');p=Path(bundle['panel']['path'])
    if digest(p)!=bundle['panel']['sha256']:raise ValueError('panel digest changed')
    pf=pq.ParquetFile(p); names=pf.schema.names
    for field in ('open','high','low','close','amount','volume','adjustment_factor','listing_date','is_st','is_suspended','is_listed','is_delisted','universe_member','is_one_price_limit_down','is_one_price_limit_up','has_market_row','limit_status_known'):
        cols=[n for n in names if n.startswith("('"+field+"',")]
        frame=pd.read_parquet(p,columns=cols)[field]
        yield field,frame

def prep(end='2026-12-09'):
    for k,h in C['code_sha256'].items():
        if digest(runtime/k)!=h:raise ValueError('runtime mismatch: '+k)
    if end not in C['sessions']:raise ValueError('replay end outside frozen calendar')
    events=actions(end,O);save(RESULT/'actions.json',events)
    signal_days=[d for d in C['sessions'] if '2026-11-03'<=d<end][::C['execution']['rebalance_days']][1:]
    dated_rosters={d:pd.read_csv(O/f'baostock_roster_{d}.csv',dtype=str) for d in signal_days}
    scope=lambda d:set(d.loc[d.code.str.startswith(('sh.60','sh.68','sz.00','sz.30'))&~d.code_name.str.contains('退',na=False),'code'].str[3:])
    reader=defaultdict(list)
    for f in sorted((O/'bars').glob('*.csv')):
        with f.open(encoding='utf8') as fh:
            for row in csv.DictReader(fh):
                if row['code']!=f.stem:raise ValueError(f'wrong instrument {f}')
                reader['rows'].append(row)
    df=pd.DataFrame(reader.pop('rows'));df['code']=df.code.str[3:]
    piv=lambda k:df.pivot(index='date',columns='code',values=k).apply(pd.to_numeric,errors='raise')
    raw={k:piv(k) for k in ('open','high','low','close','volume','amount','preclose','tradestatus','isST')}
    dates=sorted(raw['close'].index); idx=pd.to_datetime(dates)
    if dates!=[d for d in C['sessions'] if '2026-11-04'<=d<=end]:raise ValueError('missing trading session')
    for day in dated_rosters:
        if not scope(dated_rosters[day])<=set(raw['close'].loc[day].dropna().index):raise ValueError('incomplete signal universe '+day)
    roster=read(R/'2026-11-03/roster.json')
    portfolio_roster=ROOT/f'certalpha_runs/factor_forward_accounts_20261103_v1/campaign_455_forward_from_20261120/daily_sources/{end}/current_roster.json'
    if read(portfolio_roster)['day']!=end:raise ValueError('listing source date mismatch')
    # Listing date is immutable; members are chosen using their dated observations.
    listed={r['code']:r['listed_date'] for r in read(portfolio_roster)['roster']}
    listed.update({r['code']:r['listed_date'] for r in roster})
    valid=raw['close'].notna()
    suspended=raw['tradestatus'].eq(0)
    if (valid & ~(raw['isST'].isin([0,1]) & raw['tradestatus'].isin([0,1]))).any().any():raise ValueError('unknown BaoStock state')
    eligible={d:sorted(scope(t)&set(raw['isST'].loc[d][raw['isST'].loc[d].eq(0)&raw['tradestatus'].loc[d].eq(1)].index)) for d,t in dated_rosters.items()}
    save(RESULT/'eligible.json',eligible)
    fields={};warm={}
    for k,frame in parquet_fields('2026-11-03'):
        fields[k]=frame.tail(1)
        if k in ('open','high','low','close','volume','amount','adjustment_factor'):warm[k]=frame.astype(float)
    base=dict((k,f.tail(1)) for k,f in parquet_fields('2026-11-04'))
    codes=sorted(set(raw['close'].columns)|set(fields['close'].columns))
    # CSMAR is the price anchor through Nov 9. Subsequently use observed corporate
    # terms (not future dividends) to extend the total-return price series.
    anchor=base['adjustment_factor'].iloc[-1].reindex(codes)
    cs=pd.read_parquet(ROOT/'data_csmar/TRD_Dalyr/2026_p_uploaded_20261109.parquet')
    cs=cs[cs.Trddt.isin(dates)].set_index(['Trddt','Stkcd'])
    by=defaultdict(list)
    for e in events:by[e['ex_date']].append(e)
    af={};prev=raw['close'].iloc[0].reindex(codes)
    for day in dates:
        if day>'2026-11-04':
            for e in by[day]:
                code=e['instrument']
                if code not in anchor or pd.isna(anchor[code]):continue
                old=prev[code];share=e['split_numerator']/e['split_denominator'];cash=e['cash_dividend_per_share']
                if not old>cash:raise ValueError(f'missing corporate action price {day} {code}')
                anchor[code]*=share*old/(old-cash)
        if day<='2026-11-09':
            v=cs.loc[day];anchor.update(v.Adjprcwd/v.Clsprc)
        newly=raw['close'].loc[day].dropna().index
        for code in newly:
            if pd.isna(anchor[code]) and listed.get(code)==day:anchor[code]=1.
        af[day]=anchor.copy();prev=raw['close'].loc[day].reindex(codes).combine_first(prev)
    adj=pd.DataFrame(af).T;extra={}
    for k in ('open','high','low','close'):extra[k]=raw[k]*adj
    extra.update(amount=raw['amount'].mask(suspended,0),volume=raw['volume'].mask(suspended,0),
                 adjustment_factor=adj,has_market_row=valid,is_suspended=suspended,is_st=raw['isST'].eq(1),
                 universe_member=valid.copy(),is_listed=valid.copy(),is_delisted=valid.copy()&False)
    for d,ro in dated_rosters.items():extra['universe_member'].loc[d]=valid.loc[d]&valid.columns.isin(scope(ro))
    extra['listing_date']=pd.DataFrame([listed]*len(dates),index=dates)
    up=valid.copy()&False;down=up.copy();known=up.copy()
    for day in dates:
        for code in valid.columns[valid.loc[day]]:
            if code not in listed:continue
            if suspended.at[day,code]:known.at[day,code]=True;continue
            if day<='2026-11-09' and (day,code) in cs.index:
                z=cs.loc[(day,code)];hi,lo=z.LimitUp,z.LimitDown
                if pd.isna(hi) or pd.isna(lo):
                    hi,lo,_=price_limits(code,day,listed[code],C['sessions'],raw['preclose'].at[day,code])
            else:
                hi,lo,_=price_limits(code,day,listed[code],C['sessions'],raw['preclose'].at[day,code])
            h=raw['high'].at[day,code];l=raw['low'].at[day,code]
            if hi is not None and (h>hi+.011 or l<lo-.011):continue
            known.at[day,code]=True
            up.at[day,code]=hi is not None and l==h and abs(h-hi)<.005
            down.at[day,code]=lo is not None and l==h and abs(h-lo)<.005
    extra.update(limit_status_known=known,is_one_price_limit_up=up,is_one_price_limit_down=down)
    for k in fields:
        tail=extra[k].reindex(columns=codes);tail.index=idx
        fields[k]=pd.concat([fields[k],base[k],tail.iloc[1:]]).reindex(columns=codes)
        fields[k].to_pickle(RESULT/(k+'.pkl'))
    for k in warm:warm[k].to_pickle(RESULT/('history_'+k+'.pkl'))
    print('prepared',len(codes),len(dates),flush=True)

def scores():
    # Public evaluator uses pointwise and trailing operators. Reuse its series,
    # applying the historical eligibility mask only at the signal close.
    eligible=read(RESULT/'eligible.json')
    fields={}
    for k in ('open','high','low','close','volume','amount','adjustment_factor'):
        a=pd.read_pickle(RESULT/('history_'+k+'.pkl'));b=pd.read_pickle(RESULT/(k+'.pkl'));fields[k]=pd.concat([a,b.iloc[1:]]).astype(float)
    fields['vwap']=fields['amount']/fields['volume'].replace(0,np.nan)*fields['adjustment_factor']
    evaluator=PublicFactorEvaluator(fields);score_dir=RESULT/'signals';score_dir.mkdir(exist_ok=True)
    from certalpha.orchestrator import compile_expression
    from certalpha.spec import FactorSpec
    panel=None
    for n,f in enumerate(C['factors']):
        out=score_dir/(f['id']+'.json')
        if out.exists():continue
        if f['kind']=='public':v=evaluator.evaluate(f['expression'])
        else:
            if panel is None:panel=pd.concat({k:fields[k] for k in fields if k!='vwap'},axis=1)
            spec=FactorSpec(factor_id=f['id'],hypothesis='Frozen source factor',economic_rationale='Preserve source manifest hypothesis; no outcome-driven change',expression=f['expression'])
            v=compile_expression(spec,panel)(panel)
        result={}
        for day,names in eligible.items():
            row=(v.loc[pd.Timestamp(day)].reindex(names)*f['direction']).replace([np.inf,-np.inf],np.nan).dropna()
            top=sorted(row.items(),key=lambda x:(-x[1],x[0]))[:30]
            if len(top)!=30:raise ValueError('insufficient signals '+f['id']+' '+day)
            result[day]=[str(code) for code,_ in top]
        save(out,result)
        if n%25==0:print('signals',n,flush=True)

def execute(start,stop):
    dest=RESULT/'journals';dest.mkdir(exist_ok=True)
    fields={p.stem:pd.read_pickle(p) for p in RESULT.glob('*.pkl') if not p.name.startswith('history_')}
    hist={k:pd.read_pickle(RESULT/('history_'+k+'.pkl')).iloc[:-1].tail(21) for k in ('close','adjustment_factor','amount','volume')}
    events=read(RESULT/'actions.json');errs={}
    for n,f in enumerate(C['factors'][start:stop],start):
        ident=f['id'];out=dest/(ident+'.json')
        if out.exists():continue
        try:
            initial=read(R/'historical_ledger'/(ident+'.json'))['journal'];targets=read(RESULT/'signals'/(ident+'.json'))
            targets['2026-11-03']=[t['instrument'] for t in sorted(initial['days'][0]['targets'],key=lambda t:t['rank'])]
            codes=sorted(set(c for t in targets.values() for c in t));p=pd.concat({k:v.reindex(columns=codes) for k,v in fields.items()},axis=1)
            p=FrozenPanel(p)
            p.attrs['universe_coverage']=dict(membership_complete=True,scope='full dated market signals; execution targets with carry')
            h=pd.concat({k:v.reindex(columns=codes) for k,v in hist.items()},axis=1)
            scores=pd.DataFrame(np.nan,index=p.index,columns=codes)
            for day,ts in targets.items():
                for i,c in enumerate(ts):scores.at[pd.Timestamp(day),c]=30-i
            res=run_portfolio_execution(scores,p,corporate_actions=[e for e in events if e['instrument'] in codes],history_panel=h,
                protocol_ref=C['protocol_ref'],protocol_registry_path=str(R/'historical_contract/registry.json'),**C['execution'])
            j=res['trade_journal'];assert j['complete'] and len(j['daily'])==len(p)-1,'incomplete daily ledger'
            assert j['daily'][0]==initial['daily'][0] and j['days'][0]['positions_end']==initial['days'][0]['positions_end'],'Nov4 baseline mismatch'
            save(out,dict(account=ident,scope='historical_replay',formal_forward_evidence=False,journal=j,
                          summary=res['summary'],cost_detail=res['cost_detail'],portfolio=res['portfolio'],factor_ic=res['factor_ic']))
        except Exception as e:errs[ident]=f'{type(e).__name__}: {e}'
        if n%30==0:print('account',n,'errors',len(errs),list(errs.values())[-1:],flush=True)
    save(dest/f'errors_{start}_{stop}.json',errs)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prep','scores','execute'));parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=455);a=parser.parse_args()
    if a.stage=='execute':execute(a.start,a.stop)
    else:globals()[a.stage]()
