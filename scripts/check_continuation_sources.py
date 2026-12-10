"""Cross-check archived unadjusted closes, and replay the first new signal without later bars."""
from replay_account_continuation import O,RESULT,C,ROOT,read,save,pd,np,PublicFactorEvaluator
from pathlib import Path
import csv

def checks():
    raw=ROOT/'certalpha_runs/factor_forward_accounts_20261103_v1/campaign_455_forward_from_20261120/dated_sources/2026-12-09/latest.json'
    archive=read(raw);lookup=archive['selected'];compared=0;diffs=[];absent=0
    for f in (O/'bars').glob('*.csv'):
        code=f.stem[3:]
        if code not in lookup:absent+=1;continue
        p=Path(lookup[code])/'raw.parquet';df=pd.read_parquet(p,columns=['date','close']).set_index('date')
        for row in csv.DictReader(f.open(encoding='utf8')):
            day=row['date']
            if row['tradestatus']!='1':continue
            if day not in df.index:absent+=1;continue
            value=float(df.at[day,'close']);matched=abs(value-float(row['close']))<=.005
            compared+=1
            if not matched:diffs.append(dict(code=code,date=day,baostock=row['close'],hithink=value))
    save(O/'close_crosscheck.json',dict(comparison='raw close on dated trading rows',compared=compared,unpaired=absent,disagreements=diffs))
    print('closes compared',compared,'disagreements',len(diffs),flush=True)
    day='2026-11-10';eligible=read(RESULT/'eligible.json')[day];fields={}
    for k in ('open','high','low','close','volume','amount','adjustment_factor'):
        a=pd.read_pickle(RESULT/('history_'+k+'.pkl'));b=pd.read_pickle(RESULT/(k+'.pkl')).loc[:day];fields[k]=pd.concat([a,b.iloc[1:]])
    fields['vwap']=fields['amount']/fields['volume'].replace(0,np.nan)*fields['adjustment_factor'];ev=PublicFactorEvaluator(fields)
    panel=None;diff=[]
    for f in C['factors']:
        if f['kind']=='public':v=ev.evaluate(f['expression']).iloc[-1]
        else:
            from certalpha.orchestrator import compile_expression
            from certalpha.spec import FactorSpec
            if panel is None:panel=pd.concat({k:v for k,v in fields.items() if k!='vwap'},axis=1)
            spec=FactorSpec(factor_id=f['id'],hypothesis='Frozen source factor',economic_rationale='Preserve source manifest hypothesis; no outcome-driven change',expression=f['expression'])
            v=compile_expression(spec,panel)(panel).iloc[-1]
        ranked=sorted((v.reindex(eligible)*f['direction']).replace([np.inf,-np.inf],np.nan).dropna().items(),key=lambda v:(-v[1],v[0]))[:30]
        if [k for k,_ in ranked]!=read(RESULT/'signals'/(f['id']+'.json'))[day]:diff.append(f['id'])
    save(O/'prefix_check.json',dict(day=day,checked=len(C['factors']),mismatched=diff))
    if diff:raise ValueError(f'{len(diff)} changed Top30 lists on prefix rerun')
if __name__=='__main__':checks()
