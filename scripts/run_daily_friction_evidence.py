"""Replay a preserved development pilot across predeclared friction scenarios.

Existing scores and pool are retained to isolate execution sensitivity. This
does not fix that pilot's incomplete pool or corporate-action assumptions.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.strict_execution_inputs import compare_execution_journals
from certalpha.execution_verification import compare_report
from certalpha.dividend_tax import TAX_POLICY
from certalpha.evaluation_protocol import content_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',required=True);p.add_argument('--output',required=True)
    a=p.parse_args(); pilot=Path(a.pilot); out=Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        with (out/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
    try:
        files=[pilot/n for n in ['execution_panel.parquet','signals/B_equal.parquet','signals/D_ridge.parquet',
                                'corporate_actions.json','execution_registry.json','00_frozen_plan.json']]
        for path in files[:3]:
            dates=pd.DatetimeIndex(pd.read_parquet(path,columns=[]).index)
            if dates.empty or dates.max()>=pd.Timestamp('2026-10-27'):raise ValueError('forward access prohibited')
        panel=pd.read_parquet(files[0]); candidate=pd.read_parquet(files[2]);baseline=pd.read_parquet(files[1])
        if not candidate.index.equals(baseline.index) or not candidate.columns.equals(baseline.columns):
            raise ValueError('paired scores must have identical axes')
        rawfiles=[f for f in sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('*.parquet'))
                  if f.name[:4].isdigit() and panel.index.min().year<=int(f.name[:4])<=panel.index.max().year]
        fields=['Stkcd','Trddt','LimitUp','LimitDown','PreClosePrice']
        raw=pd.concat([pd.read_parquet(f,columns=fields) for f in rawfiles],ignore_index=True)
        raw['date']=pd.to_datetime(raw.Trddt)
        raw=raw[raw.Stkcd.isin(candidate.columns)&raw.date.between(panel.index.min(),panel.index.max())]
        if raw.duplicated(['date','Stkcd']).any():raise ValueError('conflicting daily source rows')
        for field,col in [('price_limit_up','LimitUp'),('price_limit_down','LimitDown'),('opening_reference_price','PreClosePrice')]:
            wide=raw.pivot(index='date',columns='Stkcd',values=col).reindex(index=panel.index,columns=candidate.columns)
            for c in candidate.columns:panel[field,c]=wide[c]
        scenarios={'ticks_0':{'extra_ticks':0},'ticks_1':{'extra_ticks':1},'ticks_2':{'extra_ticks':2},
                   'ticks_1_capacity_10pct_gap_3pct':{'extra_ticks':1,'capacity_fraction':.1,'max_buy_gap':.03}}
        plan=json.loads(files[-1].read_text(encoding='utf8'))
        kwargs={**plan['execution'],'protocol_registry_path':str(files[4]),
                'corporate_actions':json.loads(files[3].read_text(encoding='utf8'))['rows']}
        root=Path(__file__).resolve().parents[1]
        code=sorted((root/'certalpha').glob('*.py'))+[Path(__file__)]
        bound=files+rawfiles+code
        manifest={'schema':'certalpha.daily-friction-development/v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
            'scenarios':scenarios,'candidate':'saved D_ridge development pilot', 'baseline':'saved B_equal development pilot; not a formally accepted baseline',
            'pool_scope':'preserved historical pilot pool, known incomplete; not full CSI300',
            'corporate_actions':'preserved legacy event scenario; unknown zero legs and tax/settlement not certified',
            'account_comparison':'separate equal initial funding, same engine and constraints; no shared cash between alternatives',
            'independent_evaluation':False,'formal_evaluation_authorized':False,
            'files_sha256':{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in bound}}
        manifest['sha256']=content_hash(manifest);save('manifest.json',manifest)
        save('tax_policy.json',{**TAX_POLICY,'sha256':content_hash(TAX_POLICY)})
        summaries=[]
        for name,config in scenarios.items():
            pair={}
            for role,scores in [('candidate',candidate),('baseline',baseline)]:
                result=run_portfolio_execution(scores,panel,daily_stress=config,**kwargs)
                pair[role]=result['trade_journal']
                save(name+'_'+role+'_journal.json',pair[role])
                save(name+'_'+role+'_diagnostics.json',result['daily_stress'])
                print(name,role,'complete',flush=True)
            comparison=compare_execution_journals(pair['candidate'],pair['baseline'])
            summaries.append({'scenario':name,**comparison,'formal_evaluation_authorized':False})
            if name=='ticks_0':
                again=run_portfolio_execution(candidate,panel,daily_stress=config,**kwargs)
                gate=compare_report(pair['candidate'],again['trade_journal'])
                save('deterministic_recompute.json',gate)
                if gate['status']!='confirmed':raise ValueError('deterministic recomputation failed')
        for name,digest in manifest['files_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('bound input/code changed during replay')
        save('comparison.json',{'scope':'conditional development friction sensitivity only','results':summaries})
        print(json.dumps(summaries,indent=2),flush=True)
    except Exception as exc:
        save('failure.json',{'status':'FAILED','error':str(exc)})
        raise


if __name__=='__main__':main()
