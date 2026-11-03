"""Raw PIT panel -> causal refit -> prediction -> orders/fills prefix audit.

This is a NEW fixed-20-session development variant, not certification of the
old endpoint-dependent three-fold pilot or of historical source publication.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.pit_data import get_panel,get_corporate_actions
from certalpha.portfolio_execution import REQUIRED_FIELDS,run_portfolio_execution
from certalpha.multifactor_pilot import factor_features,build_signals
from certalpha.execution_verification import compare_report
from certalpha.evaluation_protocol import content_hash


def rebuild(panel,actions):
    # The full source/coverage manifest is saved separately. Pandas propagates
    # and deep-copies attrs on every nlargest/drop operation; copying hundreds
    # of days of evidence for every row is quadratic audit overhead.
    panel=panel.copy()
    panel.attrs.clear()
    features,joint=factor_features(panel)
    ix=panel.index[panel.index>=pd.Timestamp('2022-01-18')]
    features={k:f.loc[ix] for k,f in features.items()}
    label=(panel['close'].shift(-5)/panel['open'].shift(-1)-1).where(joint).loc[ix]
    signals,folds=build_signals(features,label,block_sessions=20)
    if not folds:raise ValueError('no trained prediction tested')
    first=pd.Timestamp(folds[0]['test_start']);start=panel.index.get_loc(first)-20
    execution=panel.iloc[start:]
    score=signals['D_ridge'].loc[first:]
    eligible=score.notna().any(axis=1)
    if not eligible.any():raise ValueError('empty prediction audit')
    result=run_portfolio_execution(score,execution,corporate_actions=actions,
        top_n=30,rebalance_days=5,capital_cny=50000000,participation_rate=.05)
    return features,signals,result['trade_journal']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--reuse-snapshot');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    code={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
          for f in sorted((root/'certalpha').glob('*.py'))+[Path(__file__)]}
    plan={'variant':'fixed 20 observed sessions between refits','window':['2021-11-01','2023-08-31'],
        'cutoffs':['2023-06-15','2023-07-14'],'code_sha256':code,
        'historical_publication_certified':False,'independent_evaluation':False,
        'corporate_actions':'legacy deterministic scenario; semantic completeness not certified'}
    def save(n,x):
        with (out/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
    save('plan.json',plan)
    try:
        if a.reuse_snapshot:
            source=Path(a.reuse_snapshot)
            panel=pd.read_parquet(source/'raw_panel.parquet')
            actions=json.loads((source/'actions.json').read_text(encoding='utf8'))
            metadata=json.loads((source/'data_metadata.json').read_text(encoding='utf8'))
            save('reused_inputs.json',{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [source/'raw_panel.parquet',source/'actions.json',source/'data_metadata.json']})
        else:
            pit=get_panel(sorted(REQUIRED_FIELDS|{'limit_status_known'}),'hs300',*plan['window'],asof_rule='after_close')
            panel=pit.data;metadata=pit.metadata
            actions=get_corporate_actions(codes=panel['close'].columns,start=plan['window'][0],end=plan['window'][1])['rows']
        panel.to_parquet(out/'raw_panel.parquet');save('actions.json',actions);save('data_metadata.json',metadata)
        full_features,full_signals,full_journal=rebuild(panel,actions)
        reports=[]
        for day in plan['cutoffs']:
            cut=pd.Timestamp(day);prefix=panel.loc[:cut].copy()
            f,s,j=rebuild(prefix,[r for r in actions if r['ex_date']<=day])
            stages={}
            for name,left,right in [(k,full_features[k].loc[:cut],f[k]) for k in f]+[
                    (k,full_signals[k].loc[:cut],s[k]) for k in s]:
                try:pd.testing.assert_frame_equal(left,right,check_exact=True);stages[name]='confirmed'
                except AssertionError as exc:stages[name]=str(exc)
            before=[d for d in full_journal['days'] if d['exec_date']<=day]
            ledger=compare_report(before,j['days'])
            reports.append({'cutoff':day,'features_and_predictions':stages,
                'orders_fills_cash_positions':ledger,
                'status':'confirmed' if ledger['status']=='confirmed' and all(v=='confirmed' for v in stages.values()) else 'refuted'})
            print(day,reports[-1]['status'],flush=True)
        for path,digest in code.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:raise ValueError('code changed during audit')
        report={'status':'confirmed' if all(r['status']=='confirmed' for r in reports) else 'refuted',
            'checks':reports,'plan':plan,'raw_panel_sha256':hashlib.sha256((out/'raw_panel.parquet').read_bytes()).hexdigest(),
            'source_trust_boundary':'Current exported history only; no proof of original historical availability',
            'forward_authorized':False,'tax_cashflow_certified':False}
        report['sha256']=content_hash(report);save('certificate.json',report)
    except Exception as exc:
        save('failure.json',{'status':'FAILED','reason':str(exc)});raise


if __name__=='__main__':main()
