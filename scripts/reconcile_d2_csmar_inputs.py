"""Create auditable daily eligibility and exact official-CSMAR input slices."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.d2_csmar_contract import training_fields,lifecycle_rows,compare_adjustment
from certalpha.d2_input_assembly import assemble,history_requirement,FIELDS
from certalpha.public_factor_catalog import file_sha
from scripts.run_d2_factor_learning import load_pack

COLS=['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Adjprcwd','Dnshrtrd','Dnvaltrd','Markettype']
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args()
    a.run=a.run.resolve();out=(a.out or a.run/'csmar_contract').resolve()
    if not out.is_relative_to(a.run) or out==a.run:raise ValueError('output must be a new directory inside run')
    out.mkdir(exist_ok=False)
    def save(name,obj):(out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    plan=read(a.run/'capture/plan.json');stocks=plan['context_stocks'];dates=pd.DatetimeIndex(read(a.run/'capture/sessions.json'))
    cap=read(a.run/'capture/report.json');panelpath=a.run/'capture/market_panel.parquet'
    if file_sha(panelpath)!=cap['panel_sha256']:raise ValueError('capture panel drift')
    panel=pd.read_parquet(panelpath)
    source=a.run/'lifecycle_adjustment';source_manifest=read(source/'manifest.json')
    if source_manifest['capture_plan_sha256']!=file_sha(a.run/'capture/plan.json'):raise ValueError('source plan mismatch')
    for name,sha in source_manifest['files'].items():
        if file_sha(source/name)!=sha:raise ValueError('lifecycle source changed')
    basic=read(source/'stock_basic.json')
    if basic['error_code']!='0':raise ValueError('security master query failed')
    basic=pd.DataFrame(basic['rows'],columns=basic['columns'])
    files=[p for p in sorted((CSMAR_DIR/'TRD_Dalyr').glob('*.parquet')) if p.name[:4].isdigit() and int(p.name[:4])>=dates[0].year]
    rows=pd.concat([pd.read_parquet(p,columns=COLS,filters=[('Stkcd','in',stocks)]) for p in files],ignore_index=True)
    rows['date']=pd.to_datetime(rows.Trddt);rows['instrument']=rows.Stkcd.astype(str).str.zfill(6)
    rows=rows[rows.date.between(dates[0],dates[-1])]
    end=rows.date.max();raw,e,market,factor=training_fields(rows,dates,stocks)
    states=pd.DataFrame(read(a.run/'other_sources/state_observations.json')['rows'])
    observed=panel['close'].notna()&panel['close'].gt(0)
    qualification=lifecycle_rows(dates,stocks,basic,states,observed,e,end)
    qualification.to_parquet(out/'daily_qualification.parquet',index=False)
    qualification.groupby(['date','reason'],dropna=False).size().rename('stock_count').reset_index().to_csv(out/'daily_reason_counts.csv',index=False)
    latest=qualification[qualification.date==str(dates[-1].date())]
    mask=qualification.pivot(index='date',columns='instrument',values='eligible').reindex(columns=stocks)
    mask.to_parquet(out/'eligibility_nullable.parquet')
    pd.concat(raw,axis=1).to_parquet(out/'official_adjusted_panel.parquet')
    diagnostics=[]
    for code in stocks:
        event=read(source/(code+'.json'))
        values=pd.DataFrame(event['rows'],columns=event['columns'])
        diag=compare_adjustment(rows[rows.instrument==code],values) if event['error_code']=='0' else {'status':'SOURCE_ERROR'}
        diagnostics.append(dict(instrument=code,comparison=diag))
    save('external_adjustment_comparison.json',diagnostics)
    # Compare against actual frozen training input panels, not a duplicate formula.
    from certalpha import pku_data
    training_dates=pku_data.load_panel('train','close').index[:80]
    training_files=sorted((CSMAR_DIR/'TRD_Dalyr').glob(str(training_dates[0].year)+'*.parquet'))
    training_rows=pd.concat([pd.read_parquet(p,columns=COLS,filters=[('Stkcd','in',stocks)]) for p in training_files],ignore_index=True)
    built,eligible,_,_=training_fields(training_rows,training_dates,stocks)
    parity={}
    for field in FIELDS:
        expected=pku_data.load_panel('train',field).reindex(index=training_dates,columns=stocks)
        np.testing.assert_array_equal(built[field].to_numpy(),expected.to_numpy())
        parity[field]='EXACT'
    expected_mask=pku_data.load_panel('train','universe_member').reindex(index=training_dates,columns=stocks).eq(True)&np.isfinite(built['close'])&built['close'].gt(0)
    np.testing.assert_array_equal(eligible.to_numpy(),expected_mask.to_numpy())
    manifest,_=load_pack(a.inputs)
    valid_dates=dates[history_requirement(manifest)['warmup_sessions']:];valid_dates=valid_dates[valid_dates<=end]
    package=assemble(raw,e,manifest,valid_dates,stocks,lambda j,n:print('official features',j,'/',n,flush=True))
    np.savez_compressed(out/'official_inputs.npz',**package)
    bound_sources=[a.run/'capture/plan.json',a.run/'capture/sessions.json',panelpath,
        a.run/'other_sources/state_observations.json',source/'manifest.json',a.inputs/'manifest.json',
        ROOT/'data/pku_csmar_after_close_dev_v6/provenance.json']+[source/name for name in source_manifest['files']]
    code_files=[Path(__file__),ROOT/'certalpha/d2_csmar_contract.py',ROOT/'certalpha/d2_input_assembly.py']
    report=dict(schema='d2-csmar-contract-reconciliation/v2',status='PARTIAL_OFFICIAL_INPUTS',
        csmar_last_session=str(end.date()),requested_session=str(dates[-1].date()),
        official_feature_last_session=str(package['dates'][-1]),features=package['x'].shape[-1],
        training_parity=parity,training_eligibility_parity=True,parity_sessions=len(training_dates),parity_stocks=len(stocks),
        latest_eligibility_known=int(latest.eligible.notna().sum()),latest_eligible=int(latest.eligible.eq(True).sum()),
        latest_exclusions=latest[latest.eligible.ne(True)].where(pd.notna(latest),None).to_dict('records'),
        latest_reason_counts=latest.reason.value_counts().to_dict(),historical_publication_authenticated=False,
        qualification_rows=len(qualification),qualification_unknown=int(qualification.eligible.isna().sum()),
        qualification_reason_counts=qualification.reason.value_counts().to_dict(),
        external_qualification_training_equivalence_proven=False,
        official_input_shape=list(package['x'].shape),
        official_latest_eligible=int(package['eligible'][-1].sum()),
        official_latest_complete_eligible=int((np.isfinite(package['x'][-1]).all(axis=1)&package['eligible'][-1]).sum()),
        qualification_scope='exact official market-type/price rule through CSMAR coverage; external lifecycle/state reconstruction thereafter',
        adjustment_scope='CSMAR Adjprcwd directly; no external extension or stale multiplier carry-forward',
        current_adjusted_input_ready=bool(end>=dates[-1]),prediction_published=False,
        source_files_sha256={str(p.resolve()):file_sha(p) for p in files+training_files+bound_sources},
        code_files_sha256={str(p.resolve()):file_sha(p) for p in code_files},
        artifact_sha256={p.name:file_sha(p) for p in out.iterdir() if p.is_file()})
    save('report.json',report)
    pointer=a.run/'csmar_contract_latest.json';temp=pointer.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(directory=str(out.relative_to(a.run)),report_sha256=file_sha(out/'report.json')),indent=2),encoding='utf-8')
    temp.replace(pointer)
    print(json.dumps({k:report[k] for k in ['status','csmar_last_session','latest_eligibility_known','latest_eligible','latest_reason_counts']},ensure_ascii=True))
if __name__=='__main__':main()
