"""Assemble a complete diagnostic schema; source gaps prohibit live admission."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.d2_input_assembly import assemble,FIELDS,history_requirement
from certalpha.public_factor_catalog import file_sha
from certalpha.csmar_loader import CSMAR_DIR
from scripts.run_d2_factor_learning import load_pack

def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    manifest,training=load_pack(a.inputs);stocks=training['stocks'].tolist()
    plan=json.loads((a.capture/'plan.json').read_text(encoding='utf-8'));report=json.loads((a.capture/'report.json').read_text(encoding='utf-8'))
    if plan['context_stocks']!=stocks or plan['input_manifest_sha256']!=file_sha(a.inputs/'manifest.json'):raise ValueError('capture model binding mismatch')
    if file_sha(a.capture/'market_panel.parquet')!=report['panel_sha256']:raise ValueError('capture panel hash mismatch')
    panel=pd.read_parquet(a.capture/'market_panel.parquet')
    dates=pd.DatetimeIndex(json.loads((a.capture/'sessions.json').read_text(encoding='utf-8')))
    if not panel.index.equals(dates) or list(panel['close'].columns)!=stocks:raise ValueError('capture axes mismatch')
    # Examine actual 2026 overlap; never silently equate the vendors' adjustment levels.
    paths=sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('2026*.parquet'))
    cols=['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Dnshrtrd','Dnvaltrd','Adjprcwd']
    csmar=pd.concat([pd.read_parquet(path,columns=cols) for path in paths],ignore_index=True)
    csmar['instrument']=csmar.Stkcd.astype(str).str.zfill(6);csmar['date']=pd.to_datetime(csmar.Trddt)
    csmar=csmar[csmar.instrument.isin(stocks)]
    if csmar.duplicated(['date','instrument']).any():raise ValueError('duplicate CSMAR quotes')
    bars=pd.read_parquet(a.capture/'bars.parquet')
    if report.get('bars_sha256'):
        if file_sha(a.capture/'bars.parquet')!=report['bars_sha256']:raise ValueError('bars hash mismatch')
    else:
        # Older captures bind each stock separately. Verify the aggregate against
        # those receipts before it can supply a cross-source calibration.
        pieces=[]
        for code in stocks:
            folder=a.capture/'stocks'/code
            if code in report['failed']:continue
            receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
            if file_sha(folder/'bars.parquet')!=receipt['sha256']:raise ValueError('stock receipt hash mismatch')
            pieces.append(pd.read_parquet(folder/'bars.parquet'))
        canonical=lambda f:f.sort_values(['instrument','date']).reset_index(drop=True)
        pd.testing.assert_frame_equal(canonical(bars),canonical(pd.concat(pieces,ignore_index=True)),check_exact=True)
    overlap=bars.merge(csmar,on=['date','instrument'],how='inner')
    comparisons={}
    for field,column,tolerance in [('open','Opnprc',.011),('high','Hiprc',.011),('low','Loprc',.011),('close','Clsprc',.011),('volume','Dnshrtrd',.5),('amount','Dnvaltrd',1.)]:
        left=pd.to_numeric(overlap[field],errors='coerce');right=pd.to_numeric(overlap[column],errors='coerce');valid=np.isfinite(left)&np.isfinite(right)
        delta=(left-right).abs();comparisons[field]=dict(rows=int(valid.sum()),outside_tolerance=int((valid&(delta>tolerance)).sum()),tolerance=tolerance,
            max_abs_difference=float(delta[valid].max()) if valid.any() else None)
    anchors={};adjustment=[]
    for code,g in overlap.sort_values('date').groupby('instrument'):
        ratio=pd.to_numeric(g.Adjprcwd,errors='coerce')/(g.close*g.adjustment_factor)
        valid=ratio[np.isfinite(ratio)&ratio.gt(0)]
        if valid.empty:continue
        anchor=float(valid.iloc[0]);anchors[code]=anchor
        deviation=(valid/anchor-1).abs()
        adjustment.append(dict(stock=code,rows=len(valid),anchor_date=str(g.loc[valid.index[0],'date'].date()),
            multiplier=anchor,max_relative_drift=float(deviation.max()),outside_one_basis_point=int((deviation>1e-4).sum())))
    write(a.out/'source_overlap.json',dict(raw_fields=comparisons,adjustment_comparison=adjustment,
        csmar_files_sha256={str(p.resolve()):file_sha(p) for p in paths},
        interpretation='A per-stock scalar can align price levels at one date; subsequent drift tests whether the series share a return convention. No equivalence granted by calibration.'))
    # This is explicitly a diagnostic candidate. Unknown PIT membership remains unknown
    # in the admission report; observed quotes are only a numerical calculation mask.
    factor=panel['adjustment_factor'].where(panel['adjustment_factor']>0)
    raw={k:panel[k].copy() for k in FIELDS}
    for field in ('open','high','low','close'):
        raw[field]=raw[field]*factor
        for code in stocks:raw[field][code]*=anchors.get(code,1.0)
    observed=np.isfinite(raw['close'])&raw['close'].gt(0)
    history=history_requirement(manifest)
    decision_dates=dates[history['warmup_sessions']:]
    # Calibration observed on a later event date must not be represented as an
    # earlier decision-time input. This remains a present-vintage diagnostic,
    # never point-in-time historical evidence.
    calibration_start=max((x['anchor_date'] for x in adjustment),default=plan['end'])
    decision_dates=decision_dates[decision_dates>=calibration_start]
    if decision_dates.empty:raise ValueError('warmup exhausted decision range')
    assembled=assemble(raw,observed,manifest,decision_dates,stocks,lambda j,n:print('captured features',j,'/',n,flush=True))
    np.savez_compressed(a.out/'diagnostic_panels.npz',**assembled)
    latest=assembled['x'][-1];finite=np.isfinite(latest);by_stock=finite.sum(axis=1)
    feature_ids=manifest['feature_contract']['feature_ids']
    write(a.out/'feature_coverage.json',dict(date=str(assembled['dates'][-1]),features=len(feature_ids),stocks=len(stocks),
        finite_cells=int(finite.sum()),total_cells=int(finite.size),complete_stocks=[s for s,n in zip(stocks,by_stock) if n==len(feature_ids)],
        missing_features_by_stock={s:[feature_ids[i] for i in np.where(~finite[j])[0]] for j,s in enumerate(stocks) if not finite[j].all()},
        finite_stock_count_by_feature={name:int(finite[:,i].sum()) for i,name in enumerate(feature_ids)}))
    model_reports=[]
    for path,digest in plan['models'].items():
        path=Path(path)
        if file_sha(path)!=digest:raise ValueError('frozen model changed')
        model=json.loads(path.read_text(encoding='utf-8'));selected=[stocks.index(s) for s in model['stocks']]
        model_reports.append(dict(model=model['id'],stocks=len(selected),latest_quotes=sum(bool(observed.iloc[-1,i]) for i in selected),
            stocks_with_all_features=sum(bool(finite[i].all()) for i in selected),
            missing_quote_stocks=[stocks[i] for i in selected if not observed.iloc[-1,i]],production_use_allowed=False))
    write(a.out/'manifest.json',dict(schema='d2-captured-diagnostic-inputs/v1',status='STAGED_BLOCKED',
        feature_contract=manifest['feature_contract'],feature_contract_sha256=manifest['feature_contract_sha256'],
        source_capture_plan_sha256=file_sha(a.capture/'plan.json'),source_capture_report_sha256=file_sha(a.capture/'report.json'),
        source_bars_sha256=file_sha(a.capture/'bars.parquet'),assembler_script_sha256=file_sha(Path(__file__)),
        panel_sha256=file_sha(a.out/'diagnostic_panels.npz'),assembly_sha256=file_sha(ROOT/'certalpha/d2_input_assembly.py'),
        context_stocks=stocks,date_range=[str(assembled['dates'][0]),str(assembled['dates'][-1])],shape=list(assembled['x'].shape),
        history_requirement=history,warmup_sessions=history['warmup_sessions'],model_coverage=model_reports,
        adjustment='Sina hfq multiplied by per-stock first observed 2026 CSMAR overlap scalar where available; diagnostic only',
        calibration_not_before=calibration_start,source_vintage=plan['observed_at'],historical_asof_reconstruction=False,
        eligibility='quote-present proxy for diagnostic arithmetic; NOT verified PIT membership',
        policy_anchor='predict_calendar_day retains model outer_start and derives the current episode from a complete bound calendar; never resets at package start',
        blockers=['source adjustment equivalence unproven','PIT eligibility of all 240 context stocks unverified',
                  'missing frozen-roster quotes need lifecycle classification'],
        production_use_allowed=False,trading_authorized=False,independent_evaluation=False,formal_delta_u=None))
    print('STAGED_BLOCKED',assembled['x'].shape,'complete latest stocks',int((by_stock==len(feature_ids)).sum()),flush=True)
if __name__=='__main__':main()
