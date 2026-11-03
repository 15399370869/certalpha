"""Six-field source comparison for the complete frozen D2 context.

Tencent is a latest-date snapshot; no three-source historical coverage is
implied. Present-vintage price agreement cannot certify total-return adjustment
or historical membership. This gate never promotes a diagnostic package.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .external_market import decode_capture
from .public_factor_catalog import file_sha
from .production_anomalies import market_scope_report, audit_rows, action_rows, combine_reports

TOLERANCES = dict(open=.011, high=.011, low=.011, close=.011, volume=.5, amount=1.)

def verified_csmar_contract(run, stocks, dates, complete_stocks):
    """Read bound evidence; external lifecycle explanations do not authorize inputs."""
    run=Path(run).resolve()
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    pointer=run/'csmar_contract_latest.json'
    if not pointer.exists():return None
    link=read(pointer);folder=(run/link['directory']).resolve()
    if not folder.is_relative_to(run) or folder==run:raise ValueError('invalid CSMAR evidence directory')
    if file_sha(folder/'report.json')!=link['report_sha256']:raise ValueError('CSMAR report changed')
    report=read(folder/'report.json')
    if report['schema']!='d2-csmar-contract-reconciliation/v2':raise ValueError('unsupported CSMAR contract')
    if report['requested_session']!=dates[-1]:raise ValueError('CSMAR evidence session mismatch')
    required={'daily_qualification.parquet','eligibility_nullable.parquet','official_inputs.npz','official_adjusted_panel.parquet','external_adjustment_comparison.json','daily_reason_counts.csv'}
    if not required.issubset(report['artifact_sha256']):raise ValueError('incomplete CSMAR evidence')
    for name,sha in report['artifact_sha256'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or file_sha(path)!=sha:raise ValueError('CSMAR artifact changed: '+name)
    for name,sha in report['source_files_sha256'].items():
        if file_sha(Path(name))!=sha:raise ValueError('CSMAR source changed: '+name)
    qualification=pd.read_parquet(folder/'daily_qualification.parquet')
    if qualification.duplicated(['date','instrument']).any():raise ValueError('duplicate qualification rows')
    expected=pd.MultiIndex.from_product([dates,stocks],names=['date','instrument'])
    q=qualification.set_index(['date','instrument'])
    if len(q)!=len(expected) or not expected.isin(q.index).all():raise ValueError('qualification axes mismatch')
    if not q.eligible.dropna().isin([True,False]).all():raise ValueError('invalid eligibility value')
    latest=q.xs(dates[-1],level='date');eligible=set(latest.index[latest.eligible.eq(True)])
    summary={k:report[k] for k in ['csmar_last_session','requested_session','official_feature_last_session',
        'training_parity','training_eligibility_parity','parity_sessions','parity_stocks',
        'historical_publication_authenticated','external_qualification_training_equivalence_proven',
        'current_adjusted_input_ready','qualification_scope','adjustment_scope',
        'official_input_shape','official_latest_eligible','official_latest_complete_eligible']}
    summary.update(report_path=str(folder/'report.json'),report_sha256=link['report_sha256'],
        qualification_rows=len(q),qualification_unknown=int(q.eligible.isna().sum()),
        latest_eligible=len(eligible),latest_excluded=int(latest.eligible.eq(False).sum()),
        latest_unknown=int(latest.eligible.isna().sum()),latest_reason_counts=latest.reason.value_counts().to_dict(),
        diagnostic_complete_eligible=len(eligible&set(complete_stocks)),
        diagnostic_incomplete_eligible=sorted(eligible-set(complete_stocks)))
    return summary


def compare_fields(rows, stocks, dates):
    df = pd.DataFrame(rows)
    keys = ['source', 'instrument', 'date']
    if df.duplicated(keys).any():
        raise ValueError('duplicate source observations')
    index = pd.MultiIndex.from_product([dates, stocks], names=['date', 'instrument'])
    reports = []
    for other, expected in [('BAOSTOCK', index), ('TENCENT', index[index.get_level_values(0) == dates[-1]])]:
        left = df[df.source == 'SINA'].set_index(['date', 'instrument']).reindex(expected)
        right = df[df.source == other].set_index(['date', 'instrument']).reindex(expected)
        for field, tolerance in TOLERANCES.items():
            a = pd.to_numeric(left[field], errors='coerce').to_numpy(float)
            b = pd.to_numeric(right[field], errors='coerce').to_numpy(float)
            valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0)
            if field in ('open', 'high', 'low', 'close'): valid &= (a > 0) & (b > 0)
            delta = np.abs(a-b)
            bad = valid & (delta > tolerance)
            reports.append(dict(source=other, field=field, expected=len(expected),
                compared=int(valid.sum()), missing_or_invalid=int((~valid).sum()),
                conflicts=int(bad.sum()), tolerance=tolerance,
                max_abs_difference=float(delta[valid].max()) if valid.any() else None,
                examples=[dict(date=expected[i][0], instrument=expected[i][1],
                    reason='CONFLICT' if bad[i] else 'MISSING_OR_INVALID')
                    for i in np.flatnonzero(~valid | bad)[:20]]))
    return dict(status='PASS' if all(r['missing_or_invalid']==r['conflicts']==0 for r in reports) else 'BLOCKED',
        fields=reports, history_sources=['SINA','BAOSTOCK'], latest_sources=['SINA','BAOSTOCK','TENCENT'])

def production_anomaly_report(run,plan,day):
    run=Path(run);state=run/'other_sources/state_observations.json';actions=run/'other_sources/corporate_actions.json'
    doc=json.loads(state.read_text(encoding='utf-8')) if state.exists() else {}
    rows=[{**r,'instrument':str(r.get('security_id',''))[:6]} for r in doc.get('rows',[])]
    grid=[(day,c) for c in plan['context_stocks']]
    checks=[market_scope_report(rows,grid,source=str(state),source_sha256=file_sha(state) if state.exists() else '')]
    doc=json.loads(actions.read_text(encoding='utf-8')) if actions.exists() else {}
    selected=[r for r in doc.get('events',[]) if r.get('ex_date')==day]
    if selected:checks.append(audit_rows(action_rows(selected),kind='corporate_action',source=str(actions),source_sha256=file_sha(actions),start=day,end=day))
    # A dividend-only query is not complete rights/delisting coverage. D2 has no
    # admitted complete event feed, so this cannot be self-certified by a JSON flag.
    checks.append(audit_rows([dict(date=day,instrument=c,coverage_complete=False) for c in plan['context_stocks']],
        kind='coverage',source=str(actions),source_sha256=file_sha(actions) if actions.exists() else '',start=day,end=day))
    return combine_reports(checks)


def assess(run):
    run = Path(run)
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    plan, capture = read(run/'capture/plan.json'), read(run/'capture/report.json')
    bars_path = run/'capture/bars.parquet'
    if file_sha(bars_path) != capture['bars_sha256']: raise ValueError('capture bars changed')
    bars = pd.read_parquet(bars_path)
    bars['date'] = bars.date.dt.strftime('%Y-%m-%d')
    rows = [dict(source='SINA', **r) for r in bars.to_dict('records')]
    spec = read(run/'other_sources/capture_spec.json')
    parse_errors = []
    for item in spec['captures']:
        try:
            records, _ = decode_capture(Path(item['path']), item)
            for row in records:
                row = dict(row)
                row['instrument'] = row.pop('security_id')[:6]
                row['source'] = 'TENCENT' if item['source']=='EASY_TENCENT' else 'BAOSTOCK'
                rows.append(row)
        except Exception as exc:
            parse_errors.append({'source':item['source'], 'file':item['path'], 'error':str(exc)})
    dates = read(run/'capture/sessions.json')
    anomalies=production_anomaly_report(run,plan,dates[-1])
    cross = compare_fields(rows, plan['context_stocks'], dates)
    coverage = read(run/'assembled/feature_coverage.json')
    overlap = read(run/'assembled/source_overlap.json')
    assembly = read(run/'assembled/manifest.json')
    adjustments = overlap['adjustment_comparison']
    adjustment_failures = [r for r in adjustments if r['outside_one_basis_point']]
    contract=verified_csmar_contract(run,plan['context_stocks'],dates,coverage['complete_stocks'])
    blockers = list(assembly['blockers']) if contract is None else []
    if anomalies['status']=='BLOCKED':blockers.append('unified production anomaly policy blocked: '+', '.join(anomalies['reason_counts']))
    if contract is not None:
        if not contract['current_adjusted_input_ready']:
            blockers.append('official CSMAR Adjprcwd coverage ends '+contract['csmar_last_session']+'; requested '+dates[-1])
        if not contract['external_qualification_training_equivalence_proven']:
            blockers.append('post-CSMAR lifecycle reconstruction is provisional, not verified daily training-rule eligibility')
        if contract['qualification_unknown']:blockers.append('daily eligibility contains unresolved rows')
        if contract['diagnostic_incomplete_eligible']:blockers.append('diagnostic features incomplete for '+str(len(contract['diagnostic_incomplete_eligible']))+' provisionally eligible stocks')
        blockers.append('external adjusted inputs remain diagnostic; no approved current inference package')
    if cross['status']!='PASS': blockers.append('six-field cross-source coverage/conflict gate failed')
    if parse_errors: blockers.append('source rows failed strict parsing; originals retained')
    if contract is None and len(coverage['complete_stocks']) != len(plan['context_stocks']): blockers.append('not all 455 features finite for entire frozen context')
    return dict(schema='d2-daily-input-acceptance/v2', status='STAGED_BLOCKED',
        session=dates[-1], context_stocks=len(plan['context_stocks']), sessions=len(dates),
        features=coverage['features'], complete_stocks=len(coverage['complete_stocks']),
        latest_quote_count=capture['latest_covered'], latest_missing=capture['latest_missing'],
        cross_source=cross, parse_errors=parse_errors,csmar_contract=contract,production_anomalies=anomalies,
        adjustment_overlap_stocks=len(adjustments), adjustment_drift_stocks=len(adjustment_failures),
        blockers=blockers, input_generation_completed=True, same_convention_proven=False,
        prediction_published=False, model_retrained=False, production_use_allowed=False,
        trading_authorized=False, formal_delta_u=None,
        files_sha256={str(p.relative_to(run)):file_sha(p) for p in run.rglob('*')
                      if p.is_file() and p.suffix in ('.json','.parquet','.npz','.csv','.bin','.body') and p.name!='daily_receipt.json'})
