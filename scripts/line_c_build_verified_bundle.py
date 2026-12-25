"""Combine reviewed source-bound actions without inventing CSMAR identities."""
from pathlib import Path
from datetime import datetime,timezone
import json
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.csmar_settlement import require_settlement_rows
from certalpha.strict_execution_inputs import SettlementBook

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/parallel_abcd_20261030/C'

def require_bundle(package):
    from certalpha.evaluation_protocol import content_hash
    if package.get('schema')!='certalpha.reviewed-dated-action-bundle/v1':raise ValueError('unknown bundle')
    if package['sha256']!=content_hash({k:v for k,v in package.items() if k!='sha256'}):raise ValueError('bundle changed')
    for path,digest in package['source_files_sha256'].items():
        if sha(path)!=digest:raise ValueError('source changed')
    seen=set();identities=set()
    for r in package['rows']:
        if r['event_id'] in seen:raise ValueError('duplicate event ID')
        seen.add(r['event_id']);key=(r['instrument'],r['record_date'],r['ex_date'])
        if key in identities:raise ValueError('same-day event identity requires explicit reconciliation; no double counting')
        identities.add(key)
        if r['cash_tax_basis'] not in ('supplier_reported_gross','issuer_reported_gross'):raise ValueError('cash basis changed')
    SettlementBook(package['rows'],'2026-10-31')
    return package['rows']

def main():
    original=BASE/'runs/20261030T132909458036Z/ready_current_events_package.json'
    p=verified(original);rows=[dict(r) for r in require_settlement_rows(p)]
    files={**p['source_files_sha256'],str(original.resolve()):sha(original),
           p['dictionary']['path']:p['dictionary']['sha256']}
    observations=[]
    for path in sorted((BASE/'discoveries').glob('*/supplemental_issuer_events.json')):
        supplement=verified(path);files[str(path.resolve())]=sha(path)
        for r in supplement['rows']:
            if not r.get('fields_verified_from_implementation'):raise ValueError('unreviewed event')
            if sha(r['source_ref'])!=r['source_sha256']:raise ValueError('issuer PDF changed')
            files[r['source_ref']]=r['source_sha256']
            same=[old for old in rows if old['event_id']==r['event_id']]
            if same:
                keys=('instrument','record_date','ex_date','pay_date','cash_dividend_per_share','split_numerator','split_denominator')
                if any(same[0][k]!=r[k] for k in keys):raise ValueError('reviewed event revised; explicit adjudication needed')
                continue
            rows.append(dict(r));observations.append(r['event_id'])
    now=datetime.now(timezone.utc);out=BASE/'verified_bundles'/now.strftime('%Y%m%dT%H%M%S%fZ')
    package=save_new(out/'bundle.json',{'schema':'certalpha.reviewed-dated-action-bundle/v1',
        'created_at_utc':now.isoformat(),'rows':rows,'source_files_sha256':files,
        'cash_scope':'ordinary eligible holder gross cash; before investor-specific dividend tax',
        'supplier_date_is_not_actual_arrival_time':True,'feed_completeness_certified':False,
        'formal_evaluation_authorized':False,'original_packages_modified':False})
    require_bundle(package)
    save_new(out/'report.json',{'status':'REVIEWED_ACTION_ROWS_CONSUMABLE','rows':len(rows),
        'base_ready_rows':len(p['rows']),'issuer_supplement_ids':observations,
        'consumer':'scripts.line_c_build_verified_bundle.require_bundle',
        'bundle_sha256':sha(out/'bundle.json'),'complete_future_company_action_feed':False,
        'no_real_forward_ledger_executed':True,'formal_delta_u':None})
    pointer=BASE/'verified_bundles/latest.json';pointer.write_text(json.dumps({'run':str(out.resolve()),
        'bundle_sha256':sha(out/'bundle.json')},indent=2),encoding='utf8')
    print('source-bound actions consumable:',len(rows))

if __name__=='__main__':main()
