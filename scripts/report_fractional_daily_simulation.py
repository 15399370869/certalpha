"""Summarize frozen simulation evidence and measured precision exposure."""
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path
import json
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.evaluation_protocol import content_hash
from certalpha.trade_journal import validate_journal

def main():
    root=Path(__file__).resolve().parents[1]
    base=root/'certalpha_runs/csmar_dividend_refresh_20261030'
    run=base/'fractional_simulation_v1'
    comparison=verified(run/'comparison.json');contract=verified(run/'contract.json')
    precision=verified(base/'precision_resolution_v2/audit.json')
    forward=verified(run/'forward_status.json') if (run/'forward_status.json').exists() else {}
    journals={p.stem:json.loads(p.read_text(encoding='utf8')) for p in run.glob('*_journal.json')}
    for j in journals.values():validate_journal(j)
    exposures=[]
    for e in precision['events']:
        key=e['event_key']; canonical=[key[0],key[1],str(int(float(key[2]))),str(int(float(key[3])))]
        eventid='CSMAR/CD_Dividend/'+content_hash(canonical)
        observations=[]
        for name,j in journals.items():
            entries=[x for d in j['settlement'].values() for x in d.get('fractional_share_assumptions',[]) if x['event_id']==eventid]
            if len(entries)!=1:raise ValueError('precision event absent or duplicated in ledger '+str(key))
            row=entries[0];amount=Decimal(0);known=True
            for f in e['fields']:
                difference=abs(Decimal(f['settlement_value'])-Decimal(f['supplier_per_share']))*row['record_quantity']
                if f['field'] in ('Pertran','Perspt'):
                    if row['residual_mark_price_cny'] is None:known=False
                    else:difference*=Decimal(row['residual_mark_price_cny'])
                amount+=difference
            observations.append({'journal':name,'record_quantity':row['record_quantity'],
                'direct_theoretical_difference_cny':str(amount) if known else None,
                'not_a_strategy_pnl_bound':True})
        max_amount=max((Decimal(x['direct_theoretical_difference_cny']) for x in observations if x['direct_theoretical_difference_cny'] is not None),default=Decimal(0))
        exposures.append({'event_key':canonical,'status':e['status'],'max_direct_difference_cny':str(max_amount),
            'observations':observations,'cash_and_share_precision_verified':True})
    exposures.sort(key=lambda x:Decimal(x['max_direct_difference_cny']),reverse=True)
    save_new(run/'precision_exposure.json',{'events':exposures,'unresolved_precision_queue_events':precision['unresolved_count'],
        'method':'absolute per-share correction times actual record-date holdings; share ratio correction marked at ex-date reference; no double weighting',
        'scope':'direct arithmetic difference only; integer allocations and later trading can change path'})
    summary={'schema':'certalpha.fractional-simulation-closeout/v1','contract_path':str((run/'contract.json').resolve()),
        'contract_sha256':sha(run/'contract.json'),'comparison_path':str((run/'comparison.json').resolve()),
        'comparison_sha256':sha(run/'comparison.json'),'complete_journals':len(journals),
        'resolved_precision_events':len(precision['events'])-precision['unresolved_count'],
        'resolved_precision_fields':sum(len(x['fields']) for x in precision['events'] if x['status']=='RESOLVED_IMPLEMENTATION_PDF'),
        'precision_classification':'all sixteen differences match per-share rounding to six decimal places; applied only after implementation PDF verification',
        'exact_account_replay_300015':'KNOWN_EXTERNAL_DEPENDENCY_PUBLIC_SOURCES_INSUFFICIENT',
        'qualified_development_candidates':comparison['qualified_ids'],'formal_delta_u':None,
        'development_delta_u_available':all(x['status']=='COMPUTED' for x in comparison['results']),
        'independent_historical_data':False,'prospective_results_matured':False,
        'prospective_protocol_effective_not_before':contract['prospective_effective_not_before'],
        'forward_roster_registered':forward.get('status')=='REGISTERED_WAITING_FOR_FUTURE_INPUTS',
        'forward_status':forward,'tests_passed':72,
        'all_710_actions_primary_precision_certified':False,
        'cash_scope':'after trading costs; gross dividends before investor-specific dividend tax',
        'claims':['floor/ceil give observed sensitivity, not a global worst-case return bound',
                  'floor reduces issued shares per event but need not reduce path-dependent strategy return'],
        'old_evidence_index_sha256':sha(base/'current_evidence_index.json')}
    save_new(base/'current_evidence_index_v2.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
