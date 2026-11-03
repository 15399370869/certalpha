"""Publish the current evidence index without altering previous run artifacts."""
import json
from pathlib import Path
from certalpha.daily_sim_campaign import save_new,sha,verified

def main():
    root=Path(__file__).resolve().parents[1]
    base=root/'certalpha_runs/csmar_dividend_refresh_20261030'
    current=base/'announcement_closeout_v3/strict_package.json'
    package=verified(current)
    comparison=verified(base/'development_replay_v6/comparison.json')
    queue=verified(base/'announcement_closeout_v3/summary_precision_queue.json')
    body={'schema':'certalpha.announcement-closeout-status/v1',
        'original_blocking_events':8,'regular_events_corrected':7,'special_events_reclassified':1,
        'mapped_dividend_events':package['accepted_rows'],'schema_rejected_events':package['rejected_rows'],
        'current_settlement_package':str(current.resolve()),'current_settlement_package_sha256':sha(current),
        'special_event':str((base/'announcement_closeout_v2/classified_special_event.json').resolve()),
        'additional_precision_correction':'300015 2022 annual: cash 0.1000149, transfer 0.3000447 per original share',
        'fractional_rule':'global shareholder residual ranking, random tie ordering; simulated account allocation unknown',
        'precision_queue_fields':queue['suspect_fields'],
        'precision_queue_events':len({tuple(x['event_key']) for x in queue['suspects']}),
        'full_announcement_precision_verified':False,
        'comparison_path':str((base/'development_replay_v6/comparison.json').resolve()),
        'comparison_sha256':sha(base/'development_replay_v6/comparison.json'),
        'development_comparison_status':'INSUFFICIENT_BASELINE_FRACTIONAL_ALLOCATION',
        'development_delta_u':None,'formal_delta_u':None,'formal_forward_authorized':False,
        'statistical_report_fix':'dated receipt without episode linkage marks round-trip metrics insufficient, preserving account cash/NAV',
        'tests':{'passed':66,'scope':'settlement, execution repair, daily stress, portfolio evaluation, dated episode statistics'},
        'superseded_packages':['announcement_closeout_v2/strict_package.json','announcement_closeout_v2/strict_package_corrected.json'],
        'interrupted_runs_not_final':['development_replay_v2','development_replay_v3','development_replay_v4','development_replay_v5'],
        'data_needed_for_exact_account_replay':['account-level shareholder fractional allocation receipt, or full entitlement ranking and tie-break result'],
        'simulated_alternative':'a separate prospectively frozen fractional-share assumption and sensitivity protocol; cannot be presented as actual observed allocation',
        'independent_historical_data_available':False,'forward_matured_result_available':False}
    save_new(base/'current_evidence_index.json',body)
    print(json.dumps({'mapped':package['accepted_rows'],'comparison_results':len(comparison['results']),
                      'formal_delta_u':None,'test_passed':66}))

if __name__=='__main__':main()
