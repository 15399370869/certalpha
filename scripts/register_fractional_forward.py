"""Register only candidates passing the frozen development rules."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from certalpha.daily_sim_campaign import save_new,verified,sha

def main():
    root=Path(__file__).resolve().parents[1]
    run=root/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1'
    result=verified(run/'comparison.json');rules=verified(run/'contract.json')
    old=verified(root/'certalpha_runs/daily_sim_forward_20261030/v1/design.json')
    ids=result['qualified_ids'];now=datetime.now(timezone.utc)
    if not ids:
        save_new(run/'forward_status.json',{'status':'NO_QUALIFIED_CANDIDATE','formal_delta_u':None})
        print('No candidate qualifies for forward registration');return
    body={'schema':'certalpha.daily-sim-forward/v1','registered_at_utc':now.isoformat(),
        'first_signal_date':(now.astimezone(ZoneInfo('Asia/Shanghai')).date()+timedelta(days=1)).isoformat(),
        'design_sha256':rules['sha256'],'screen_sha256':result['sha256'],
        'baseline':old['baseline'],'candidates':[x for x in old['search_roster'] if x['id'] in ids],
        'forward':{**old['forward'],'fractional_share_scenarios':['floor','ceil'],
            'sensitivity_threshold_bps':1.,'acceptance':rules['acceptance'],
            'execution_registry_sha256':{m:sha(run/(m+'_registry.json')) for m in ('floor','ceil')}},
        'code_files_sha256':{str(p.relative_to(root)):sha(p) for p in sorted((root/'certalpha').rglob('*.py'))},
        'status':'REGISTERED_WAITING_FOR_FUTURE_INPUTS','formal_delta_u':None,
        'old_campaigns_replaced':False,'new_independent_historical_data_available':False,
        'signal_sessions_collected':0,'mature_label_sessions':0,
        'required_before_final_evaluation':['verified market calendar','actual-time signal input receipts',
            'actual label dependency receipts','complete forward actions','paired floor/ceil journals for both cost scenarios'],
        'automatic_evaluation_enabled':False,
        'capture_entrypoint':'certalpha.daily_sim_campaign.capture_now(directory, source_panel, contract_path=...)'}
    target=run/'forward/contract.json';save_new(target,body)
    save_new(run/'forward_status.json',{'status':body['status'],'qualified_ids':ids,
        'contract_sha256':sha(target),'first_signal_date':body['first_signal_date'],
        'current_day_source_data_available':False,'formal_delta_u':None})
    print('Registered:',ids,body['first_signal_date'])

if __name__=='__main__':main()
