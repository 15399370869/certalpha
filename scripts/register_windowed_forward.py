"""Register a new prospective window version with a fresh immutable runtime."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import checked_active, ledger_status, now, sha
from certalpha.prospective_history_window import select_factors
from certalpha.forward_signal_timing import seal_allowed,deadline


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--active',type=Path,required=True)
    p.add_argument('--campaign',required=True)
    p.add_argument('--runtime',required=True)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--first-signal',required=True)
    p.add_argument('--window',type=int,default=90)
    p.add_argument('--source-manifest',type=Path,
                   help='Optional frozen factor manifest from an earlier campaign in this account root')
    p.add_argument('--overnight',action='store_true',help='Seal strictly before next exchange-session 09:15')
    a=p.parse_args()
    a.active=a.active.resolve();a.evidence=a.evidence.resolve()
    active,runtime,old,contract=checked_active(a.active)
    timing_guard={'sessions':contract['sessions'],'signal_seal_policy':{'kind':'next_session_preauction'}}
    overnight_registration=a.overnight and a.first_signal in contract['sessions'] and now()<deadline(timing_guard,a.first_signal)
    if a.first_signal<=now().date().isoformat() and not overnight_registration:
        raise ValueError('new version must start in a future session')
    if any(Path(x).name!=x for x in (a.campaign,a.runtime)):
        raise ValueError('campaign/runtime must be local directory names')
    campaign=a.active.parent/a.campaign;new_runtime=a.active.parent/a.runtime
    if campaign.exists() or new_runtime.exists() or a.evidence.exists():
        raise FileExistsError('new version paths must be unused')
    source_path=(a.source_manifest or (old/'source_factor_manifest.json')).resolve()
    if not source_path.is_relative_to(a.active.parent):
        raise ValueError('source manifest must remain inside the account root')
    source=json.loads(source_path.read_text(encoding='utf8'))
    selected=select_factors(source,a.window)
    a.evidence.mkdir(parents=True)
    manifest=a.evidence/'factor_manifest.json';calendar=a.evidence/'calendar.json'
    manifest.write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf8')
    calendar.write_text(json.dumps({'sessions':contract['sessions']}),encoding='utf8')
    before=ledger_status(old)
    subprocess.run([sys.executable,str(ROOT/'scripts/freeze_factor_forward_runtime.py'),'--out',str(new_runtime)],check=True)
    code='import sys,json;sys.path.insert(0,sys.argv[1]);from certalpha.factor_forward_accounts import register,verified;c=register(sys.argv[2],sys.argv[3],sys.argv[4],top_n=int(sys.argv[5]),capital_cny=int(sys.argv[6]),first_signal_date=sys.argv[7],history_window_sessions=int(sys.argv[8]),statistical_family_size=int(sys.argv[9]),seal_next_session=bool(int(sys.argv[10])));assert verified(sys.argv[2])==c;print(json.dumps(c))'
    result=subprocess.run([sys.executable,'-c',code,str(new_runtime),str(campaign),str(manifest),str(calendar),
                           str(contract['execution']['top_n']),str(contract['execution']['capital_cny']),a.first_signal,
                           str(a.window),str(contract['statistical_family_size']),str(int(a.overnight))],check=True,capture_output=True,text=True,encoding='utf8')
    new=json.loads(result.stdout)
    if new['execution']!=contract['execution']:raise ValueError('execution policy unexpectedly changed')
    if new['statistical_family_size']!=contract['statistical_family_size']:
        raise ValueError('statistical family size unexpectedly changed')
    expected_ids={f['feature_id'] for f in selected['features']}
    if {f['id'] for f in new['factors']}!=expected_ids:
        raise ValueError('registered account set differs from the selected frozen manifest')
    # Calendars are static session metadata, separate from historical price fills.
    calendar_sources=[]
    for year in sorted({int(a.first_signal[:4])-1,int(a.first_signal[:4])}):
        for candidate in reversed(sorted((old/'market_sources').glob('*/attempt_*/calendar_'+str(year)+'.json'))):
            body=json.loads(candidate.read_text(encoding='utf8'))
            if body.get('error_code')!='0' or not body.get('rows'):continue
            target=campaign/'market_sources'/'calendar_seed'/'attempt_registration'/candidate.name
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(candidate,target)
            calendar_sources.append(dict(source=str(candidate),copy=str(target)))
            break
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=a.active.parent/('active_before_window_'+stamp+'.json')
    shutil.copyfile(a.active,backup)
    pending_path=a.active.with_name('pending_forward.json')
    archived_pending=None
    pending_missed=[]
    if pending_path.exists():
        pending_missed=json.loads(pending_path.read_text(encoding='utf8')).get('missed_signal_dates',[])
        archived_pending=pending_path.with_name('pending_forward_superseded_'+stamp+'.json')
        pending_path.replace(archived_pending)
    unsealed=set(active.get('unsealed_planned_signal_dates',[]))|set(pending_missed)
    if before['signals']==0 and contract['first_signal_date']<a.first_signal:
        unsealed.add(contract['first_signal_date'])
    updated={**active,'campaign':a.campaign,'runtime':a.runtime,'contract_sha256':new['sha256'],
        'original_planned_first_signal_date':active.get('original_planned_first_signal_date',contract['first_signal_date']),
        'unsealed_planned_signal_dates':sorted(unsealed),
        'first_signal_date':a.first_signal,'first_possible_execution_date':next(d for d in new['sessions'] if d>a.first_signal),
        'superseded_campaigns':sorted(set(active.get('superseded_campaigns',[])+[old.name])),
        'history_window_sessions':a.window,'historical_backtest_fill':False,
        'schedule':'Weekdays 15:45 Asia/Shanghai; one retry at 08:45 before the next session auction',
        'scheduled_task':'CertAlpha-Forward-Recovery-1545','daily_entry':'scripts/forward_recovery_daily.py',
        'effective_at_utc':new['registered_at_utc'],'recovery_basis':'User-authorized prospective forward version; no historical backfill'}
    if a.overnight:
        updated['schedule']='Weekdays 15:45 and 08:45 Asia/Shanghai; pending market-session retries strictly before next session 09:15'
        updated['unsealed_planned_signal_dates']=[d for d in updated['unsealed_planned_signal_dates'] if not seal_allowed(new,d,now())]
    temporary=a.active.with_name('active_window.tmp');temporary.write_text(json.dumps(updated,ensure_ascii=False,indent=2),encoding='utf8');temporary.replace(a.active)
    _,_,actual,checked=checked_active(a.active)
    assert actual==campaign.resolve() and checked['sha256']==new['sha256']
    after=ledger_status(old)
    if before!=after:raise ValueError('old ledger changed during registration')
    receipt=dict(campaign=str(campaign),runtime=str(new_runtime),first_signal_date=a.first_signal,
        first_possible_execution_date=updated['first_possible_execution_date'],warmup_sessions=new['warmup_sessions'],
        source_manifest=str(source_path),source_manifest_sha256=sha(source_path),
        eligible_factors=new['factor_count'],skipped_factors=selected['history_window_selection']['skipped'],
        statistical_family_size=new['statistical_family_size'],active_backup=str(backup),old_ledger_unchanged=True,
        unsealed_planned_signal_dates=updated['unsealed_planned_signal_dates'],
        superseded_pending_forward=str(archived_pending) if archived_pending else None,
        registered_at_utc=new['registered_at_utc'],calendar_sources=calendar_sources,
        ledger=ledger_status(campaign),contract_sha256=new['sha256'])
    (a.evidence/'registration_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(receipt,ensure_ascii=True))


if __name__=='__main__':main()
