"""Production state gate, original frozen validation, then optional same-day capture."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import checked_active,now,session_state,exclusive
from certalpha.forward_state_evidence import build_states,verified_states,select_fallback,execution_source_qualified
from certalpha.forward_state_bundle import assemble_state_bundle,verified_action_coverage,verify_existing_panel
from certalpha.forward_financial_snapshots import save,sha
from certalpha.forward_signal_timing import market_day,overnight


def capture_recorded(campaign,day,bundle,factor_count):
    with sqlite3.connect((Path(campaign)/'accounts.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        row=db.execute('SELECT receipt FROM inputs WHERE day=?',(day,)).fetchone()
        count=db.execute('SELECT COUNT(*) FROM signals WHERE day=?',(day,)).fetchone()[0]
    return bool(row and json.loads(row[0])['bundle_sha256']==sha(bundle) and count==factor_count)


def source_summary(states):
    return dict(source_mode=states.get('source_mode','akshare_and_hithink'),
                snapshot_qualified=execution_source_qualified(states) and not states['blocked'])


def existing_bundle(campaign,day):
    stable=campaign/'inbox'/day/'bundle.json'
    if not stable.exists():return None
    bundle=json.loads(stable.read_text(encoding='utf-8'))
    ref=bundle.get('state_evidence')
    if not ref:raise ValueError('existing bundle lacks source-bound state admission')
    path=stable.parent/ref['path']
    if sha(path)!=ref['sha256']:raise ValueError('existing state evidence changed')
    states=verified_states(path)
    if not execution_source_qualified(states):
        raise ValueError('existing single-source admission missing or not qualified')
    if states['day']!=day or states['blocked']:raise ValueError('existing state admission invalid')
    verified_action_coverage(bundle,stable.parent,states)
    verify_existing_panel(bundle,stable.parent,states)
    return dict(bundle=str(stable),status='REPLAY_EXISTING_STATE_BOUND_INPUT',
                **source_summary(states),
                states=str(path),state_ready=states['ready'],expected=states['requested'])


def run(a):
    active,runtime,campaign,contract=checked_active(a.active);day=market_day(contract,now())
    if session_state(contract,now())!='READY':raise ValueError('outside allowed current session')
    out=campaign/'state_admissions'/day/('attempt_'+str(time.time_ns()));out.mkdir(parents=True)
    result=existing_bundle(campaign,day)
    states=None
    if result is None:
        roster=campaign/'daily_sources'/day/'current_roster.json'
        fallback,rejected=select_fallback(campaign/'fallback_sources'/day,roster)
        save(out/'fallback_selection.json',dict(selected=str(fallback),rejected=rejected))
        dated=campaign/'dated_sources'/day/'latest.json'
        if not dated.exists():raise ValueError('dated-bar collection report missing')
        # Pin mutable convenience pointers to immutable, source-hashed copies.
        for name,path in [('fallback.json',fallback),('dated.json',dated)]:
            (out/name).write_bytes(path.read_bytes())
        states=build_states(roster,out/'fallback.json',out/'dated.json',contract['sessions'],
                            st_catalog_path=roster.parent/'st_hithink_catalog.json',
                            **({'capture_contract_path':campaign/'contract.json'} if overnight(contract) else {}))
        save(out/'states.json',states)
        primary=campaign/'price_candidates'/day/'latest.json';candidate=None
        if primary.exists():candidate=json.loads(primary.read_text(encoding='utf-8')).get('bundle')
        result=assemble_state_bundle(candidate,out/'states.json',out/'assembled')
        result['states']=str(out/'states.json')
        result.update(source_summary(states))
    # A dry run also seeds the daily gap analysis. A prior candidate or
    # inbox must not make that diagnostic disappear on a retry.
    if not a.publish or not result.get('bundle'):
        from certalpha.forward_fallback_readiness import inspect_inputs
        try:
            if states is None:
                states=verified_states(result['states'])
            inspect_inputs(states,ROOT/'data_csmar',campaign,out/'fallback_readiness',
                           warmup=contract['warmup_sessions'])
            result['fallback_readiness']=str(out/'fallback_readiness/summary.json')
        except Exception as exc:
            result['fallback_readiness_error']=type(exc).__name__+': '+str(exc)
    result.update(day=day,observed_at_utc=datetime.now(timezone.utc).isoformat(),
                  account_contract_sha256=contract['sha256'],published=False)
    if result.get('bundle'):
        # Fresh interpreter imports the frozen implementation, never patched code.
        code='import sys,json;sys.path.insert(0,sys.argv[1]);from certalpha.factor_forward_accounts import verified,validate_bundle;c=verified(sys.argv[2]);p,a,r=validate_bundle(sys.argv[3],c);print(json.dumps({"status":"FROZEN_VALIDATION_PASSED","stocks":len(p["close"].columns),"sessions":len(p)}))'
        probe=subprocess.run([sys.executable,'-c',code,str(runtime),str(campaign),result['bundle']],
            capture_output=True,text=True,encoding='utf-8',timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        save(out/'frozen_validation.json',dict(returncode=probe.returncode,stdout=probe.stdout,stderr=probe.stderr))
        result['frozen_validation']='PASSED' if probe.returncode==0 else 'FAILED'
        if probe.returncode:result['status']='BLOCKED_FROZEN_VALIDATION'
        elif a.publish:
            with exclusive(campaign/'daily.lock') as idle:
                if not idle:raise ValueError('another account runner active')
                stable=campaign/'inbox'/day/'bundle.json';stable.parent.mkdir(parents=True,exist_ok=True)
                if stable.exists():
                    if stable.read_bytes()!=Path(result['bundle']).read_bytes():raise ValueError('existing daily bundle retained; no same-day replacement')
                else:
                    # Exclusive creation prevents an earlier account input being overwritten.
                    with stable.open('xb') as f:f.write(Path(result['bundle']).read_bytes())
            execution=subprocess.run([sys.executable,'-u',str(runtime/'scripts/factor_forward_daily.py'),
                'tick','--root',str(campaign)],capture_output=True,text=True,encoding='utf-8',timeout=600,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            save(out/'capture.json',dict(returncode=execution.returncode,stdout=execution.stdout,stderr=execution.stderr))
            recorded=execution.returncode==0 and capture_recorded(campaign,day,stable,contract['factor_count'])
            result.update(published=recorded,status='CAPTURED' if recorded else 'BLOCKED_CAPTURE')
    save(out/'result.json',result)
    temp=out.parent/'latest.tmp';temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(temp,out.parent/'latest.json')
    print(json.dumps({k:v for k,v in result.items() if k!='issues'},ensure_ascii=False))
    return 0 if result.get('frozen_validation')=='PASSED' and (not a.publish or result['published']) else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('--active',type=Path,required=True)
    p.add_argument('--publish',action='store_true');a=p.parse_args()
    try:
        _,_,campaign,_=checked_active(a.active)
        with exclusive(campaign/'state_admission.lock') as acquired:
            if not acquired:print('ANOTHER_STATE_ADMISSION_RUNNING');return 2
            return run(a)
    except Exception as exc:
        result=dict(status='BLOCKED_STATE_ADMISSION_ERROR',reason=type(exc).__name__+': '+str(exc),
                    published=False,frozen_validation='NOT_COMPLETED',observed_at_utc=datetime.now(timezone.utc).isoformat())
        # Keep a durable failure even if a missing receipt prevents per-stock work.
        _,_,campaign,contract=checked_active(a.active);day=market_day(contract,now());result['day']=day
        root=campaign/'state_admissions'/day;root.mkdir(parents=True,exist_ok=True)
        save(root/('failure_'+str(time.time_ns())+'.json'),result)
        tmp=root/'latest.tmp';tmp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(tmp,root/'latest.json')
        print(json.dumps(result,ensure_ascii=False));return 2


if __name__=='__main__':raise SystemExit(main())
