"""Collect and assemble primary prices without capturing signals or settling accounts."""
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
from certalpha.forward_daily_service import checked_active,now,session_state,exclusive,restore_retryable_roster
from certalpha.forward_financial_snapshots import save,sha
from certalpha.current_shsz_universe import assemble_roster
from certalpha.forward_signal_timing import market_day


def main():
    p=argparse.ArgumentParser();p.add_argument('--active',type=Path,required=True)
    p.add_argument('--budget-seconds',type=int,default=600);p.add_argument('--roster-only',action='store_true');a=p.parse_args()
    active,runtime,campaign,contract=checked_active(a.active);day=market_day(contract,now())
    state=session_state(contract,now())
    if state!='READY':print(json.dumps({'status':state}));return 2
    with exclusive(campaign/'daily.lock') as idle:
        if not idle:print('ANOTHER_MARKET_ATTEMPT_RUNNING');return 2
        restore_retryable_roster(campaign,day)
        dest=campaign/'daily_sources'/day;dest.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-u',str(runtime/'scripts/collect_shsz_current_states.py'),'--out',str(dest),'--day',day,'--resume','--deps',active['baostock_dependencies']]
        # The frozen collector may also collect AKShare's risk board in st/.
        # That board is supplementary; it cannot establish ST membership.
        required=('sh_main','sh_star','sz','suspension','limit_up','limit_down')
        if not all((dest/name/'success.json').exists() for name in required):
            subprocess.run(cmd,check=False,timeout=1300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        sources={}
        for name in ('sh_main','sh_star','sz'):
            body=json.loads((dest/name/'data.json').read_text(encoding='utf-8'))
            receipt=json.loads((dest/name/'success.json').read_text(encoding='utf-8'))
            if sha(dest/name/'data.json')!=receipt['data_sha256']:raise ValueError('exchange source changed')
            from certalpha.forward_state_evidence import dated_day
            if dated_day(body['retrieved_at'])!=day:raise ValueError('exchange source is stale')
            table=body['table'];sources[name]=[dict(zip(table['columns'],r)) for r in table['data']]
        roster,excluded=assemble_roster(sources,day);roster_path=dest/'current_roster.json'
        body=dict(day=day,observed_at_utc=datetime.now(timezone.utc).isoformat(),roster=roster,excluded=excluded,
                  sources={n:sha(dest/n/'data.json') for n in sources})
        if not roster_path.exists():save(roster_path,body)
        elif json.loads(roster_path.read_text(encoding='utf-8'))['roster']!=roster:raise ValueError('same-day roster revised')
        from certalpha.st_sources import auxiliary_board,capture_catalog
        members=capture_catalog(dest/'st_hithink_catalog.json',roster,day)
        print(json.dumps(dict(status='ST_ROSTER_VERIFIED',universe=len(roster),st=len(members),
                              auxiliary=auxiliary_board(dest/'st',roster,day,members))),flush=True)
        if a.roster_only:
            seed=campaign/'market_sources'/day/'attempt_calendar_seed'
            for year in (int(day[:4])-1,int(day[:4])):
                candidates=sorted((campaign/'market_sources').glob('*/attempt_*/calendar_'+str(year)+'.json'))
                for candidate in reversed(candidates):
                    data=json.loads(candidate.read_text(encoding='utf-8'))
                    if data.get('error_code')!='0' or not data.get('rows'):continue
                    seed.mkdir(parents=True,exist_ok=True);target=seed/candidate.name
                    if not target.exists():target.write_bytes(candidate.read_bytes())
                    break
            print(json.dumps(dict(status='ROSTER_READY_NO_PRIMARY_MARKET_DOWNLOAD',stocks=len(roster))))
            return 0
        market=campaign/'market_sources'/day;market.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-u',str(runtime/'scripts/collect_forward_market.py'),'--out',str(market),'--day',day,
             '--roster',str(roster_path),'--deps',active['baostock_dependencies'],'--budget-seconds',str(a.budget_seconds)]
        previous=sorted(p for p in (campaign/'market_sources').glob('*/latest.json') if p.parent.name<day)
        if previous:cmd+=['--previous-report',str(previous[-1])]
        subprocess.run(cmd,check=True,timeout=a.budget_seconds+60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        out=campaign/'price_candidates'/day/('attempt_'+str(time.time_ns()));out.parent.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-u',str(runtime/'scripts/assemble_forward_market.py'),'--report',str(market/'latest.json'),
             '--roster',str(roster_path),'--csmar',str(ROOT/'data_csmar'),'--out',str(out)]
        if 'warmup_basis' in contract:
            cmd+=['--warmup-sessions',str(contract['warmup_sessions'])]
        assembled=subprocess.run(cmd,timeout=600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        report=dict(day=day,status='PRICE_CANDIDATE_READY' if assembled.returncode==0 else 'BLOCKED',
                    admission=str(out/'admission.json'),bundle=str(out/'bundle.json') if (out/'bundle.json').exists() else None)
        save(out.parent/('receipt_'+str(time.time_ns())+'.json'),report)
        temp=out.parent/'latest.tmp';temp.write_text(json.dumps(report),encoding='utf-8');os.replace(temp,out.parent/'latest.json')
        return assembled.returncode


if __name__=='__main__':raise SystemExit(main())
