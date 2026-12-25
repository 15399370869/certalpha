"""MCP-first daily route; complements and retries are scoped to actual gaps."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,sys,time

from . import forward_daily_service as service
from .forward_daily_service import exclusive
from .forward_financial_snapshots import sha
from .forward_mcp_priority import read
from .forward_mixed_inputs import primary_index
from .forward_state_evidence import select_fallback

def now():return service.now()
def ledger_status(campaign):return service.ledger_status(campaign)


def version(campaign,day):
    """Version controls reuse of BLOCKED analysis only, never grants admission."""
    payload={}
    for name in ('dated_sources','mcp_required'):
        path=campaign/name/day/'latest.json'
        if path.exists():
            r=read(path);payload[name]={k:sha(Path(v)/'success.json') for k,v in r.get('selected',{}).items()}
    receipt=campaign/'csmar_action_sources'/day/'latest.json'
    if receipt.exists():
        evidence=read(receipt)
        payload['csmar_actions']={str(receipt):sha(receipt),**{p:sha(Path(p)) for p in evidence['sha256']}}
    payload['primary']={str(k):sha(p) for k,(p,_) in primary_index(campaign,day).items()}
    repo=Path(__file__).resolve().parents[1]
    payload['code']={n:sha(repo/'certalpha'/n) for n in ('forward_mixed_inputs.py','forward_csmar_actions.py','forward_mcp_priority.py','forward_market_inputs.py','forward_csmar_history.py')}
    payload['roster']=sha(campaign/'daily_sources'/day/'current_roster.json')
    payload['csmar']={str(p):sha(p) for table in ('CD_Dividend','TRD_Dalyr') for p in (repo/'data_csmar'/table).glob('*.parquet')
                      if table=='CD_Dividend' or p.name[:4] in (str(int(day[:4])-1),day[:4])}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def attempt_mcp(active_path,*,market_budget,financial_budget,runner):
    from .forward_signal_timing import market_day,deadline
    active,runtime,campaign,contract=service.checked_active(active_path);stamp=now();day=market_day(contract,stamp)
    state=service.session_state(contract,stamp)
    if state!='READY':return dict(status=state,day=day,ledger=ledger_status(campaign))
    root=campaign/'after_close_service';root.mkdir(exist_ok=True)
    with exclusive(root/'service.lock') as acquired:
        if not acquired:return dict(status='ANOTHER_DAILY_SERVICE_RUNNING',day=day)
        out=root/day/('attempt_'+str(time.time_ns()));out.mkdir(parents=True)
        repo=Path(__file__).resolve().parents[1];stages={};reused=[]
        def stage(name,script,args,limit):
            seconds=(deadline(contract,day)-now()).total_seconds()
            if market_day(contract,now())!=day or seconds<=0:stages[name]=2;return 2
            cmd=[sys.executable,'-u',str(repo/'scripts'/script),*map(str,args)]
            stages[name]=runner(cmd,out/(name+'.log'),min(seconds,limit));return stages[name]
        def reuse(name,path):
            reused.append(name);stages[name]=0;(out/(name+'.log')).write_text('REUSED '+str(path),encoding='utf-8')
        def finish(status,**extra):
            result=dict(day=day,observed_at_utc=datetime.now(timezone.utc).isoformat(),status=status,
                source_policy='HITHINK_MCP_FIRST_EXISTING_PRIMARY_GAPS_ONLY',stages=stages,reused_stages=reused,
                ledger=ledger_status(campaign),run_path=str(out),formal_delta_u=None,live_trading_authorized=False,**extra)
            body=json.dumps(result,ensure_ascii=False,indent=2)
            (out/'result.json').write_text(body,encoding='utf-8');tmp=root/'latest.tmp';tmp.write_text(body,encoding='utf-8');os.replace(tmp,root/'latest.json')
            return result
        roster=campaign/'daily_sources'/day/'current_roster.json'
        if stage('roster','prepare_forward_primary.py',['--active',active_path,'--roster-only'],1400)!=0 or not roster.exists():
            return finish('PARTIAL_OR_BLOCKED',reason='ROSTER_NOT_READY')
        try:fallback,_=select_fallback(campaign/'fallback_sources'/day,roster);reuse('snapshot',fallback)
        except (ValueError,KeyError,OSError):
            stage('snapshot','collect_forward_fallback.py',['--roster',roster,'--day',day,'--out',campaign/'fallback_sources'/day],450)
            try:fallback,_=select_fallback(campaign/'fallback_sources'/day,roster)
            except (ValueError,KeyError,OSError):return finish('PARTIAL_OR_BLOCKED',reason='CROSS_SOURCE_SNAPSHOT_NOT_READY')
        dated=campaign/'dated_sources'/day/'latest.json'
        def full(path):
            if not path.exists():return False
            r=read(path);return r.get('day')==day and r.get('roster_sha256')==sha(roster) and r.get('requested',0)>0 and r.get('captured')==r['requested']
        if full(dated):reuse('dated',dated)
        else:stage('dated','collect_forward_dated_bars.py',['--active',active_path,'--roster',roster,'--day',day,'--fallback',fallback,'--out',dated.parent,'--budget-seconds',market_budget],market_budget+180)
        if not dated.exists():return finish('PARTIAL_OR_BLOCKED',reason='DATED_OBSERVATIONS_NOT_READY')
        seed=campaign/'state_admissions'/day/'latest.json'
        if not seed.exists() or not read(seed).get('fallback_readiness'):
            stage('seed','assemble_forward_state_bundle.py',['--active',active_path],1200)
        if not seed.exists() or not read(seed).get('fallback_readiness'):
            return finish('WAITING_EVIDENCE',reason='INITIAL_SOURCE_BOUND_READINESS_MISSING')
        required=campaign/'mcp_required'/day/'latest.json'
        if full(required):reuse('mcp_required',required)
        else:stage('mcp_required','collect_forward_mcp_required.py',['--active',active_path,'--roster',roster,'--campaign',campaign,'--day',day,'--out',required.parent,'--budget-seconds',market_budget],market_budget+180)
        if not full(required):
            terminal=required.exists() and read(required).get('retryable_remaining')==0
            return finish('WAITING_EVIDENCE' if terminal else 'PARTIAL_OR_BLOCKED',reason='MCP_REQUIRED_QUERIES_PENDING',mcp_report=str(required))
        csmar=campaign/'csmar_action_sources'/day/'latest.json'
        if csmar.exists():reuse('csmar_actions',csmar)
        elif active.get('csmar_action_evidence'):stage('csmar_actions','collect_forward_csmar_actions.py',['--active',active_path],360)
        # An unchanged blocked result is reused; no repeated 5,223-stock assembly.
        marker=campaign/'mcp_assembled'/day/'blocked_version.json';mixed=marker.parent/'latest.json'
        before=version(campaign,day)
        if marker.exists() and read(marker).get('version')==before and mixed.exists():reuse('mixed_before',mixed)
        else:
            rc=stage('mixed_before','assemble_forward_mcp_inputs.py',['--active',active_path],1200)
            if rc not in (0,2) or not marker.exists() or read(marker).get('version')!=before:
                return finish('PARTIAL_OR_BLOCKED',reason='MIXED_INPUT_ASSEMBLY_FAILED_OR_CHANGED')
        if not mixed.exists():return finish('PARTIAL_OR_BLOCKED',reason='MIXED_INPUT_ASSEMBLY_FAILED')
        material=read(mixed);gap=Path(material['gap_plan']);plan=read(gap)
        if plan['jobs']:
            stage('primary_gaps','collect_forward_primary_gaps.py',['--plan',gap,'--out',campaign/'primary_gap_sources'/day,
                '--deps',active['baostock_dependencies'],'--budget-seconds',market_budget,'--active',active_path],market_budget+120)
        after=version(campaign,day)
        if after!=before:
            rc=stage('mixed_after','assemble_forward_mcp_inputs.py',['--active',active_path],1200)
            if rc not in (0,2) or not marker.exists() or read(marker).get('version')!=after:
                return finish('PARTIAL_OR_BLOCKED',reason='MIXED_INPUT_REASSEMBLY_FAILED_OR_CHANGED')
            material=read(mixed)
        else:reuse('mixed_after',mixed)
        admission=None;_bundle_sentinel=material.get('bundle')
        if _bundle_sentinel:
            admission=stage('admission','assemble_forward_state_bundle.py',['--active',active_path,'--publish'],1200)
        if admission == 0:
            from .forward_publication import activate_sealed_candidate, pending_candidate
            main_pointer=campaign.parent/'active.json'
            if main_pointer.exists():
                pending=pending_candidate(main_pointer)
                if pending and Path(active_path).resolve()==pending[0]:
                    activate_sealed_candidate(main_pointer)
        financial=campaign/'financial_sources'/day/'latest.json'
        if financial.exists() and read(financial).get('captured_tables')==24:reuse('financial',financial)
        else:stage('financial','collect_forward_financials.py',['--active',active_path,'--roster',roster,'--day',day,'--out',financial.parent,'--budget-seconds',financial_budget],financial_budget+30)
        # Three no-progress complement rounds stop the same-day retry loop.
        counter=marker.parent/'primary_no_progress.json';old=read(counter).get('rounds',0) if counter.exists() else 0
        rounds=old+1 if after==before and plan['jobs'] and stages.get('primary_gaps')!=0 else 0
        counter.write_text(json.dumps(dict(rounds=rounds)),encoding='utf-8')
        status='DAILY_COMPLETED' if admission==0 else 'PARTIAL_OR_BLOCKED' if stages.get('primary_gaps') not in (None,0) and rounds<3 else 'WAITING_EVIDENCE'
        if admission==0:
            if stages.get('financial')!=0:status='PARTIAL_OR_BLOCKED'
            elif not read(financial).get('full_stock_period_coverage',False):status='DAILY_COMPLETED_WITH_FINANCIAL_GAPS'
        return finish(status,mcp_report=str(required),mixed_report=str(mixed),complement_plan=str(gap),
            primary_no_progress_rounds=rounds,state_admission_returncode=admission,
            reason=None if admission==0 else ('INPUT_BUNDLE_NOT_GENERATED' if not _bundle_sentinel else 'STATE_ADMISSION_FAILED'))
