"""Result-blind daily CSMAR signal generation, with immutable input receipts.

This worker cannot certify exchange-calendar completeness or opening fills.
Missing source coverage remains a blocking condition at final acceptance.
"""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .baseline_validation import code_inventory, screening_policy, adjudicate, aligned_rank_ic
from .evaluation_protocol import content_hash
from .forward_campaign import load_contract, _manifest, _write_new, record_signals
from .orchestrator import compile_expression
from .pit_data import get_panel
from .spec import FactorSpec

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['close','high','low','volume','universe_member','has_market_row']


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _verified(path):
    obj=_read(path)
    if obj.get('sha256') != content_hash({k:v for k,v in obj.items() if k!='sha256'}):
        raise ValueError(f'evidence hash mismatch: {Path(path).name}')
    return obj


def _save(path, body):
    obj={**body,'sha256':content_hash(body)}
    _write_new(Path(path),obj,readonly=True)
    return obj


def register_worker(directory):
    root=Path(directory)
    contract=load_contract(root)
    now=datetime.now(timezone.utc)
    if now.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat() >= contract['start_date']:
        raise ValueError('worker method must be registered before forward start')
    if list((root/'signals').glob('*.json')) or list((root/'outcomes').glob('*.json')):
        raise ValueError('cannot change a method after observations')
    if contract['code_manifest'] != _manifest(ROOT):
        raise ValueError('original contract code drift')
    body={'schema':'certalpha.forward-worker-method/v2','registered_at_utc':now.isoformat(),
        'contract_sha256':contract['sha256'],'code_inventory':code_inventory(ROOT),
        'candidate_ids':contract['candidate_ids'], 'first_signal_date':contract['start_date'],
        'signal_session_count':80, 'label_horizon_sessions':5,
        'window_rule':'first 80 CSMAR observed sessions on/after start; missing receipts remain missing; no replacement dates',
        'calendar_limit':'observed CSMAR dates require separate exchange-calendar completeness evidence for formal acceptance',
        'evaluation_rule':'one final evaluation after all first-80 labels mature; daily monitoring reports counts/errors only',
        'warmup_calendar_days':180,'expected_hs300_members':300,'minimum_candidate_coverage':.8,
        'score_rule':'original formula multiplied by frozen direction, PIT membership applied',
        'screening_policy':screening_policy(),
        'secondary_return_window':'execution sessions immediately after the first 80 signal sessions; 80 daily returns',
        'supersedes_method_sha256':'4de186bb1c33eafa416ae063e5204b8d1646d531e03180613eab1250b852b061',
        'supersedes_worker_sha256':'6fc264f0db242d15d8411944dc721276e17874b86c03220e8c64b3a8867cf497',
        'reason':'Resolve 60-observation text versus four 20-session bootstrap blocks before any forward outcome.',
        'independent_history':{'status':'unproven','metrics':None},
        'formal_delta_u':None,'accepted_baseline_count':0,
        'claim_boundary':'Worker registration does not establish factor validity or live execution.'}
    return _save(root/'worker_method_v2.json',body)


def validate_signal_panel(panel, *, day, candidates, method):
    """Pure validation and generation; no future label is accessed."""
    if panel.empty or panel.index.max().date().isoformat()!=day:
        raise ValueError('no complete current-day CSMAR price row')
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError('invalid trading date axis')
    if any(x not in panel.columns.get_level_values(0) for x in FIELDS):
        raise ValueError('required signal fields missing')
    member=panel['universe_member'].iloc[-1]
    if member.isna().any(): raise ValueError('unknown universe membership')
    active=member[member.astype(bool)].index
    if len(active)!=method['expected_hs300_members']:
        raise ValueError(f'HS300 membership does not close: {len(active)}/300')
    market=panel['has_market_row'].iloc[-1].reindex(active)
    if market.isna().any() or not market.astype(bool).all():
        raise ValueError('market source coverage incomplete for PIT universe')
    scores,coverage={},{}
    for item in candidates:
        ident=item['candidate_id']
        spec=FactorSpec(ident,item['hypothesis'],item['economic_rationale'],item['expression'])
        raw=compile_expression(spec,panel)(panel).iloc[-1].reindex(active)*item['direction']
        raw=raw.replace([np.inf,-np.inf],np.nan).dropna()
        coverage[ident]=len(raw)/len(active)
        if coverage[ident]<method['minimum_candidate_coverage']:
            raise ValueError(f'{ident} insufficient signal coverage: {coverage[ident]}')
        scores[ident]={str(k):float(v) for k,v in raw.items()}
    return scores,coverage


def _failure(root, body):
    # Append each distinct failure once. No history is deleted on recovery.
    key=content_hash(body)
    path=root/'worker_failures'/f'{key}.json'
    if not path.exists():
        _save(path,{**body,'recorded_at_utc':datetime.now(timezone.utc).isoformat()})
    return {**body,'failure_receipt':str(path)}


def run_daily(directory):
    root=Path(directory); contract=load_contract(root)
    method=_verified(root/'worker_method_v2.json')
    if method['contract_sha256']!=contract['sha256'] or method['code_inventory']!=code_inventory(ROOT):
        raise ValueError('worker contract or code changed; refusing signal generation')
    now=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')); day=now.date().isoformat()
    if day<contract['start_date']:
        return {'status':'WAITING_FOR_START','today':day,'start_date':contract['start_date'],'new_signals':0}
    if day>contract['end_date']:
        return {'status':'WINDOW_ENDED','new_signals':0}
    if now.hour<18 or (now.hour==18 and now.minute<30):
        return {'status':'WAITING_FOR_1830','new_signals':0}
    receipt_path=root/'input_receipts'/f'{day}.json'
    if receipt_path.exists():
        rec=_verified(receipt_path); sig=_verified(root/'signals'/f'{day}.json')
        if rec['signal_sha256']!=sig['sha256']: raise ValueError('signal receipt mismatch')
        snap=root/rec['input_snapshot_relpath']
        if hashlib.sha256(snap.read_bytes()).hexdigest()!=rec['input_snapshot_sha256']:
            raise ValueError('stored input snapshot modified')
        return {'status':'ALREADY_RECORDED','date':day,'new_signals':0}
    if (root/'signals'/f'{day}.json').exists():
        return _failure(root,{'status':'ORPHAN_SIGNAL_REQUIRES_REVIEW','date':day,'new_signals':0})
    try:
        start=(now.date()-timedelta(days=method['warmup_calendar_days'])).isoformat()
        pit=get_panel(FIELDS,universe='hs300',start=start,end=day,asof_rule='after_close',adjustment='csmar_total_return')
        if pit.metadata.get('source_manifest_anchor','')=='': raise ValueError('missing CSMAR source version')
        scores,coverage=validate_signal_panel(pit.data,day=day,candidates=contract['candidates'],method=method)
    except Exception as exc:
        return _failure(root,{'status':'NO_VERIFIED_CURRENT_DATA','date':day,
                              'reason':f'{type(exc).__name__}: {exc}','new_signals':0})
    snap=root/'input_snapshots'/f'{day}.parquet'
    snap.parent.mkdir(parents=True,exist_ok=True)
    if snap.exists(): raise ValueError('existing input snapshot needs recovery review; refusing overwrite')
    pit.data.to_parquet(snap)
    payload=root/'signal_inputs'/f'{day}.json'
    _write_new(payload,{'signal_date':day,'data_max_date':day,'candidates':scores},readonly=True)
    signal=record_signals(root,payload)
    receipt=_save(receipt_path,{'schema':'certalpha.forward-input-receipt/v1',
        'signal_sha256':signal['sha256'],'contract_sha256':contract['sha256'],
        'method_sha256':method['sha256'],'recorded_at_utc':datetime.now(timezone.utc).isoformat(),
        'signal_date':day,'input_metadata':pit.metadata,'coverage':coverage,
        'input_snapshot_relpath':snap.relative_to(root).as_posix(),
        'input_snapshot_sha256':hashlib.sha256(snap.read_bytes()).hexdigest(),
        'code_inventory_sha256':method['code_inventory']['sha256']})
    return {'status':'SIGNALS_RECORDED','date':day,'new_signals':len(scores),'receipt_sha256':receipt['sha256']}


def final_window(trading_dates, method):
    dates=pd.DatetimeIndex(trading_dates)
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('invalid evaluation calendar')
    dates=dates[dates>=pd.Timestamp(method['first_signal_date'])]
    n,h=method['signal_session_count'],method['label_horizon_sessions']
    if len(dates)<n+h:
        return {'status':'waiting','available_sessions':len(dates),'required_sessions':n+h}
    return {'status':'mature','signal_dates':dates[:n].strftime('%Y-%m-%d').tolist(),
            'return_dates':dates[1:n+1].strftime('%Y-%m-%d').tolist(),
            'last_label_date':dates[n+h-1].strftime('%Y-%m-%d')}


def adjudicate_forward_records(method, records, *, signal_dates, receipt_dates,
                               exchange_calendar_verified=False, execution_audit_verified=False):
    """No caller-provided track label can convert missing evidence into a pass."""
    if len(signal_dates)!=method['signal_session_count'] or list(receipt_dates)!=list(signal_dates):
        return {'status':'insufficient','reason':'first fixed window has missing/extra signal receipts',
                'accepted_factor_ids':[], 'formal_delta_u':None}
    result=adjudicate(method['candidate_ids'],records,policy=method['screening_policy'])
    result['status']='screened_pending_evidence_review'
    result['blocking_evidence']=[]
    if not exchange_calendar_verified: result['blocking_evidence'].append('exchange calendar completeness unverified')
    if not execution_audit_verified: result['blocking_evidence'].append('PIT / costs / corporate actions / ledger review incomplete')
    result['accepted_factor_ids']=[]
    result['formal_delta_u']=None
    result['claim_boundary']='No automatic admission; selection diagnostics and reviewed independent-evidence decision required.'
    return result


def evaluate_mature_window(directory):
    """One final fixed-window replay from saved signals, never regenerated signals."""
    from .frozen_campaign import _load_inputs
    from .portfolio_execution import execution_campaign_identity, run_portfolio_execution
    from .prescreen import daily_rank_ic
    from .trade_journal import validate_journal, export_csv
    from .statistical_validation import InferencePolicy, evaluate_campaign
    root=Path(directory); contract=load_contract(root)
    method=_verified(root/'worker_method_v2.json')
    if method['contract_sha256']!=contract['sha256'] or method['code_inventory']!=code_inventory(ROOT):
        raise ValueError('worker contract/code drift')
    now=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
    if now.date().isoformat()<contract['start_date']:
        return {'status':'WAITING_FOR_START','new_results':0}
    if (root/'final_evaluation'/'report.json').exists():
        return {'status':'ALREADY_EVALUATED','report_sha256':_verified(root/'final_evaluation'/'report.json')['sha256'],'new_results':0}
    # Only calendar and market data are loaded here; no performance statistic is
    # computed until the exact predeclared window has matured.
    pit,actions=_load_inputs(contract['start_date'],now.date().isoformat())
    window=final_window(pit.data.index,method)
    if window['status']!='mature' or now.hour<18:
        return {'status':'WAITING_FOR_FIXED_WINDOW','window':window,'new_results':0}
    from .label_receipts import check_label_receipts
    expected=[]
    for day in window['signal_dates']:
        signal=_verified(root/'signals'/f'{day}.json')
        for ident,values in signal['candidates'].items():
            for code in values:
                expected.append({'sample_id':f'{ident}|{day}|{code}',
                    'contract_sha256':contract['sha256'],'signal_sha256':signal['sha256'],
                    'interval_end_at':str(pit.data.index[pit.data.index.get_loc(pd.Timestamp(day))+
                        method['label_horizon_sessions']].date())+'T15:00:00+08:00'})
    availability=check_label_receipts(root/'label_receipts',expected_samples=expected,
                                     evaluation_at=now.isoformat())
    if availability['status']!='READY':
        return {'status':'WAITING_FOR_LABEL_RECEIPTS','availability':availability,'new_results':0}
    out=root/'final_evaluation'
    _write_new(out/'started.json',{'at':datetime.now(timezone.utc).isoformat(),'method_sha256':method['sha256']},readonly=True)
    try:
        signals=[]
        for day in window['signal_dates']:
            receipt=_verified(root/'input_receipts'/f'{day}.json')
            signal=_verified(root/'signals'/f'{day}.json')
            if receipt['signal_sha256']!=signal['sha256'] or receipt['method_sha256']!=method['sha256']:
                raise ValueError(f'{day}: unbound input receipt')
            recorded=datetime.fromisoformat(signal['recorded_at_utc']).astimezone(ZoneInfo('Asia/Shanghai'))
            if recorded.date().isoformat()!=day or recorded.hour<15 or signal['contract_sha256']!=contract['sha256']:
                raise ValueError(f'{day}: late/backfilled or wrong-contract signal')
            snap=root/receipt['input_snapshot_relpath']
            if hashlib.sha256(snap.read_bytes()).hexdigest()!=receipt['input_snapshot_sha256']:
                raise ValueError(f'{day}: input snapshot modified')
            reproduced,_=validate_signal_panel(pd.read_parquet(snap),day=day,candidates=contract['candidates'],method=method)
            if reproduced!=signal['candidates']: raise ValueError(f'{day}: saved signal not reproducible')
            signals.append(signal)
        data=pit.data
        # Exactly 80 executions; the extra four sessions are used only for the
        # last forward labels, never appended to the selected return window.
        panel=data.loc[window['signal_dates'][0]:window['return_dates'][-1]]
        shared=execution_campaign_identity(panel,protocol_ref=contract['protocol_ref'])
        if shared['identity']['protocol_hash']!=contract['protocol_hash'] or shared['identity']['cost_hash']!=contract['cost_hash']:
            raise ValueError('frozen execution protocol/cost mismatch')
        forward=data['close'].shift(-5)/data['open'].shift(-1)-1
        records={}
        body={'campaign_id':contract['campaign_id'],'candidate_ids':contract['candidate_ids'],
              'dates':window['return_dates'],**shared['identity'],'forward_contract_sha256':contract['sha256']}
        roster={**body,'sha256':content_hash(body)}
        _write_new(out/'roster.json',roster,readonly=True)
        for ident in contract['candidate_ids']:
            row={'candidate_id':ident,'direction':1,'roster_sha256':roster['sha256'],'dates':roster['dates'],
                 'status':'failed','failure_reason':None,'ic_series':[],'net_returns':[],'journal_complete':False}
            try:
                scores=pd.DataFrame({s['signal_date']:s['candidates'][ident] for s in signals}).T
                scores.index=pd.DatetimeIndex(scores.index)
                scores=scores.reindex(index=panel.index,columns=panel['close'].columns)
                ic=aligned_rank_ic(scores,forward.reindex(index=scores.index,columns=scores.columns),window['signal_dates'])
                row['ic_series']=[float(v) if np.isfinite(v) else None for v in ic]
                replay=run_portfolio_execution(scores,panel,corporate_actions=actions['rows'],protocol_ref=contract['protocol_ref'])
                journal=replay['trade_journal']; net=validate_journal(journal)
                if journal['dates']!=roster['dates']: raise ValueError('forward ledger calendar mismatch')
                row.update(status='computed',net_returns=net,journal=journal,journal_complete=journal.get('complete') is True,
                           execution_evidence=replay['execution_evidence'])
                folder=out/'ledgers'/ident; folder.mkdir(parents=True)
                _write_new(folder/'journal.json',journal,readonly=True)
                for table in ('daily','trades','orders','positions','actions'):
                    (folder/f'{table}.csv').write_bytes(export_csv(journal,table))
            except Exception as exc:
                row['failure_reason']=f'{type(exc).__name__}: {exc}'
                if getattr(exc,'partial_journal',None):
                    _write_new(out/'partial_ledgers'/f'{ident}.json',exc.partial_journal,readonly=True)
            _write_new(out/'records'/f'{ident}.json',row,readonly=True); records[ident]=row
        report=adjudicate_forward_records(method,records,signal_dates=window['signal_dates'],receipt_dates=window['signal_dates'])
        report['selection_diagnostics']={i:evaluate_campaign(roster,records,target=i,policy=InferencePolicy()) for i in records}
        for name,key in [('raw_ic','ic_series'),('net_strategy_daily_returns','net_returns'),('config_returns','net_returns')]:
            pd.DataFrame({i:r[key] if len(r[key])==80 else [np.nan]*80 for i,r in records.items()},
                         index=window['return_dates']).to_csv(out/f'{name}.csv',encoding='utf-8-sig')
        report.update(window=window,contract_sha256=contract['sha256'],method_sha256=method['sha256'],
            input_metadata=pit.metadata,corporate_actions_sha256=content_hash(actions),
            historical={'status':'not_independent','metrics':None},evidence_track='forward_only',combined_metric=None)
    except Exception as exc:
        report={'status':'insufficient','reason':f'{type(exc).__name__}: {exc}',
                'window':window,'accepted_factor_ids':[],'formal_delta_u':None,'combined_metric':None,
                'contract_sha256':contract['sha256'],'method_sha256':method['sha256']}
    if code_inventory(ROOT)!=method['code_inventory']:
        report['status']='invalidated_by_source_drift'
    result=_save(out/'report.json',report)
    return {'status':result['status'],'report_sha256':result['sha256'],'new_results':1}
