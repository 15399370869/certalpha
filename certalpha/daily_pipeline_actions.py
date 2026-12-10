"""Adapters to existing collectors. Research admission remains with their owners."""
from datetime import datetime
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
from .daily_pipeline import read, sha, base, TZ
from .durable_steps import run_step, save

ACTIVE = 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json'


def forward_window(root, stamp):
    from .forward_daily_service import checked_active, session_state
    from .forward_signal_timing import market_day, deadline
    _, _, _, contract = checked_active(Path(root)/ACTIVE)
    gate = session_state(contract, stamp)
    day = market_day(contract, stamp)
    return {'status': gate, 'day': day,
            'deadline': deadline(contract, day).isoformat() if gate == 'READY' else None}


def resume_candidate(root, day):
    """Only resume the bound active run for this day; never reuse another day."""
    root = Path(root).resolve()
    folder = root/'certalpha_runs/d2_daily'
    latest = read(folder/'latest.json', {})
    if latest.get('session') == day:
        return None  # The existing runner verifies every completed artifact.
    pointer = read(folder/'active_run.json', {})
    if pointer.get('session') != day:
        return None
    run = Path(pointer['run']).resolve()
    if not run.is_relative_to(folder/'runs'):
        raise ValueError('D2 resume path outside daily runs')
    binding = read(run/'_checkpoints/binding.json', {})
    if binding.get('session') != day or binding.get('config_sha256') != sha(root/'profiles/pku_certalpha/d2_daily_v1.json'):
        raise ValueError('D2 resume binding mismatch')
    if not binding.get('code') or any(sha(root/p) != value for p, value in binding['code'].items()):
        raise ValueError('D2 resume code changed; explicit migration required')
    return run


def d2_ingest(root, state, evidence):
    day = state['day']
    resume = resume_candidate(root, day)
    command = [sys.executable, '-B', 'scripts/d2_daily_update.py', '--session', day]
    if resume:command += ['--resume-run', str(resume)]
    rolling = read(root/'profiles/pku_certalpha/d2_rolling_v1.json', {})
    use_cycle = rolling.get('enabled') and rolling.get('scope')=='ROLLING_SHADOW_RESEARCH'
    if use_cycle:
        # This separately approved runtime owns its cycle lock, source refresh,
        # training budget and maturity checks. Never replace its active model.
        command = [sys.executable,'-B','scripts/d2_automated_cycle.py']
    remaining = (datetime.fromisoformat(state['deadline'])-datetime.now(TZ)).total_seconds()
    run_step(root, evidence, 'capture', command, timeout=max(1, min(10800, remaining)))
    cycle = read(root/'certalpha_runs/d2_rolling/automation.json', {}) if use_cycle else None
    if cycle and cycle.get('status') in ('RUNNING','WAITING_COLLECTOR'):
        return {'status':'WAITING','retry_consumed':False,'message':'已有 D2 滚动周期，等待其收据','cycle':cycle}
    if use_cycle and (not cycle or cycle.get('expected_session')!=day or cycle.get('status')=='BLOCKED'):
        return {'status':'FAILED','message':'D2 滚动周期未完成，保留检查点并等待重试','cycle':cycle}
    attempt = read(root/'certalpha_runs/d2_daily/last_attempt.json', {})
    if attempt.get('status') == 'BUSY':
        return {'status':'WAITING','retry_consumed':False,'message':'已有 D2 摄取进程，等待其验收收据'}
    pointer = read(root/'certalpha_runs/d2_daily/latest.json', {})
    if pointer.get('session') != day:
        raise ValueError('D2 collector did not publish the requested session')
    receipt_path = Path(pointer['run'])/'daily_receipt.json'
    if not receipt_path.resolve().is_relative_to(root/'certalpha_runs/d2_daily/runs') or sha(receipt_path) != pointer['receipt_sha256']:
        raise ValueError('D2 receipt binding mismatch')
    receipt = read(receipt_path)
    return {'status':'COMPLETED','message':'当日摄取与验收已完成；评分仍由准入结果决定',
            'admission':receipt['status'],'blockers':receipt['blockers'],
            'receipt':str(receipt_path),'receipt_sha256':pointer['receipt_sha256'],
            'resumed_run':str(resume) if resume else None,'cycle':cycle}


def market(root, state, evidence):
    run_step(root, evidence, 'market', [sys.executable,'-B','-m','certalpha.market_tools','--scheduled'], timeout=900)
    from .market_tools import snapshot
    value = snapshot(root)
    if value.get('target_date') != state['day'] or value.get('errors'):
        return {'status':'WAITING','message':'行情尚未完整覆盖本交易日','update':value.get('update')}
    return {'status':'COMPLETED','message':'当日行情页面数据已更新','session':state['day'],
            'update':value.get('update')}


def hmm(root, state, evidence):
    from .close_automation import execution_lock, child_stage
    with execution_lock(root) as acquired:
        if not acquired:return {'status':'WAITING','retry_consumed':False,'message':'已有收盘任务，等待指数与 HMM 核验'}
        index = child_stage(root, 'index', evidence/'index')
        if index['status'] != 'COMPLETED':
            return {'status':'WAITING','message':index['message'],'index':index}
        result = child_stage(root, 'hmm', evidence/'hmm')
        return {'status':'COMPLETED' if result['status']=='COMPLETED' else 'WAITING',
                'message':result['message'],'hmm':result,'index':index}


def d2_score(root, state, evidence):
    from .close_market_inputs import current_overview
    value = current_overview(root)['d2']
    rolling = read(root/'profiles/pku_certalpha/d2_rolling_v1.json', {})
    if rolling.get('enabled') and rolling.get('scope')=='ROLLING_SHADOW_RESEARCH':
        from .d2_rolling import latest_result
        value = latest_result(root,state['day'])
        if not value:value={'status':'WAITING_SCORE','input_session':None}
    if value.get('input_session') != state['day']:
        return {'status':'WAITING','retry_consumed':False,
                'message':'等待本交易日合格特征；当前特征日期 '+str(value.get('input_session') or '尚未就绪'),'admission':value}
    if value['status'] in ('SCORED','CASH_ONLY') and value.get('score_session') == state['day']:
        path = evidence/'score.json'
        save(path, value)
        save(base(root)/'latest_score.json', {'session':state['day'],'path':str(path),'sha256':sha(path)})
        return {'status':'COMPLETED','message':'已通过准入的当日 D2 评分已保存','admission':value}
    return {'status':'COMPLETED','message':'已检查当日准入；输入未获准评分，等待新证据',
            'admission':value,'prediction_published':False}


def scheduled_forward_task(root, name):
    # The name is data in the environment, never interpolated into shell code.
    script = """$ErrorActionPreference='Stop'
$t=Get-ScheduledTask -TaskName $env:CERTALPHA_FORWARD_TASK
if (@($t.Actions).Count -ne 1 -or $t.Actions[0].Arguments -notlike '*scripts/forward_recovery_daily.py*' -and $t.Actions[0].Arguments -notlike '*scripts\\forward_recovery_daily.py*') { throw 'Unexpected forward task action' }
if ($t.Actions[0].WorkingDirectory.TrimEnd('\\') -ne $env:CERTALPHA_RUNTIME.TrimEnd('\\')) { throw 'Unexpected forward working directory' }
$started=$false
if ($t.State -eq 'Ready') { Start-ScheduledTask -InputObject $t; $started=$true }
$info=$t | Get-ScheduledTaskInfo
@{state=[string]$t.State;started=$started;last_result=$info.LastTaskResult} | ConvertTo-Json -Compress
"""
    result = subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',script],
        capture_output=True,timeout=30,encoding='utf-8',errors='replace',
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
        env={**os.environ,'CERTALPHA_FORWARD_TASK':name,'CERTALPHA_RUNTIME':str(root)})
    if result.returncode:raise RuntimeError('Forward scheduled task unavailable or mismatched; check task registration')
    return json.loads(result.stdout)


def forward(root, state, evidence):
    from .forward_daily_service import checked_active, ledger_status
    active, _, campaign, contract = checked_active(root/ACTIVE)
    ledger = ledger_status(campaign)
    if state['day'] > contract['first_signal_date'] and ledger['inputs'] == 0:
        return {'status':'WAITING','message':'首个前向交易日未封存；需人工处理合同，禁止自动回填','ledger':ledger}
    with sqlite3.connect((campaign/'accounts.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        daily = {name:db.execute('SELECT COUNT(*) FROM '+name+' WHERE day=?',(state['day'],)).fetchone()[0]
                 for name in ('inputs','signals','settlements')}
        mature = [json.loads(row[0]).get('factor_ic',{}).get('n_signal_dates',0)
                  for row in db.execute('SELECT body FROM settlements WHERE day=?',(state['day'],))]
    done = daily['inputs']==1 and daily['signals']==ledger['accounts'] and daily['settlements']==ledger['accounts']
    result = {'status':'COMPLETED' if done else 'WAITING','ledger':ledger,'daily':daily,
              'contract_sha256':contract['sha256'],'matured_ic_dates_max':max(mature,default=0),
              'message':'当日信号与结算已保存；仅对已成熟标签计算指标' if done else '前向恢复任务补充合格数据，信号与结算受原合同门禁控制'}
    if not done:
        task = scheduled_forward_task(root, active['scheduled_task'])
        result.update(task=task,retry_consumed=task['started'])
        if task['state']=='Disabled':result.update(status='FAILED',message='前向计划任务已禁用')
    save(evidence/'forward_status.json',result)
    return result


def execute(root, lane, state, evidence):
    return {'hmm':hmm,'market':market,'d2_ingest':d2_ingest,'d2_score':d2_score,'forward':forward}[lane](root,state,evidence)
