"""Persistent scheduling around existing, independently gated research workers."""
from datetime import datetime, timedelta
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from .close_automation import execution_lock, TZ
from .durable_steps import save

ROOT = Path(__file__).resolve().parents[1]
LANES = {
    'hmm': ('指数摄取与 HMM', '15:30', 24),
    'market': ('行情工具更新', '18:30', 12),
    'd2_ingest': ('D2 摄取、续采与验收', '18:40', 8),
    'd2_score': ('D2 准入与评分', '18:40', 24),
    'forward': ('前向信号、结算与成熟标签', '15:45', 24),
}


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding='utf-8-sig')) if Path(path).exists() else default


def base(root):
    return Path(root) / 'certalpha_runs/daily_pipeline'


def config(root):
    return read(base(root)/'config.json', {'enabled': False, 'retry_minutes': 20})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def version(root, lane):
    root = Path(root)
    paths = ['certalpha/daily_pipeline.py', 'certalpha/daily_pipeline_actions.py']
    if lane in ('d2_ingest', 'd2_score'):
        paths += ['profiles/pku_certalpha/d2_daily_v1.json', 'certalpha_runs/d2_daily/latest.json',
                  'certalpha/d2_daily_gate.py', 'certalpha_runs/d2_research_v2/latest.json',
                  'profiles/pku_certalpha/d2_rolling_v1.json','certalpha/d2_rolling.py']
    if lane == 'd2_ingest':
        paths += ['scripts/d2_daily_update.py', 'certalpha_runs/d2_daily/active_run.json']
        paths += ['scripts/d2_automated_cycle.py']
    if lane == 'd2_score':
        paths += ['certalpha_runs/d2_rolling/latest.json','certalpha_runs/d2_rolling/active.json']
    if lane == 'hmm':
        paths += ['certalpha_runs/market_current/inputs.json', 'profiles/pku_certalpha/close_automation_inputs.json']
    if lane == 'forward':
        paths += ['certalpha_runs/factor_forward_accounts_20261103_v1/active.json']
    h = hashlib.sha256()
    for rel in paths:
        p = root/rel
        h.update(rel.encode());h.update(p.read_bytes() if p.is_file() else b'MISSING')
    if lane in ('market', 'd2_ingest', 'd2_score'):
        for table in ('TRD_Dalyr', 'CD_Dividend', 'STK_MKT_DALYR'):
            for p in sorted((root/'data_csmar'/table).glob('*.parquet')):
                stat = p.stat();h.update(f'{p}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    return h.hexdigest()


def calendar(root):
    root = Path(root).resolve()
    c = read(root/'profiles/pku_certalpha/d2_daily_v1.json')
    path = (root/c['calendar']).resolve()
    if not path.is_relative_to(root/'certalpha_runs') or sha(path) != c['frozen_files'][c['calendar']]:
        raise ValueError('交易日历绑定失效')
    days = read(path)['sessions']
    if not days or sorted(set(days)) != days:
        raise ValueError('交易日历无效')
    for day in days:
        if datetime.fromisoformat(day).date().isoformat() != day:raise ValueError('交易日历日期无效')
    return days


def window(root, lane, stamp):
    stamp = stamp.astimezone(TZ)
    if lane == 'forward':
        from .daily_pipeline_actions import forward_window
        return forward_window(root, stamp)
    days = calendar(root)
    today = stamp.date().isoformat()
    if today > days[-1]:return {'status': 'CALENDAR_UNAVAILABLE', 'day': None}
    start_time = LANES[lane][1]
    candidates = [d for d in days if d <= today]
    for day in reversed(candidates[-2:]):
        begin = datetime.fromisoformat(day+'T'+start_time).replace(tzinfo=TZ)
        if lane.startswith('d2'):
            following = next((d for d in days if d > day), None)
            end = datetime.fromisoformat(following+'T09:15').replace(tzinfo=TZ) if following else begin.replace(hour=23)
        else:
            end = begin.replace(hour=23, minute=0)
        if begin <= stamp < end:
            return {'status': 'READY', 'day': day, 'deadline': end.isoformat()}
    next_time = next((datetime.fromisoformat(d+'T'+start_time).replace(tzinfo=TZ).isoformat()
                      for d in days if datetime.fromisoformat(d+'T'+start_time).replace(tzinfo=TZ)>stamp), None)
    return {'status': 'WAITING_WINDOW', 'day': None, 'next_check_at': next_time}


def active(root, lane):
    with execution_lock(root, 'pipeline_'+lane+'.lock') as acquired:
        return not acquired


def plan(root, lane, stamp):
    cfg = config(root)
    try:gate = window(root, lane, stamp)
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        gate = {'status': 'CALENDAR_UNAVAILABLE', 'day': None}
    state = read(base(root)/(lane+'.json'), {})
    result = {**gate, 'name': lane, 'label': LANES[lane][0], 'last': state,
              'attempts': state.get('attempts', 0) if state.get('day') == gate.get('day') else 0}
    if not cfg.get('enabled'):
        return {**result, 'status': 'DISABLED', 'next_check_at': None}
    if active(root, lane):
        return {**result, 'status': 'RUNNING', 'next_check_at': None}
    if gate['status'] != 'READY':return result
    if state.get('day') == gate['day']:
        started = datetime.fromisoformat(state.get('started_at', stamp.isoformat()))
        if state.get('status') == 'QUEUED' and stamp-started < timedelta(seconds=45):
            return {**result, 'status': 'QUEUED'}
        if state.get('status') == 'COMPLETED' and state.get('version') == version(root, lane):
            return {**result, 'status': 'SETTLED', 'next_check_at': None}
        if result['attempts'] >= LANES[lane][2]:
            return {**result, 'status': 'RETRY_LIMIT', 'next_check_at': None}
        if state.get('version') != version(root, lane):
            return {**result, 'status': 'READY', 'next_check_at': stamp.isoformat()}
        due = datetime.fromisoformat(state.get('finished_at') or state.get('started_at', stamp.isoformat())) + timedelta(minutes=cfg.get('retry_minutes',20))
        if state.get('status') not in ('RUNNING','INTERRUPTED') and due > stamp:
            return {**result, 'status': 'COOLDOWN', 'next_check_at': due.isoformat() if due < datetime.fromisoformat(gate['deadline']) else None}
    return {**result, 'next_check_at': stamp.isoformat()}


def spawn(root, lane, run_id):
    folder = base(root)/'attempts'/run_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'worker.log').open('ab') as log:
        p = subprocess.Popen([sys.executable, '-B', '-m', 'certalpha.daily_pipeline',
                              '--root', str(root), '--worker', lane, '--run-id', run_id],
                             cwd=root, stdout=log, stderr=log,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                             env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    return p.pid


def tick(root=ROOT, *, stamp=None, launcher=spawn):
    root = Path(root).resolve();stamp = (stamp or datetime.now(TZ)).astimezone(TZ)
    with execution_lock(root, 'pipeline_tick.lock') as acquired:
        if not acquired:return {'status':'BUSY'}
        decisions = []
        for lane in LANES:
            item = plan(root,lane,stamp)
            if item['status'] == 'READY':
                run_id = uuid.uuid4().hex
                state = {'name':lane,'day':item['day'],'deadline':item['deadline'],
                         'run_id':run_id,'status':'QUEUED','started_at':stamp.isoformat(),
                         'attempts':item['attempts']+1,'version':version(root,lane),
                         'last_success':item['last'].get('last_success')}
                save(base(root)/(lane+'.json'),state)
                try:launcher(root,lane,run_id)
                except Exception as exc:
                    state.update(status='FAILED',finished_at=stamp.isoformat(),message=type(exc).__name__)
                    save(base(root)/(lane+'.json'),state)
                item['status'] = state['status']
            decisions.append({k:v for k,v in item.items() if k!='last'})
        result = {'checked_at':stamp.isoformat(),'enabled':config(root).get('enabled',False),'lanes':decisions}
        save(base(root)/'heartbeat.json',result)
        return result


def work(root, lane, run_id, *, action=None):
    from .daily_pipeline_actions import execute
    action = action or execute
    with execution_lock(root, 'pipeline_'+lane+'.lock') as acquired:
        if not acquired:return
        state = read(base(root)/(lane+'.json'),{})
        if state.get('run_id')!=run_id:return
        state.update(status='RUNNING');save(base(root)/(lane+'.json'),state)
        try:
            gate = window(root,lane,datetime.now(TZ))
            if gate['status']!='READY' or gate['day']!=state['day']:
                value={'status':'WAITING','message':'执行窗口已结束，保留本次记录'}
            else:
                value = action(Path(root),lane,state,base(root)/'attempts'/run_id)
            state.update(status=value['status'],result=value,message=value.get('message',''))
            if value.get('retry_consumed') is False:
                state['attempts'] = max(0, state['attempts']-1)
            if value['status']=='COMPLETED':
                state['last_success']={'day':state['day'],'at':datetime.now(TZ).isoformat()}
        except Exception as exc:
            state.update(status='FAILED',message=f'{type(exc).__name__}: {exc}')
        state.update(finished_at=datetime.now(TZ).isoformat(),version=version(root,lane))
        save(base(root)/'attempts'/run_id/'result.json',state)
        save(base(root)/(lane+'.json'),state)


def snapshot(root=ROOT, *, stamp=None):
    stamp=(stamp or datetime.now(TZ)).astimezone(TZ)
    beat=read(base(root)/'heartbeat.json',{})
    age=(stamp-datetime.fromisoformat(beat['checked_at'])).total_seconds() if beat.get('checked_at') else None
    return {'enabled':config(root).get('enabled',False),'heartbeat_at':beat.get('checked_at'),
            'heartbeat_fresh':age is not None and -60 <= age <= 900,
            'scheduler':'Windows Task Scheduler / 每 5 分钟',
            'lanes':[plan(root,lane,stamp) for lane in LANES]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--worker',choices=LANES);p.add_argument('--run-id');p.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.worker:work(a.root,a.worker,a.run_id)
    else:
        result=snapshot(a.root) if a.status else tick(a.root)
        if sys.stdout:print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':main()
