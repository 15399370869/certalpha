"""Durable, bounded close-of-day jobs. Scheduling and buttons share this runner."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, time as day_time, timedelta
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import uuid
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo('Asia/Shanghai')
STAGES = ('index', 'hmm', 'd2', 'mvo')
DEFAULTS = {'enabled': False, 'start_time': '15:30', 'retry_minutes': 20, 'max_attempts': 24}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


@contextmanager
def database(root):
    folder = Path(root) / 'certalpha_runs/close_automation'
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / 'jobs.sqlite3', timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.executescript('''
          CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, session TEXT NOT NULL,
            trigger TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
            finished_at TEXT, signature TEXT NOT NULL, message TEXT NOT NULL DEFAULT '');
          CREATE TABLE IF NOT EXISTS stages (run_id TEXT NOT NULL, name TEXT NOT NULL,
            status TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(run_id,name));
        ''')
        db.execute('INSERT OR IGNORE INTO settings VALUES (1,?)', (dumps(DEFAULTS),))
        db.commit()
        yield db
        db.commit()
    finally:
        db.close()


def settings(root):
    with database(root) as db:
        return json.loads(db.execute('SELECT body FROM settings WHERE id=1').fetchone()[0])


def configure(root, body):
    if not isinstance(body, dict) or set(body) - set(DEFAULTS):
        raise ValueError('仅接受自动运行开关、开始时间、重试间隔和次数')
    with database(root) as db:
        result = json.loads(db.execute('SELECT body FROM settings WHERE id=1').fetchone()[0])
        result.update(body)
        if type(result['enabled']) is not bool:
            raise ValueError('enabled 必须为布尔值')
        try:
            start = day_time.fromisoformat(result['start_time'])
        except (TypeError, ValueError):
            raise ValueError('开始时间需要 HH:MM') from None
        if len(result['start_time']) != 5 or not day_time(15, 10) <= start <= day_time(22):
            raise ValueError('收盘任务开始时间须在 15:10 至 22:00')
        for key, low, high in (('retry_minutes', 5, 60), ('max_attempts', 1, 24)):
            if type(result[key]) is not int or not low <= result[key] <= high:
                raise ValueError(f'{key} 须在 {low} 至 {high} 范围内')
        db.execute('UPDATE settings SET body=? WHERE id=1', (dumps(result),))
    return result


def eligibility(root, clock, config):
    from .close_market_inputs import expected_close
    try:
        session = expected_close(root, now=clock)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None, 'CALENDAR_UNAVAILABLE', '交易日历不可用或已过期，计算已阻断'
    if session != clock.date().isoformat():
        return None, 'WAITING_CLOSE', '等待当日交易收盘；非交易日不自动补算历史'
    if clock.time().replace(tzinfo=None) < day_time.fromisoformat(config['start_time']):
        return None, 'WAITING_CLOSE', '等待设定的收盘任务开始时间'
    if clock.hour >= 23:
        return None, 'CUTOFF', '已到 23:00 截止时间，保留缺口记录'
    return session, 'READY', '可检查当日数据'


@contextmanager
def execution_lock(root, name='execution.lock'):
    folder = Path(root) / 'certalpha_runs/close_automation'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'1'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def signature(root, *, hmm_only=False):
    # Version cache identity includes code plus input/model pointers. Stage adapters
    # still verify referenced bytes before returning any current result.
    paths = ['certalpha/close_automation.py', 'certalpha/close_market_inputs.py',
             'certalpha/close_index_source.py', 'certalpha/hmm_market_observer.py',
             'certalpha/hmm_label_protocol.py', 'scripts/publish_hmm_current.py',
             'profiles/pku_certalpha/d2_daily_v1.json',
             'profiles/pku_certalpha/close_automation_inputs.json',
             'certalpha_runs/market_current/inputs.json']
    if not hmm_only:
        paths += ['certalpha/close_d2_status.py', 'certalpha_runs/d2_daily/latest.json',
                  'certalpha_runs/d2_research_v2/latest.json', 'certalpha_runs/d2_daily/last_failure.json']
    h = hashlib.sha256()
    for rel in paths:
        p = Path(root) / rel
        h.update(rel.encode()); h.update(p.read_bytes() if p.is_file() else b'MISSING')
    # A pointer alone cannot detect repaired/deleted files. These lightweight stat
    # stamps wake the scheduler; execution still verifies full content hashes.
    root = Path(root).resolve()
    refs = set()
    def bounded(ref):
        path = (root / ref).resolve()
        if path.is_relative_to(root / 'certalpha_runs'):
            refs.add(path)
            return path
        return None
    for rel in ('certalpha_runs/market_current/market.csv', 'certalpha_runs/market_current/calendar.csv',
                'certalpha_runs/market_current/hmm_latest.json'):
        bounded(rel)
    try:
        config = json.loads((root / 'profiles/pku_certalpha/d2_daily_v1.json').read_text(encoding='utf-8-sig'))
        for ref in ([config['calendar']] if hmm_only else config['frozen_files']):
            bounded(ref)
        if not hmm_only:
            pointer = json.loads((root / 'certalpha_runs/d2_daily/latest.json').read_text(encoding='utf-8'))
            receipt = bounded(str(Path(pointer['run']) / 'daily_receipt.json'))
            if receipt:
                value = json.loads(receipt.read_text(encoding='utf-8'))
                for rel in value.get('files_sha256', {}):
                    bounded(str(receipt.parent / rel))
    except (OSError, ValueError, KeyError, TypeError):
        h.update(b'INCOMPLETE_REFERENCES')
    for p in sorted(refs):
        try:
            stat = p.stat()
            h.update(f'{p}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
        except OSError:
            h.update(f'{p}:MISSING'.encode())
    return h.hexdigest()


def stage_action(root, name, evidence):
    from .close_market_inputs import current_overview, calculate_current_hmm
    from .close_index_source import refresh, WaitingData
    clock = datetime.now(TZ)
    session, state, message = eligibility(root, clock, settings(root))
    if not session:
        return {'status': 'BLOCKED', 'message': message}
    if name == 'index':
        overview = current_overview(root, include_d2=False)
        if overview['hmm'].get('can_calculate'):
            return {'status': 'COMPLETED', 'message': '当日已登记指数输入核验通过', 'session': session}
        try:
            return refresh(root, session, evidence)
        except WaitingData as exc:
            return {'status': 'WAITING_DATA', 'message': str(exc)}
    if name == 'hmm':
        overview = current_overview(root, include_d2=False)
        if not overview['hmm'].get('can_calculate'):
            return {'status': 'WAITING_DATA', 'message': '等待当日完整指数日线与交易日历'}
        binding = signature(root, hmm_only=True)
        stamp = Path(root) / 'certalpha_runs/market_current/automation_version.json'
        prior = json.loads(stamp.read_text()) if stamp.exists() else {}
        if overview['hmm']['status'] == 'CURRENT' and prior.get('signature') == binding:
            latest = overview['hmm']
        else:
            latest = calculate_current_hmm(root)
            from scripts.publish_hmm_current import _write
            _write(stamp, {'signature': signature(root, hmm_only=True)})
        return {'status': 'COMPLETED', 'message': '当日 HMM 已保存', 'result': latest,
                'reused': overview['hmm']['status'] == 'CURRENT' and prior.get('signature') == binding}
    if name == 'd2':
        from .close_d2_status import producer_status
        value = current_overview(root)['d2']
        value['producer'] = producer_status(root, session)
        state = value['status']
        if state == 'SCORED':
            return {'status': 'COMPLETED', 'message': '已通过准入的当日 D2 截面评分完成', 'result': value}
        blocked = state in ('BLOCKED', 'EVIDENCE_BLOCKED', 'CALENDAR_UNAVAILABLE') or value['producer']['contract_status'] == 'BLOCKED'
        return {'status': 'BLOCKED' if blocked else 'WAITING_DATA',
                'message': 'D2 当日输入尚未通过验收' if blocked else '等待 D2 日更采集器的当日验收收据', 'result': value}
    if name == 'mvo':
        return {'status': 'BLOCKED', 'message': '每日 MVO 尚未接入任务中心；需绑定 PIT 基准、风险输入与执行合同'}
    raise ValueError('未知阶段')


def child_stage(root, name, evidence, timeout=300):
    evidence.mkdir(parents=True, exist_ok=True)
    output = evidence / 'result.json'
    command = [sys.executable, '-B', '-m', 'certalpha.close_automation', '--root', str(root),
               '--stage', name, '--output', str(output)]
    with (evidence / 'worker.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=root, stdout=log, stderr=log,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), start_new_session=os.name != 'nt',
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return {'status': 'FAILED', 'message': '阶段超过 300 秒，已停止工作进程'}
    if code or not output.exists():
        return {'status': 'FAILED', 'message': '工作进程失败，详情见本次 worker.log'}
    return json.loads(output.read_text(encoding='utf-8'))


def worker_active(root):
    for name in ('execution.lock', 'stage.lock'):
        with execution_lock(root, name) as acquired:
            if not acquired:
                return True
    return False


def schedule_plan(root=ROOT, *, now=None, check_lock=True):
    clock = (now or datetime.now(TZ)).astimezone(TZ)
    config = settings(root)
    day, gate, message = eligibility(root, clock, config)
    active = worker_active(root) if check_lock else False
    today = clock.date().isoformat()
    with database(root) as db:
        previous = db.execute('SELECT * FROM runs WHERE session=? ORDER BY started_at DESC LIMIT 1', (today,)).fetchone()
        counts = {r[0]: r[1] for r in db.execute('SELECT trigger,COUNT(*) FROM runs WHERE session=? GROUP BY trigger', (today,))}
        states = [r[0] for r in db.execute('SELECT status FROM stages WHERE run_id=?', (previous['id'],))] if previous else []
    result = {'status': gate, 'message': message, 'next_check_at': None,
              'active': active, 'can_run': gate == 'READY' and not active,
              'automatic_attempts': counts.get('scheduled', 0), 'manual_attempts': counts.get('manual', 0),
              'remaining_attempts': max(0, config['max_attempts'] - counts.get('scheduled', 0))}
    def next_session_time():
        if gate == 'CALENDAR_UNAVAILABLE':
            return None
        try:
            c = json.loads((Path(root) / 'profiles/pku_certalpha/d2_daily_v1.json').read_text(encoding='utf-8-sig'))
            days = json.loads((Path(root) / c['calendar']).read_text(encoding='utf-8-sig'))['sessions']
            return next(datetime.fromisoformat(d + 'T' + config['start_time']).replace(tzinfo=TZ).isoformat()
                        for d in days if d >= today and
                        datetime.fromisoformat(d + 'T' + config['start_time']).replace(tzinfo=TZ) > clock)
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            return None
    if active:
        result.update(status='RUNNING', message='收盘任务正在运行，完成后更新下一次检查时间')
    elif not config['enabled']:
        result.update(status='DISABLED', message='自动运行已暂停，可在允许时间手动执行')
    elif gate != 'READY':
        result['next_check_at'] = next_session_time()
    elif previous and previous['status'] in ('RUNNING', 'INTERRUPTED') and result['remaining_attempts'] > 0:
        result.update(status='READY', message='发现中断记录，将重新核对已保存结果', next_check_at=clock.isoformat())
    elif previous and previous['signature'] == signature(root) and len(states) == len(STAGES) and set(states) <= {'COMPLETED', 'BLOCKED'}:
        result.update(status='SETTLED', message='本版本可执行阶段已完成，等待输入更新', next_check_at=next_session_time())
    elif result['remaining_attempts'] == 0:
        result.update(status='RETRY_LIMIT', message='今日自动尝试次数已用完，仍可手动重试', next_check_at=next_session_time())
    else:
        due = clock
        if previous:
            due = max(clock, datetime.fromisoformat(previous['finished_at'] or previous['started_at']) + timedelta(minutes=config['retry_minutes']))
        if due.date() != clock.date() or due.hour >= 23:
            result.update(status='CUTOFF', message='今日已无可用重试窗口', next_check_at=next_session_time())
        else:
            result.update(status='COOLDOWN' if due > clock else 'READY',
                          message='等待下次数据检查' if due > clock else '等待调度器提交', next_check_at=due.isoformat())
    return result


def tick(root=ROOT, *, trigger='scheduled', now=None, runner=child_stage):
    root = Path(root).resolve()
    clock = (now or datetime.now(TZ)).astimezone(TZ)
    config = settings(root)
    if trigger == 'scheduled' and not config['enabled']:
        return {'status': 'DISABLED'}
    session, state, message = eligibility(root, clock, config)
    if not session:
        return {'status': state, 'message': message}
    with execution_lock(root) as acquired:
        if not acquired:
            return {'status': 'RUNNING', 'message': '已有收盘任务正在运行'}
        with execution_lock(root, 'stage.lock') as no_orphan:
            if not no_orphan:
                return {'status': 'RUNNING', 'message': '上次工作进程仍在保存结果，等待完成'}
        # Acquiring the OS lock proves no other coordinator is alive. An abandoned
        # RUNNING row is recoverable; completed receipts are never removed.
        with database(root) as db:
            db.execute("UPDATE runs SET status='INTERRUPTED',finished_at=?,message=? WHERE status='RUNNING'",
                       (clock.isoformat(), '上次服务中断；本次重新核对各阶段已保存结果'))
        if trigger == 'scheduled':
            plan = schedule_plan(root, now=clock, check_lock=False)
            if plan['status'] != 'READY':
                return plan
        run_id = uuid.uuid4().hex
        with database(root) as db:
            db.execute('INSERT INTO runs(id,session,trigger,status,started_at,signature) VALUES (?,?,?,?,?,?)',
                       (run_id, session, trigger, 'RUNNING', clock.isoformat(), signature(root)))
        results = []
        try:
            for name in STAGES:
                evidence = root / 'certalpha_runs/close_automation/runs' / run_id / name
                with database(root) as db:
                    db.execute('INSERT INTO stages VALUES (?,?,?,?)', (run_id, name, 'RUNNING', '{}'))
                try:
                    if name == 'hmm' and results[0]['status'] != 'COMPLETED':
                        value = {'status': 'WAITING_DATA' if results[0]['status'] == 'WAITING_DATA' else 'BLOCKED',
                                 'message': '指数输入尚未通过本次核验，HMM 未执行', 'upstream': 'index'}
                    else:
                        value = runner(root, name, evidence)
                    if value.get('status') not in ('COMPLETED', 'WAITING_DATA', 'BLOCKED', 'FAILED'):
                        raise ValueError('阶段返回无效状态')
                except Exception as exc:
                    value = {'status': 'BLOCKED' if isinstance(exc, (ValueError, KeyError)) else 'FAILED',
                             'message': f'{type(exc).__name__}: {exc}'}
                results.append(value)
                with database(root) as db:
                    db.execute('UPDATE stages SET status=?,body=? WHERE run_id=? AND name=?',
                               (value['status'], dumps(value), run_id, name))
            states = {r['status'] for r in results}
            status = 'COMPLETED' if states == {'COMPLETED'} else ('FAILED' if 'FAILED' in states else 'PARTIAL')
            summary = '；'.join(f'{n}: {v["message"]}' for n, v in zip(STAGES, results))
            with database(root) as db:
                db.execute('UPDATE runs SET status=?,finished_at=?,message=?,signature=? WHERE id=?',
                           (status, (clock if now else datetime.now(TZ)).isoformat(), summary, signature(root), run_id))
            return {'status': status, 'run_id': run_id, 'session': session}
        except BaseException:
            with database(root) as db:
                db.execute("UPDATE runs SET status='INTERRUPTED',finished_at=? WHERE id=?",
                           (datetime.now(TZ).isoformat(), run_id))
            raise


def snapshot(root=ROOT, *, now=None):
    config = settings(root)
    clock = (now or datetime.now(TZ)).astimezone(TZ)
    day, gate, message = eligibility(root, clock, config)
    plan = schedule_plan(root, now=clock)
    with database(root) as db:
        runs = []
        for row in db.execute('SELECT * FROM runs ORDER BY started_at DESC LIMIT 20').fetchall():
            item = dict(row)
            item['stages'] = [{'name': s['name'], 'status': s['status'], **json.loads(s['body'])}
                              for s in db.execute('SELECT * FROM stages WHERE run_id=? ORDER BY rowid', (row['id'],))]
            runs.append(item)
        successes = {}
        for row in db.execute('''SELECT s.name,r.id,r.session,r.finished_at FROM stages s JOIN runs r ON s.run_id=r.id
                                WHERE s.status='COMPLETED' ORDER BY r.started_at DESC'''):
            successes.setdefault(row['name'], dict(row))
    if not plan['active']:
        for item in runs:
            if item['status'] == 'RUNNING':
                item['status'] = 'INTERRUPTED'
                for stage in item['stages']:
                    if stage['status'] == 'RUNNING':
                        stage.update(status='INTERRUPTED', message='工作进程已结束，等待恢复核对')
    from .daily_pipeline import snapshot as pipeline_snapshot
    return {'settings': config, 'expected_session': day, 'gate': gate, 'message': message,
            'pipeline': pipeline_snapshot(root, stamp=clock),
            'runs': runs, 'schedule': plan, 'last_successes': successes,
            'timezone': 'Asia/Shanghai', 'service_required': True}


class CloseScheduler:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.stop_event = threading.Event()
        self.thread = None
        self.process = None
        self.lock = threading.Lock()

    def submit(self, trigger='manual'):
        with self.lock:
            if self.process and self.process.poll() is None:
                return {'status': 'RUNNING', 'already_running': True}
            config = settings(self.root)
            _, gate, message = eligibility(self.root, datetime.now(TZ), config)
            if gate != 'READY':
                return {'status': gate, 'message': message}
            plan = schedule_plan(self.root)
            if plan['active']:
                return {'status': 'RUNNING', 'already_running': True}
            if trigger == 'scheduled' and plan['status'] != 'READY':
                return plan
            folder = self.root / 'certalpha_runs/close_automation'
            with (folder / 'coordinator.log').open('a', encoding='utf-8') as log:
                self.process = subprocess.Popen([sys.executable, '-B', '-m', 'certalpha.close_automation',
                    '--root', str(self.root), '--trigger', trigger], cwd=self.root, stdout=log, stderr=log,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            return {'status': 'QUEUED', 'already_running': False}

    def start(self):
        def loop():
            while not self.stop_event.is_set():
                try:
                    if settings(self.root)['enabled']:
                        self.submit('scheduled')
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception('Close scheduler tick failed')
                self.stop_event.wait(60)
        self.thread = threading.Thread(target=loop, name='close-scheduler', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        # An admitted coordinator finishes independently and retains the OS lock.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--trigger', choices=('manual', 'scheduled'), default='manual')
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.stage:
        try:
            with execution_lock(args.root, 'stage.lock') as acquired:
                if not acquired:
                    raise ValueError('另一个工作进程仍在运行')
                result = stage_action(args.root, args.stage, args.output.parent)
        except Exception as exc:
            result = {'status': 'BLOCKED' if isinstance(exc, (ValueError, KeyError)) else 'FAILED',
                      'message': f'{type(exc).__name__}: {exc}'}
        args.output.write_text(dumps(result), encoding='utf-8')
    else:
        print(dumps(tick(args.root, trigger=args.trigger)))


if __name__ == '__main__':
    main()
