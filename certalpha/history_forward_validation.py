"""History-bound replay and actual-clock forward observation. No certification side effects.

GET/precheck only inspect metadata. Workers run in cancellable subprocesses; every
attempt (including failed/cancelled attempts) is retained in the local trial ledger.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

from .evaluation_protocol import content_hash, get_protocol
from .trading_design import validate_design

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'history-forward-validation/v1'
CALENDAR = ROOT / 'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection/calendar_2026.json'
BOUNDARY = '分区间、股票池和冻结成本的条件性观察；不自动入池或认证，不证明未来盈利。'
_processes = {}
_lock = threading.RLock()


def clock():
    return datetime.now(ZoneInfo('Asia/Shanghai'))


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def day(value):
    text = str(value)
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', text):
        raise ValueError('日期必须为 YYYY-MM-DD')
    datetime.strptime(text, '%Y-%m-%d')
    return text


def code_hash():
    return content_hash({p.relative_to(ROOT).as_posix(): sha(p)
                         for p in sorted((ROOT / 'certalpha').rglob('*.py'))})


def owner_alive(pid):
    if not pid:
        return False
    if os.name == 'nt':
        # os.kill(pid, 0) is not a harmless probe on Windows.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied is not proof of death.
        try:
            status = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(status)) or status.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def calendar():
    path = Path(os.environ.get('CERTALPHA_HISTORY_FORWARD_CALENDAR', str(CALENDAR)))
    c = read(path)
    if c.get('sha256') != content_hash({k: v for k, v in c.items() if k != 'sha256'}):
        raise ValueError('交易日历摘要不符')
    if not c.get('sources'):
        raise ValueError('交易日历缺少独立来源')
    for source in c['sources'].values():
        if sha(source['file']) != source['sha256']:
            raise ValueError('交易日历来源文件摘要不符')
    sessions = c['sessions']
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError('交易日历为空、重复或乱序')
    for d in sessions:
        day(d)
    return c


def protected_windows():
    """The independent confirmation contract alone reserves its window."""
    from .evaluation_protocol import default_protocol_ref
    from .holdout import DEFAULT_HOLDOUT_START
    scope = get_protocol(default_protocol_ref('confirm'))['date_range']
    start, end = day(scope['holdout_start']), day(scope['max_end'])
    if start != DEFAULT_HOLDOUT_START or end < start:
        raise ValueError('独立终验区间与封存规则不一致')
    return [(start, end)]


def register_trial(ident, contract):
    from .trial_ledger import increment
    return increment(label='historical factor forward validation', event_type='history_forward_validation',
                     factor_id=contract['run_id'], family_id=content_hash(contract['expression']),
                     protocol_hash=content_hash(contract['protocol']), campaign_id=ident,
                     ast_hash=content_hash({'expression': contract['expression'], 'design': contract['trading_design']}),
                     trial_kind='exploration', selection_reason='explicit history forward validation request; not certification')


def check_window(start, end):
    for left, right in protected_windows():
        if start <= right and end >= left:
            raise ValueError(f'区间与封存确认数据 {left}—{right} 重叠；请使用既有严格确认入口')


def source(workdir, run_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}', run_id):
        raise ValueError('非法 runId')
    path = (Path(workdir) / run_id / 'report_snapshot.json').resolve()
    if not path.is_relative_to(Path(workdir).resolve()):
        raise ValueError('报告路径越界')
    raw = path.read_bytes()
    s = json.loads(raw.decode('utf8'))
    if s.get('runId') != run_id:
        raise ValueError('报告 runId 不匹配')
    return s, hashlib.sha256(raw).hexdigest()


def binding(snapshot, source_sha):
    f = snapshot.get('factor') or {}
    params = f.get('params') or {}
    data = snapshot.get('data') or {}
    runtime = (snapshot.get('evaluation_protocol') or {}).get('runtime') or {}
    design_value = params.get('trading_design', f.get('trading_design'))
    if design_value is None:
        raise ValueError('原记录缺少完整交易设计 trading_design，需在新研究记录中明确标签、周期、平滑和成本协议')
    design = validate_design(design_value)
    direction = f.get('direction', params.get('direction'))
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError('原记录缺少显式方向 direction=1 或 -1；禁止从 IC 推断方向')
    expression = str(f.get('expression') or '').strip()
    if not expression:
        raise ValueError('原记录缺少因子公式')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 150:
        raise ValueError('公式超过 150 个 AST 节点')
    windows = {'delay': 1, 'ts_delta': 1, 'ts_mean': 1, 'ts_std': 1, 'ts_sum': 1,
               'ts_min': 1, 'ts_max': 1, 'ts_rank': 1, 'ema': 1, 'wma': 1,
               'idx_max': 1, 'idx_min': 1, 'ts_quantile': 1, 'ts_count': 1,
               'corr': 2, 'resi': 2, 'rsquare': 2}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in windows:
            pos = windows[node.func.id]
            if len(node.args) <= pos or not isinstance(node.args[pos], ast.Constant) or type(node.args[pos].value) is not int or not 1 <= node.args[pos].value <= 252:
                raise ValueError('时间算子窗口必须为 1—252 的正整数常量，禁止未来位移')
    universe = f.get('universe') or data.get('universe') or runtime.get('universe_id')
    if universe not in ('hs300', 'zz1000', 'a500', 'all'):
        raise ValueError('原记录股票池缺失或不支持')
    provider = str(f.get('data_source') or data.get('source') or runtime.get('data_source') or '').lower()
    if not provider.startswith('csmar') or data.get('adjustment') != 'csmar_total_return' or data.get('asof_rule') != 'after_close':
        raise ValueError('原记录未绑定 CSMAR total-return / after_close 数据合同，不能静默切换数据口径')
    start = day(data.get('start') or runtime.get('date_start'))
    end = day(data.get('end') or runtime.get('date_end'))
    if start > end:
        raise ValueError('原研究区间乱序')
    execution = snapshot.get('portfolio_execution') or {}
    ref = execution.get('protocol_ref') or design['cost_assumption_ref']
    protocol = get_protocol(ref)
    if protocol['stage'] != 'portfolio' or protocol.get('execution_model') == 'opening_auction_v1':
        raise ValueError('原记录未绑定受支持的日线组合执行成本协议')
    if design['cost_assumption_ref'] != ref:
        raise ValueError('交易设计成本引用与执行协议不一致')
    meta = execution.get('execution') or {}
    policy = protocol['cost_model']
    config = dict(top_n=meta.get('top_n', protocol['top_k']['value']),
                  capital_cny=meta.get('capital_cny', policy['initial_aum_cny']),
                  participation_rate=(execution.get('capacity') or {}).get('participation_rate', policy['participation_cap']),
                  rebalance_days=design['rebalance_days'])
    if config['top_n'] is None:
        raise ValueError('组合优化器因子不能隐式变为单因子 Top-K 策略')
    if 'selection' in design and config['top_n'] != design['selection']['top_n']:
        raise ValueError('原执行持股数量与交易设计不一致')
    if meta.get('rebalance_days', design['rebalance_days']) != design['rebalance_days']:
        raise ValueError('原执行再平衡周期与交易设计不一致')
    label = (snapshot.get('evaluation_protocol') or {}).get('protocol', {}).get('label', {})
    if label.get('horizon_trading_days', design['label_horizon_days']) != design['label_horizon_days']:
        raise ValueError('标签期限与原交易设计不一致')
    return dict(run_id=snapshot['runId'], source_sha256=source_sha, name=f.get('name') or f.get('id'),
                expression=expression, direction=direction, universe=universe,
                data_contract={'provider': 'CSMAR', 'adjustment': data['adjustment'], 'asof_rule': data['asof_rule']},
                research_start=start, research_end=end, trading_design=design,
                execution=config, protocol_ref=ref, protocol=protocol,
                original_fingerprints=snapshot.get('fingerprints') or {},
                label='open(t+1) to close(t+h)', embargo_sessions=5)


def precheck(workdir, run_id):
    s, digest = source(workdir, run_id)
    blockers = []
    b = None
    try:
        b = binding(s, digest)
    except (ValueError, KeyError, TypeError) as exc:
        blockers.append(str(exc))
    c = None
    try:
        c = calendar()
    except (OSError, ValueError, KeyError) as exc:
        blockers.append('交易日历不可用：' + str(exc))
    today = clock().date().isoformat()
    earliest = first = None
    if b and c:
        # Counting from calendar start when prior coverage is unavailable is
        # conservative: all h+embargo sessions must be visible after research end.
        after = [d for d in c['sessions'] if d > b['research_end']]
        skip = b['trading_design']['label_horizon_days'] + b['embargo_sessions']
        earliest = after[skip] if len(after) > skip else None
        future = [d for d in c['sessions'] if d > today and (not earliest or d >= earliest)]
        first = future[0] if future and earliest else None
    return dict(schema=SCHEMA, run_id=run_id, factor=s.get('factor'), binding=b,
                binding_hash=content_hash(b) if b else None, blockers=blockers,
                replay_earliest=earliest, replay_latest=min(today, c['sessions'][-1]) if c else None,
                first_forward_session=first, calendar_sha256=c['sha256'] if c else None,
                calendar_start=c['sessions'][0] if c else None,
                calendar_end=c['sessions'][-1] if c else None,
                protected_windows=protected_windows(), data_readiness='NOT_QUERIED',
                readiness_note='此预检查不读取行情；启动后逐项核对字段、日期、成员与公司行动，缺口立即中断。',
                independence='UNPROVEN', claim_boundary=BOUNDARY)


class Store:
    def __init__(self, workdir):
        self.workdir = Path(workdir).resolve()
        self.root = self.workdir / 'history_forward'
        self.path = self.root / 'trials.sqlite3'

    @contextmanager
    def db(self):
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.executescript('''CREATE TABLE IF NOT EXISTS trials (
            id TEXT PRIMARY KEY, run_id TEXT NOT NULL, request_key TEXT NOT NULL,
            contract TEXT NOT NULL, state TEXT NOT NULL, owner INTEGER, result TEXT,
            UNIQUE(run_id,request_key));
            CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, trial TEXT, at TEXT, stage TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS captures (trial TEXT, day TEXT, panel BLOB, scores BLOB, actions TEXT,
                receipt TEXT, PRIMARY KEY(trial,day));
            CREATE TRIGGER IF NOT EXISTS contract_immutable BEFORE UPDATE OF contract ON trials
                BEGIN SELECT RAISE(ABORT,'immutable contract'); END;
            CREATE TRIGGER IF NOT EXISTS capture_immutable BEFORE UPDATE ON captures
                BEGIN SELECT RAISE(ABORT,'immutable capture'); END;
            CREATE TRIGGER IF NOT EXISTS capture_no_delete BEFORE DELETE ON captures
                BEGIN SELECT RAISE(ABORT,'immutable capture'); END;
            CREATE TRIGGER IF NOT EXISTS trial_no_delete BEFORE DELETE ON trials
                BEGIN SELECT RAISE(ABORT,'immutable trial'); END;
            CREATE TRIGGER IF NOT EXISTS event_no_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT,'immutable event'); END;
            CREATE TRIGGER IF NOT EXISTS event_no_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT,'immutable event'); END;''')
        try:
            with db:
                yield db
        finally:
            db.close()

    def event(self, db, ident, stage, body):
        db.execute('INSERT INTO events(trial,at,stage,body) VALUES(?,?,?,?)',
                   (ident, clock().isoformat(), stage, dumps(body)))

    def view(self, run_id, ident=None):
        # Viewing a historical row must not create a database or enqueue research.
        if not self.path.exists():
            return [] if ident is None else None
        with self.db() as db:
            rows = db.execute('SELECT * FROM trials WHERE run_id=? ORDER BY rowid DESC', (run_id,)).fetchall()
            out = []
            for row in rows:
                if ident and row['id'] != ident:
                    continue
                state = row['state']
                if state in ('RUNNING', 'QUEUED') and row['owner'] != os.getpid():
                    # A restarted server cannot silently restart an exposed replay.
                    if not owner_alive(row['owner']):
                        state = 'INTERRUPTED'
                        db.execute('UPDATE trials SET state=? WHERE id=?', (state, row['id']))
                        self.event(db, row['id'], state, {'reason': '任务所属服务已退出；不自动重跑已暴露区间'})
                events = [dict(at=r['at'], stage=r['stage'], **json.loads(r['body']))
                          for r in db.execute('SELECT * FROM events WHERE trial=? ORDER BY seq', (row['id'],))]
                out.append(dict(id=row['id'], state=state, contract=json.loads(row['contract']),
                                result=json.loads(row['result']) if row['result'] else None, events=events))
        if ident:
            if not out:
                raise ValueError('本历史记录不存在该验证任务')
            return out[0]
        return out

    def create(self, run_id, body, *, launch=True):
        if set(body) - {'mode', 'start', 'end', 'request_id', 'auto_advance'}:
            raise ValueError('接口不接受公式、方向、路径或参数替换')
        if 'auto_advance' in body and (body.get('mode') != 'prospective' or type(body['auto_advance']) is not bool):
            raise ValueError('自动推进只适用于新登记的真实前向观察')
        mode = body.get('mode')
        if mode not in ('replay', 'prospective'):
            raise ValueError('请选择 replay 或 prospective')
        key = str(body.get('request_id', ''))
        if not re.fullmatch(r'[A-Za-z0-9_-]{8,80}', key):
            raise ValueError('缺少合法幂等请求编号')
        with _lock:
            if self.path.exists():
                with self.db() as db:
                    previous = db.execute('SELECT id,contract FROM trials WHERE run_id=? AND request_key=?', (run_id, key)).fetchone()
                if previous:
                    if json.loads(previous['contract'])['request'] != body:
                        raise ValueError('同一请求编号对应不同参数')
                    return self.view(run_id, previous['id'])
            p = precheck(self.workdir, run_id)
            if p['blockers']:
                raise ValueError('；'.join(p['blockers']))
            c = calendar()
            if p['calendar_sha256'] != c['sha256']:
                raise ValueError('预检查后日历发生改变')
            b = p['binding']
            if mode == 'replay':
                start, end = day(body.get('start')), day(body.get('end'))
                if not p['replay_earliest'] or start < p['replay_earliest'] or end < start or end > p['replay_latest']:
                    raise ValueError('回放日期必须在研究期、标签成熟期及 embargo 之后且不晚于当前日历范围')
                if start not in c['sessions'] or end not in c['sessions']:
                    raise ValueError('起止日期必须为已验证交易日')
                check_window(start, end)
            else:
                if body.get('start') or body.get('end'):
                    raise ValueError('真实前向首日由实际登记时间和交易日历确定，禁止回填')
                start, end = p['first_forward_session'], c['sessions'][-1]
                if not start:
                    raise ValueError('无可登记的下一交易日，请补齐日历')
                check_window(start, end)
            contract = dict(schema=SCHEMA, **b, mode=mode, request=body, registered_at=clock().isoformat(),
                            start=start, end=end, calendar=c, code_sha256=code_hash(),
                            evidence_class='SUBSEQUENT_WINDOW_DIAGNOSTIC' if mode == 'replay' else 'ACTUAL_TIME_OBSERVATION',
                            independent_oos_verified=False, claim_boundary=BOUNDARY)
            ident = 'hfv_' + content_hash({'run': run_id, 'request': key})[:24]
            contract['trial_ledger_id'] = register_trial(ident, contract)
            contract['sha256'] = content_hash(contract)
            with self.db() as db:
                db.execute('INSERT INTO trials VALUES(?,?,?,?,?,?,?)',
                           (ident, run_id, key, dumps(contract), 'QUEUED' if mode == 'replay' else 'WAITING_DATA', os.getpid(), None))
                self.event(db, ident, 'REGISTERED', {'reason': '冻结当前历史记录；未取得独立样本外认证'})
            if mode == 'replay' and launch:
                self.launch(run_id, ident)
            return self.view(run_id, ident)

    def advance_due(self):
        """Only opted-in trials. Never submit an earlier date to a worker."""
        now = clock()
        today = now.date().isoformat()
        if not self.path.exists() or now.strftime('%H:%M') < '16:30':
            return []
        with self.db() as db:
            rows = db.execute("""SELECT id,run_id,contract FROM trials WHERE state IN ('WAITING_DATA','OBSERVING')
                AND NOT EXISTS (SELECT 1 FROM captures WHERE trial=trials.id AND day=?)""", (today,)).fetchall()
        launched = []
        for row in rows:
            c = json.loads(row['contract'])
            if (c['mode'] == 'prospective' and c['request'].get('auto_advance') is True
                    and c['start'] <= today <= c['end'] and today in c['calendar']['sessions']):
                self.launch(row['run_id'], row['id'])
                launched.append(row['id'])
        return launched

    def launch(self, run_id, ident):
        with _lock:
            trial = self.view(run_id, ident)
            if trial['state'] == 'RUNNING':
                return trial
            c = trial['contract']
            allowed = ('QUEUED',) if c['mode'] == 'replay' else ('WAITING_DATA', 'OBSERVING')
            if trial['state'] not in allowed:
                raise ValueError('终止任务不自动重跑；失败与已使用区间记录保留')
            with self.db() as db:
                if db.execute('UPDATE trials SET state=?,owner=? WHERE id=? AND state=?',
                              ('RUNNING', os.getpid(), ident, trial['state'])).rowcount != 1:
                    raise ValueError('观察任务状态已改变，请刷新')
                self.event(db, ident, 'RUNNING', {'reason': '启动独立后台进程'})
            log = self.root / (ident + '.log')
            with log.open('a', encoding='utf8') as stream:
                try:
                    process = subprocess.Popen([sys.executable, '-m', 'certalpha.history_forward_validation', str(self.workdir), run_id, ident],
                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                except OSError as exc:
                    with self.db() as db:
                        db.execute('UPDATE trials SET state=? WHERE id=?', ('FAILED', ident))
                        self.event(db, ident, 'ERROR', {'failure_stage': 'launch', 'reason': str(exc)})
                    raise
            _processes[ident] = process
            def monitor():
                code = process.wait()
                with _lock, self.db() as db:
                    row = db.execute('SELECT state FROM trials WHERE id=?', (ident,)).fetchone()
                    if row['state'] == 'RUNNING':
                        db.execute('UPDATE trials SET state=? WHERE id=?', ('FAILED', ident))
                        self.event(db, ident, 'PROCESS_EXIT', {'reason': f'后台进程退出 {code}，未产生完整结果；查看 {log.name}'})
                    _processes.pop(ident, None)
            threading.Thread(target=monitor, daemon=True).start()
            return self.view(run_id, ident)

    def cancel(self, run_id, ident):
        with _lock:
            t = self.view(run_id, ident)
            if t['state'] in ('COMPLETED', 'CANCELLED', 'FAILED', 'INTERRUPTED'):
                return t
            with self.db() as db:
                db.execute('UPDATE trials SET state=? WHERE id=?', ('CANCELLED', ident))
                self.event(db, ident, 'CANCELLED', {'reason': '用户中断；已有观测和错误保留'})
            process = _processes.get(ident)
            if process and process.poll() is None:
                process.terminate()
            return self.view(run_id, ident)


def inputs(contract, end):
    """Existing PIT gateway only. No external fetch, guessed adjustments or ffill."""
    import pandas as pd
    from .pit_data import FIELD_CONTRACTS, get_panel, get_corporate_actions
    from .portfolio_execution import REQUIRED_FIELDS
    # Avoid sealed data even in the signal warmup. Up to three years is a bound,
    # not an assertion that every formula has a finite 270-day lookback.
    start = (pd.Timestamp(contract['start']) - pd.Timedelta(days=1095)).date().isoformat()
    start = max(start, contract['calendar']['sessions'][0])
    for left, right in protected_windows():
        if start <= right and contract['start'] > right:
            start = (pd.Timestamp(right) + pd.Timedelta(days=1)).date().isoformat()
    check_window(start, end)
    fields = {n.id for n in ast.walk(ast.parse(contract['expression'], mode='eval'))
              if isinstance(n, ast.Name) and n.id in FIELD_CONTRACTS}
    p = get_panel(sorted(REQUIRED_FIELDS | {'limit_status_known'} | fields), contract['universe'], start, end,
                  asof_rule='after_close', adjustment='csmar_total_return', availability_lag=0)
    a = get_corporate_actions(codes=p.data['close'].columns, start=contract['start'], end=end)
    return p.data, a['rows'], {'pit': p.metadata, 'corporate_actions': a}


def evaluate(contract, panel, actions, end, *, sealed_scores=None):
    import numpy as np
    import pandas as pd
    from .execution_data_quality import inspect_execution_panel
    from .orchestrator import compile_expression
    from .spec import FactorSpec, LabelSpec, Source
    from .trading_design import apply_design
    from .portfolio_execution import run_portfolio_execution
    panel = panel.loc[:end].copy()
    # Verify warmup sessions too: a missing warmup bar changes rolling windows.
    warmup_expected = pd.DatetimeIndex([d for d in contract['calendar']['sessions']
                                       if str(panel.index[0].date()) <= d <= end]) if len(panel) else pd.DatetimeIndex([])
    if panel.empty or not panel.index.equals(warmup_expected):
        raise ValueError('calendar_gap stage=warmup date=' + ','.join(warmup_expected.difference(panel.index).strftime('%Y-%m-%d')))
    sessions = [d for d in contract['calendar']['sessions'] if contract['start'] <= d <= end]
    expected = pd.DatetimeIndex(sessions)
    selected = panel.loc[contract['start']:end].copy()
    if not selected.index.equals(expected):
        missing = expected.difference(selected.index).strftime('%Y-%m-%d').tolist()
        extra = selected.index.difference(expected).strftime('%Y-%m-%d').tolist()
        raise ValueError(f'calendar_gap stage=data date={missing or extra} field=session')
    quality = inspect_execution_panel(panel)
    if quality['problems']:
        raise ValueError('data_gap stage=data ' + dumps(quality['problems']))
    active = panel['universe_member'].eq(True) & panel['is_listed'].eq(True) & ~panel['is_delisted'].eq(True)
    for field in ('has_market_row', 'limit_status_known', 'is_one_price_limit_up', 'is_one_price_limit_down'):
        values = panel[field]
        bad = active & (values.isna() | ~values.isin([True, False, 0, 1]))
        if field in ('has_market_row', 'limit_status_known'):
            bad |= active & ~panel['is_suspended'].eq(True) & ~values.eq(True)
        if bad.any().any():
            i, j = np.argwhere(bad.to_numpy())[0]
            raise ValueError(f'data_gap stage=data date={panel.index[i].date()} security={values.columns[j]} field={field}')
    coverage = panel.attrs.get('universe_coverage', {})
    if not coverage.get('membership_complete'):
        raise ValueError('universe_gap stage=data field=universe_member 历史股票池覆盖未证明')
    spec = FactorSpec(factor_id=contract['run_id'], hypothesis='', economic_rationale='',
                      expression=contract['expression'], params={},
                      label=LabelSpec(horizon=contract['trading_design']['label_horizon_days']), source=Source())
    def compute(p):
        try:
            out = compile_expression(spec, p)(p)
        except Exception as exc:
            raise ValueError(f'signal_gap stage=signal {type(exc).__name__}: {exc}') from exc
        if not isinstance(out, pd.DataFrame) or not out.index.equals(p.index) or not out.columns.equals(p['close'].columns):
            raise ValueError('公式输出日期/证券轴不匹配')
        return out.astype(float) * contract['direction']
    raw = compute(panel)
    if len(panel) > 1:
        pd.testing.assert_frame_equal(raw.iloc[:-1], compute(panel.iloc[:-1]), check_exact=False, rtol=1e-10, atol=1e-12)
    # Smoothing uses prior context; the update schedule is anchored to trial start.
    design = contract['trading_design']
    if design['smoothing']['method'] == 'sma':
        raw = raw.rolling(design['smoothing']['window'], min_periods=design['smoothing']['window']).mean()
    schedule = {**design, 'smoothing': {'method': 'none', 'window': 1}}
    scores = apply_design(raw.loc[expected], schedule)
    eligible = active.loc[expected] & ~selected['is_suspended'].eq(True)
    bad = eligible & ~np.isfinite(scores)
    if bad.any().any():
        i, j = np.argwhere(bad.to_numpy())[0]
        raise ValueError(f'signal_gap stage=signal date={expected[i].date()} security={scores.columns[j]} field=factor')
    if (scores.where(eligible).notna().sum(axis=1) < contract['execution']['top_n']).any():
        raise ValueError('signal_gap 有效信号少于冻结 Top-K；禁止缩小持仓数')
    scores = scores.where(active.loc[expected])
    if sealed_scores is not None:
        pd.testing.assert_frame_equal(scores.loc[sealed_scores.index], sealed_scores, check_exact=False, rtol=1e-10, atol=1e-12)
    result = None
    if len(expected) >= 2:
        result = run_portfolio_execution(scores, selected, corporate_actions=actions,
                    protocol_ref=contract['protocol_ref'], history_panel=panel.loc[panel.index < expected[0]], **contract['execution'])
    h = design['label_horizon_days']
    labels = selected['close'].astype(float).shift(-h) / selected['open'].astype(float).shift(-1) - 1
    rows = []
    for i in range(max(0, len(expected) - h)):
        x, y = scores.iloc[i].where(eligible.iloc[i]), labels.iloc[i]
        valid = x.notna() & np.isfinite(y)
        if (x.notna() & ~np.isfinite(y)).any():
            raise ValueError(f'label_gap date={expected[i].date()} field=forward_return')
        rho = x[valid].corr(y[valid], method='spearman') if valid.sum() >= 3 and x[valid].nunique() > 1 and y[valid].nunique() > 1 else None
        rows.append(dict(date=str(expected[i].date()), n=int(valid.sum()), rankic=float(rho) if rho is not None and np.isfinite(rho) else None))
    values = pd.Series([r['rankic'] for r in rows if r['rankic'] is not None], dtype=float)
    mean = float(values.mean()) if len(values) else None
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0
    prediction = dict(rankic=mean, icir=mean/sd if sd > 0 else None, valid_days=len(values),
                      mature_days=len(rows), pending_label_days=min(h, len(expected)), daily=rows,
                      icir_definition='每日截面 RankIC 均值 / 样本标准差，未年化；标签重叠，非独立显著性检验',
                      status='DESCRIPTIVE_ONLY', investment_signal_supported=None)
    quarters = {}
    for row in rows:
        key = str(pd.Timestamp(row['date']).to_period('Q'))
        quarters.setdefault(key, []).append(row['rankic'])
    prediction['windows'] = [dict(window=k, valid_days=len(v := [x for x in vals if x is not None]),
                                  rankic=float(np.mean(v)) if v else None) for k, vals in quarters.items()]
    from .validation_study_metrics import rolling
    signal_ic = pd.Series([r['rankic'] for r in rows], index=expected[:len(rows)], dtype=float)
    prediction['rolling'] = rolling(signal_ic.reindex(expected), h)
    return dict(implementation='VALIDATED', prediction=prediction, execution=result,
                forward_days=len(expected) if contract['mode'] == 'prospective' else 0,
                scope=dict(start=contract['start'], end=end, universe=contract['universe'], label=contract['label'],
                           protocol_hash=content_hash(contract['protocol']), code_sha256=contract['code_sha256'],
                           panel_sha256=quality['panel_sha256']),
                evidence_class=contract['evidence_class'], claim_boundary=BOUNDARY), scores


def worker(workdir, run_id, ident):
    from .paper_trading import pack, unpack
    store = Store(workdir)
    t = store.view(run_id, ident)
    if t['state'] in ('COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'):
        return
    c = t['contract']
    stage = 'contract'
    try:
        if c['sha256'] != content_hash({k: v for k, v in c.items() if k != 'sha256'}):
            raise ValueError('冻结合同摘要不符')
        if code_hash() != c['code_sha256'] or get_protocol(c['protocol_ref']) != c['protocol']:
            raise ValueError('代码或执行成本协议已变化；禁止原地替换冻结配置')
        end = c['end']
        last = None
        if c['mode'] == 'prospective':
            now = clock()
            end = now.date().isoformat()
            if end > c['end']:
                raise ValueError('冻结交易日历已到期，禁止推测下一年度交易日')
            if end < c['start'] or end not in c['calendar']['sessions'] or now.strftime('%H:%M') < '15:30':
                with store.db() as db:
                    db.execute('UPDATE trials SET state=? WHERE id=? AND state=?', ('WAITING_DATA', ident, 'RUNNING'))
                    store.event(db, ident, 'WAITING_DATA', {'reason': '等待登记后的交易日 15:30 及完整同日数据'})
                return
            with store.db() as db:
                last = db.execute('SELECT * FROM captures WHERE trial=? ORDER BY day DESC LIMIT 1', (ident,)).fetchone()
            if last and last['day'] == end:
                with store.db() as db:
                    db.execute('UPDATE trials SET state=? WHERE id=? AND state=?', ('OBSERVING', ident, 'RUNNING'))
                return
            expected = [d for d in c['calendar']['sessions'] if c['start'] <= d <= end]
            with store.db() as db:
                captured = [r[0] for r in db.execute('SELECT day FROM captures WHERE trial=? ORDER BY day', (ident,))]
            if captured != expected[:-1]:
                raise ValueError('forward_capture_gap：存在未在当日封存的信号，禁止历史补算冒充前向观察')
        stage = 'data'
        panel, actions, receipts = inputs(c, end)
        sealed = None
        if last:
            old = unpack(last['panel'])
            pd = __import__('pandas')
            pd.testing.assert_frame_equal(old, panel.reindex(index=old.index, columns=old.columns), check_exact=True, check_dtype=False)
            prior_actions = [a for a in actions if a.get('record_date', a.get('ex_date', '')) <= last['day']]
            if content_hash(prior_actions) != content_hash(json.loads(last['actions'])):
                raise ValueError('历史公司行动发生变化')
            sealed = unpack(last['scores'])
        stage = 'evaluation'
        result, scores = evaluate(c, panel, actions, end, sealed_scores=sealed)
        # Clock is checked again after computation. An overnight run cannot backdate a receipt.
        if c['mode'] == 'prospective' and clock().date().isoformat() != end:
            raise ValueError('计算跨过当日截止时间，禁止倒签信号')
        result['input_receipts'] = receipts
        with store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT state FROM trials WHERE id=?', (ident,)).fetchone()[0] in ('CANCELLED', 'INTERRUPTED', 'FAILED', 'COMPLETED'):
                return
            if c['mode'] == 'prospective':
                raw, raw_scores = pack(panel), pack(scores)
                receipt = dict(captured_at=clock().isoformat(), panel_sha256=hashlib.sha256(raw).hexdigest(),
                               scores_sha256=hashlib.sha256(raw_scores).hexdigest(), sources=receipts)
                db.execute('INSERT INTO captures VALUES(?,?,?,?,?,?)',
                           (ident, end, raw, raw_scores, dumps(actions), dumps(receipt)))
            state = 'COMPLETED' if c['mode'] == 'replay' or end == c['end'] else 'OBSERVING'
            db.execute('UPDATE trials SET state=?,result=? WHERE id=?', (state, dumps(result), ident))
            store.event(db, ident, state, {'reason': '实现检查成功；投资信号支持度仍需独立评估', 'date': end})
    except Exception as exc:
        with store.db() as db:
            db.execute('UPDATE trials SET state=? WHERE id=? AND state<>?', ('FAILED', ident, 'CANCELLED'))
            store.event(db, ident, 'ERROR', {'failure_stage': stage, 'failure_type': type(exc).__name__, 'reason': str(exc)})
        print(f'{stage}: {type(exc).__name__}: {exc}', flush=True)


def start_auto_advance(workdir):
    import logging
    stop = threading.Event()
    store = Store(workdir)
    def loop():
        while not stop.is_set():
            try:
                store.advance_due()
            except Exception:
                logging.getLogger(__name__).exception('自动推进前向观察失败')
            stop.wait(120)
    threading.Thread(target=loop, name='history-forward', daemon=True).start()
    return stop


if __name__ == '__main__':
    worker(*sys.argv[1:4])
