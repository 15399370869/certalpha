"""Prospective single-factor paper accounts, sharing immutable daily inputs.

Only signals sealed on their actual observation day may earn future returns.
No broker calls, historical catch-up signals, candidate selection or retraining.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import io
import json
import sqlite3

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash, get_protocol, load_registry
from .execution_data_quality import require_execution_panel
from .portfolio_execution import REQUIRED_FIELDS, run_portfolio_execution
from .public_factor_values import PublicFactorEvaluator

ROOT = Path(__file__).resolve().parents[1]


def clock():
    return datetime.now(timezone.utc)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def packed(frame):
    stream = io.BytesIO()
    frame.to_parquet(stream)
    return stream.getvalue()


def unpacked(raw):
    return pd.read_parquet(io.BytesIO(raw))


def code_bindings():
    # Bind transitive execution and expression code, not only the runner.
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/'certalpha').rglob('*.py'))}


def connection(root):
    db = sqlite3.connect(Path(root)/'accounts.sqlite3', timeout=5)
    db.row_factory = sqlite3.Row
    return db


def register(root, manifest_path, calendar_path, *, top_n=30, capital_cny=1_000_000,
             first_signal_date=None, derive_warmup=False, history_window_sessions=None, statistical_family_size=None, seal_next_session=False):
    root = Path(root)
    m = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    features = m['features']
    ids = [f['feature_id'] for f in features]
    if ids != m['feature_contract']['feature_ids'] or len(ids) != len(set(ids)):
        raise ValueError('factor roster/order mismatch')
    if not features or not 1 <= top_n <= 100 or capital_cny < 10000:
        raise ValueError('invalid campaign configuration')
    calendar = json.loads(Path(calendar_path).read_text(encoding='utf-8'))
    sessions = calendar['sessions']
    if sessions != sorted(set(sessions)):
        raise ValueError('calendar must contain unique increasing sessions')
    now = clock()
    today = now.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    future = [d for d in sessions if d > today]
    if not future:
        raise ValueError('calendar has no future session')
    first = first_signal_date or future[0]
    from .forward_signal_timing import seal_allowed
    timing_guard={'sessions':sessions,'signal_seal_policy':{'kind':'next_session_preauction'}}
    allowed_overnight=seal_next_session and first in sessions and seal_allowed(timing_guard,first,now)
    if first not in sessions or (first < today and not allowed_overnight):
        raise ValueError('first signal session must be today or later, never backdated')
    ref = 'portfolio_execution@6.0.0'
    contract = dict(schema='single-factor-forward-accounts/v1', registered_at_utc=now.isoformat(),
        first_signal_date=first, sessions=sessions, calendar_sha256=sha(calendar_path),
        source_manifest_sha256=sha(manifest_path), factor_count=len(features),
        factors=[dict(id=f['feature_id'], expression=f['expression'],
                      kind='public' if f.get('library') else 'mined', direction=f.get('direction', 1),
                      **({'trading_design': f['trading_design']} if 'trading_design' in f else {})) for f in features],
        direction_rule='literal frozen expression, higher score bought; never flip after observing outcomes',
        universe_rule='daily current SH/SZ A-share exchange lists, excluding delisting; retained holdings never deleted',
        initial_roster_is_not_permanent=True, warmup_sessions=270,
        execution=dict(top_n=top_n, capital_cny=capital_cny, rebalance_days=5, participation_rate=.01),
        protocol_ref=ref, protocol=get_protocol(ref), registry=load_registry(), code_sha256=code_bindings(),
        timing='same-session after-close signal sealed before next session; t+1 daily execution proxy',
        missing_policy='preserve failures; no imputation of unknown states, old signals, or missing trading days',
        label_horizon=5, statistical_family_size=len(features), formal_delta_u=None,
        live_trading_authorized=False, future_profitability_established=False,
        simulation_scope='daily-bar simulated fills under frozen costs, not real brokerage or auction fills')
    if derive_warmup:
        from .d2_input_assembly import history_requirement
        formula_sessions = history_requirement(m, buffer_sessions=0, strict=True)['formula_sessions']
        # The execution engine reads the 20 observations preceding the signal row.
        execution_sessions = 21
        contract['warmup_sessions'] = max(formula_sessions, execution_sessions)
        contract['warmup_basis'] = dict(formula_sessions=formula_sessions, execution_sessions=execution_sessions)
    if history_window_sessions is not None:
        from .d2_input_assembly import history_requirement
        formula_sessions = history_requirement(m, buffer_sessions=0, strict=True)['formula_sessions']
        if type(history_window_sessions) is not int or history_window_sessions < max(formula_sessions,21):
            raise ValueError('history window is below formula/execution requirements')
        contract['warmup_sessions'] = history_window_sessions
        contract['warmup_basis'] = dict(formula_sessions=formula_sessions, execution_sessions=21)
        contract['history_policy'] = dict(max_sessions=history_window_sessions, older_history='leave_missing',
            historical_backtest_fill=False, insufficient_factor_window='skip_before_registration',
            skipped_factors=m.get('history_window_selection',{}).get('skipped',[]))
    if statistical_family_size is not None:
        if type(statistical_family_size) is not int or statistical_family_size < len(features):
            raise ValueError('statistical family cannot be smaller than retained factors')
        contract['statistical_family_size'] = statistical_family_size
    if seal_next_session:
        contract['signal_seal_policy']=dict(kind='next_session_preauction',cutoff='09:15 Asia/Shanghai',market_date='input panel final exchange session',actual_seal_time='record actual UTC timestamp')
        contract['timing']='after market close through strictly before next exchange-session 09:15; actual seal timestamps retained'
    contract['sha256'] = content_hash(contract)
    for factor in contract['factors']:
        factor_execution(contract, factor)
    root.mkdir(parents=True, exist_ok=False)
    (root/'contract.json').write_text(dumps(contract), encoding='utf-8')
    (root/'source_factor_manifest.json').write_bytes(Path(manifest_path).read_bytes())
    (root/'registry.json').write_text(dumps(contract['registry']), encoding='utf-8')
    with connection(root) as db:
        db.executescript('''
        CREATE TABLE accounts(id TEXT PRIMARY KEY, factor TEXT NOT NULL);
        CREATE TABLE inputs(day TEXT PRIMARY KEY, receipt TEXT NOT NULL, panel BLOB NOT NULL, history BLOB NOT NULL, actions TEXT NOT NULL);
        CREATE TABLE signals(day TEXT, account TEXT, body TEXT NOT NULL, PRIMARY KEY(day,account));
        CREATE TABLE settlements(day TEXT, account TEXT, body TEXT NOT NULL, PRIMARY KEY(day,account));
        CREATE TABLE audit(seq INTEGER PRIMARY KEY, at TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL);
        CREATE TABLE sources(sha256 TEXT PRIMARY KEY, raw BLOB NOT NULL);
        ''')
        for table in ['accounts','inputs','signals','settlements','audit','sources']:
            for operation in ['UPDATE','DELETE']:
                db.execute(f"CREATE TRIGGER no_{operation.lower()}_{table} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT,'immutable forward evidence'); END")
        db.executemany('INSERT INTO accounts VALUES(?,?)', [(f['id'], dumps(f)) for f in contract['factors']])
    return contract


def verified(root):
    c = json.loads((Path(root)/'contract.json').read_text(encoding='utf-8'))
    if c['sha256'] != content_hash({k:v for k,v in c.items() if k!='sha256'}):
        raise ValueError('contract changed')
    if sha(Path(root)/'source_factor_manifest.json') != c['source_manifest_sha256']:
        raise ValueError('factor manifest changed')
    if json.loads((Path(root)/'registry.json').read_text(encoding='utf-8')) != c['registry']:
        raise ValueError('execution registry changed')
    if code_bindings() != c['code_sha256']:
        raise ValueError('frozen code changed; use frozen runtime or register a new version')
    return c


def audit(root, status, body):
    with connection(root) as db:
        db.execute('INSERT INTO audit(at,status,body) VALUES(?,?,?)', (clock().isoformat(),status,dumps(body)))


def validate_bundle(bundle_path, contract):
    """Validate supplied cells AND source coverage; never trust an admission flag."""
    bundle_path = Path(bundle_path)
    b = json.loads(bundle_path.read_text(encoding='utf-8'))
    paths = {}
    for key in ['panel','roster','actions','action_coverage']:
        ref = b[key]; path = (bundle_path.parent/ref['path']).resolve()
        if sha(path) != ref['sha256']:
            raise ValueError('source bytes changed: '+key)
        paths[key] = path
    evidence = b.get('source_files', [])
    if not evidence:
        raise ValueError('raw source receipts missing')
    for item in evidence:
        path = (bundle_path.parent/item['path']).resolve()
        if sha(path) != item['sha256']:
            raise ValueError('raw source evidence changed')
    panel = pd.read_parquet(paths['panel'])
    if panel.empty or panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError('invalid panel dates')
    day = str(panel.index[-1].date())
    local = clock().astimezone(ZoneInfo('Asia/Shanghai'))
    from .forward_signal_timing import seal_allowed
    if not seal_allowed(contract,day,local):
        raise ValueError('only actual current-session after-close capture; no backdated signals')
    if day not in contract['sessions'] or day < contract['first_signal_date']:
        raise ValueError('outside frozen prospective calendar')
    if b.get('adjustment_basis') != 'CSMAR_TOTAL_RETURN_EQUIVALENT':
        raise ValueError('adjustment basis not training-compatible')
    if len(panel) < contract['warmup_sessions']:
        raise ValueError('insufficient factor warm-up history')
    if (REQUIRED_FIELDS|{'limit_status_known'}) - set(panel.columns.get_level_values(0)):
        raise ValueError('missing execution fields')
    roster = json.loads(paths['roster'].read_text(encoding='utf-8'))
    codes = [r['code'] for r in roster]
    if len(codes) != len(set(codes)) or not codes:
        raise ValueError('empty or duplicate current universe')
    if any(r['roster_asof'] != day or r['exchange'] not in {'SH','SZ'} or '退' in r['name'] for r in roster):
        raise ValueError('wrong-date or out-of-scope universe')
    if set(codes) != set(panel['universe_member'].iloc[-1].index[panel['universe_member'].iloc[-1].eq(True)]):
        raise ValueError('current universe coverage mismatch')
    require_execution_panel(panel.tail(1))
    for code in panel['close'].columns:
        # Includes retained names no longer admitted for new purchases.
        for field in ['is_listed','is_delisted','is_suspended','is_st','limit_status_known']:
            value = panel[field,code].iloc[-1]
            if pd.isna(value) or value not in (True,False) or (field=='limit_status_known' and not bool(value)):
                raise ValueError('unknown retained/current security state: '+code+'/'+field)
    coverage = json.loads(paths['action_coverage'].read_text(encoding='utf-8'))
    if coverage.get('through') != day or set(coverage.get('queried_codes',[])) != set(panel['close'].columns):
        raise ValueError('corporate-action query coverage incomplete')
    if coverage.get('action_sha256') != b['actions']['sha256'] or not coverage.get('source_files'):
        raise ValueError('corporate-action evidence unbound')
    for item in coverage['source_files']:
        if item not in evidence:
            raise ValueError('unverified corporate-action source')
    actions = json.loads(paths['actions'].read_text(encoding='utf-8'))
    if not isinstance(actions,list):
        raise ValueError('corporate actions must be explicit records, including verified empty result')
    receipt = dict(day=day, captured_at_utc=clock().isoformat(), bundle_sha256=sha(bundle_path), bundle=b,
                   panel_sha256=sha(paths['panel']), roster_sha256=sha(paths['roster']), source_files=evidence)
    return panel, actions, receipt


def factor_execution(contract, factor):
    execution = dict(contract['execution'])
    if 'trading_design' in factor:
        from .trading_design import validate_design
        design = validate_design(factor['trading_design'])
        execution['rebalance_days'] = design['rebalance_days']
        if 'selection' in design:
            execution['top_n'] = design['selection']['top_n']
        execution['trading_design'] = design
    if type(factor['direction']) is not int or factor['direction'] not in (-1, 1):
        raise ValueError('invalid frozen factor direction')
    return execution


def compute_signals(panel, factors, top_n):
    fields = {k:panel[k].astype(float) for k in ['open','high','low','close','volume','amount']}
    fields['vwap'] = fields['amount']/fields['volume'].replace(0,np.nan)*panel['adjustment_factor'].astype(float)
    evaluator = PublicFactorEvaluator(fields)
    eligible = (panel['universe_member'].iloc[-1].eq(True) & panel['is_listed'].iloc[-1].eq(True)
                & panel['is_delisted'].iloc[-1].eq(False) & panel['is_suspended'].iloc[-1].eq(False)
                & panel['is_st'].iloc[-1].eq(False))
    output = {}
    for f in factors:
        try:
            required = factor_execution({'execution': {'top_n': top_n}}, f)['top_n']
            if f['kind']=='public':
                values = evaluator.evaluate(f['expression'])
            else:
                from .orchestrator import compile_expression
                from .spec import FactorSpec
                values = compile_expression(FactorSpec(factor_id=f['id'], hypothesis='Frozen source factor',
                    economic_rationale='Preserve source manifest hypothesis; no outcome-driven change',
                    expression=f['expression']),panel)(panel)
            row = values.iloc[-1].reindex(eligible.index).where(eligible).replace([np.inf,-np.inf],np.nan).dropna()
            signal = {str(k):float(v)*f['direction'] for k,v in row.items()}
            output[f['id']] = dict(status='SIGNAL_SEALED' if len(signal)>=required else 'INSUFFICIENT_SIGNALS',
                                   scores=signal if len(signal)>=required else {}, valid_stocks=len(signal))
        except Exception as exc:
            output[f['id']] = dict(status='FACTOR_ERROR', scores={}, error=type(exc).__name__+': '+str(exc))
    return output


def capture(root, bundle_path):
    c = verified(root)
    panel, actions, receipt = validate_bundle(bundle_path,c)
    day = receipt['day']
    with connection(root) as db:
        db.execute('BEGIN IMMEDIATE')
        old = db.execute('SELECT receipt FROM inputs WHERE day=?',(day,)).fetchone()
        if old:
            if json.loads(old[0])['bundle_sha256'] != receipt['bundle_sha256']:
                raise ValueError('same-session input revision; original evidence retained')
            return {'status':'IDENTICAL_REPLAY','day':day}
        previous = db.execute('SELECT day,panel FROM inputs ORDER BY day DESC LIMIT 1').fetchone()
        expected = c['first_signal_date'] if previous is None else c['sessions'][c['sessions'].index(previous['day'])+1]
        if day != expected:
            raise ValueError('missing prospective session; no silent catch-up: expected '+expected)
        if previous and not set(unpacked(previous['panel'])['close'].columns) <= set(panel['close'].columns):
            raise ValueError('previous securities/holdings removed from input')
        # Keep source bytes as well as paths; later vendor corrections cannot
        # erase what was actually available to this account.
        b=receipt['bundle']; base=Path(bundle_path).parent
        for ref in [b[k] for k in ['panel','roster','actions','action_coverage']]+b['source_files']:
            raw_source=(base/ref['path']).resolve().read_bytes()
            if sha_bytes(raw_source)!=ref['sha256']:raise ValueError('source changed during capture')
            db.execute('INSERT OR IGNORE INTO sources VALUES(?,?)',(ref['sha256'],raw_source))
        signals = compute_signals(panel,c['factors'],c['execution']['top_n'])
        raw = packed(panel.tail(1)); history = packed(panel.iloc[:-1])
        receipt.update(stored_panel_sha256=hashlib.sha256(raw).hexdigest(),
                       stored_history_sha256=hashlib.sha256(history).hexdigest(),
                       actions_sha256=content_hash(actions),contract_sha256=c['sha256'])
        receipt['sha256'] = content_hash(receipt)
        db.execute('INSERT INTO inputs VALUES(?,?,?,?,?)',(day,dumps(receipt),raw,history,dumps(actions)))
        at = clock().isoformat()
        # A calculation straddling midnight is not a contemporaneous signal.
        from .forward_signal_timing import seal_allowed
        if not seal_allowed(c,day,clock()):
            raise ValueError('signal computation crossed the session date')
        for ident, body in signals.items():
            body.update(day=day,account=ident,sealed_at_utc=at,input_sha256=receipt['sha256'],contract_sha256=c['sha256'])
            body['sha256'] = content_hash(body)
            db.execute('INSERT INTO signals VALUES(?,?,?)',(day,ident,dumps(body)))
    return {'status':'SIGNALS_RECORDED','day':day,'accounts':len(signals)}


def settle(root):
    c = verified(root)
    with connection(root) as db:
        db.execute('BEGIN IMMEDIATE')
        inputs = list(db.execute('SELECT * FROM inputs ORDER BY day'))
        if len(inputs)<2:
            return {'status':'WAITING_FUTURE_EXECUTION_SESSION','settled':0}
        frames=[]
        for row in inputs:
            r=json.loads(row['receipt'])
            if r['sha256']!=content_hash({k:v for k,v in r.items() if k!='sha256'}):
                raise ValueError('input receipt altered')
            if sha_bytes(row['panel'])!=r['stored_panel_sha256'] or sha_bytes(row['history'])!=r['stored_history_sha256'] or content_hash(json.loads(row['actions']))!=r['actions_sha256']:
                raise ValueError('stored input altered')
            frames.append(unpacked(row['panel']))
        main=pd.concat(frames).sort_index(axis=1)
        # Newly listed securities were not members on prior recorded sessions.
        main['universe_member']=main['universe_member'].fillna(False)
        main.attrs['universe_coverage']={'membership_complete':True,'source':'sealed daily exchange rosters'}
        last=inputs[-1]['day']; first=inputs[0]['day']
        # Initial liquidity must use the information captured with the first
        # signal, never a later vendor revision of that warm-up history.
        initial_history=unpacked(inputs[0]['history'])
        history=initial_history.loc[initial_history.index<pd.Timestamp(first)].reindex(columns=main.columns)
        actions=json.loads(inputs[-1]['actions'])
        # No post-hoc rewrite of the economic events already used by the account.
        for prior in inputs[:-1]:
            old=json.loads(prior['actions'])
            prior_events=[a for a in actions if str(a.get('record_date',a.get('ex_date','')))<=prior['day']]
            if sorted(map(dumps,prior_events))!=sorted(map(dumps,[a for a in old if str(a.get('record_date',a.get('ex_date','')))<=prior['day']])):
                raise ValueError('past corporate-action evidence revised')
        count=0; failures={}
        for f in c['factors']:
            ident=f['id']
            if db.execute('SELECT 1 FROM settlements WHERE day=? AND account=?',(last,ident)).fetchone():continue
            saved=list(db.execute('SELECT body FROM signals WHERE account=? ORDER BY day',(ident,)))
            scores=pd.DataFrame(np.nan,index=main.index,columns=main['close'].columns)
            for entry in saved:
                s=json.loads(entry['body'])
                if s['sha256']!=content_hash({k:v for k,v in s.items() if k!='sha256'}):raise ValueError('signal altered')
                from .forward_signal_timing import seal_allowed
                if s['day']<last and not seal_allowed(c,s['day'],pd.Timestamp(s['sealed_at_utc']).to_pydatetime()):
                    raise ValueError('signal was not sealed on its market day')
                for code,value in s['scores'].items():scores.at[pd.Timestamp(s['day']),code]=value
            try:
                result=run_portfolio_execution(scores,main,corporate_actions=actions,history_panel=history,
                    protocol_ref=c['protocol_ref'],protocol_registry_path=str(Path(root)/'registry.json'),**factor_execution(c, f))
                journal=result['trade_journal']
                old=db.execute('SELECT body FROM settlements WHERE account=? ORDER BY day DESC LIMIT 1',(ident,)).fetchone()
                previous_hash=None
                if old:
                    prior=json.loads(old[0]);previous_hash=prior['sha256']
                    if previous_hash!=content_hash({k:v for k,v in prior.items() if k!='sha256'}):raise ValueError('settlement altered')
                    for table in ['daily','positions','orders','trades','actions']:
                        clean=lambda rows:[{k:v for k,v in r.items() if k!='prediction_hash'} for r in rows]
                        past=[r for r in journal.get(table,[]) if r.get('date','')<=prior['day']]
                        if clean(past)!=clean(prior['journal'].get(table,[])):
                            raise ValueError('previous account ledger changed: '+table)
                body=dict(day=last,account=ident,recorded_at_utc=clock().isoformat(),status='SIMULATED',
                    summary=result['summary'],journal=journal,previous_hash=previous_hash,
                    factor_ic=result['factor_ic'],cost_detail=result['cost_detail'],portfolio=result['portfolio'],
                    contract_sha256=c['sha256'],formal_delta_u=None,broker_fills=False)
                body['sha256']=content_hash(body)
                db.execute('INSERT INTO settlements VALUES(?,?,?)',(last,ident,dumps(body)));count+=1
            except Exception as exc:
                failures[ident]=type(exc).__name__+': '+str(exc)
        result={'status':'SETTLED' if not failures else 'PARTIAL_OR_BLOCKED','day':last,'settled':count,'failures':failures}
        db.execute('INSERT INTO audit(at,status,body) VALUES(?,?,?)',(clock().isoformat(),result['status'],dumps(result)))
    return result


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def status(root):
    c=verified(root)
    with connection(root) as db:
        accounts=[]
        for f in c['factors']:
            row=db.execute('SELECT body FROM settlements WHERE account=? ORDER BY day DESC LIMIT 1',(f['id'],)).fetchone()
            signals=db.execute('SELECT COUNT(*) FROM signals WHERE account=?',(f['id'],)).fetchone()[0]
            accounts.append(dict(id=f['id'],signal_days=signals,
                latest_settlement=json.loads(row[0])['summary'] if row else None))
        latest=db.execute('SELECT at,status,body FROM audit ORDER BY seq DESC LIMIT 1').fetchone()
    return dict(contract_sha256=c['sha256'],first_signal_date=c['first_signal_date'],accounts=accounts,
        account_count=len(accounts),latest_attempt=dict(latest) if latest else None,
        formal_delta_u=None,live_trading_authorized=False)
