"""Freeze a separate prospective net-return plan, without consuming holdout.

This is a planning gate, not an evaluator. Registration cannot authorize a
profitability claim; execution remains blocked until the adapter is certified.
"""
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from .evaluation_protocol import content_hash, get_protocol
from .tsfresh_forward_contract import verify_contract
from .evaluation_access import EvaluationAccessLedger


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _added_source_files(body):
    """A new imported module is also code drift, even if old files still match."""
    bound = {str(Path(p).resolve()) for p in body['input_files_sha256']}
    roots = set()
    for name in body['input_files_sha256']:
        p = Path(name)
        if p.suffix != '.py':
            continue
        for parent in p.parents:
            if parent.name in ('certalpha', 'scripts') and (parent.parent / 'certalpha').is_dir():
                roots.add(parent.parent)
                break
    current = set()
    for root in roots:
        current.update(str(p.resolve()) for p in (root / 'certalpha').rglob('*.py'))
        current.update(str(p.resolve()) for p in (root / 'scripts').glob('*.py'))
    return sorted(current - bound)


def register_plan(destination, *, root, first_signal_date, model_dir, protocol_ref, ledger_path):
    now = datetime.now(timezone.utc)
    if date.fromisoformat(first_signal_date) <= now.astimezone(ZoneInfo('Asia/Shanghai')).date():
        raise ValueError('portfolio interval must start strictly after actual registration day')
    root, model_dir = Path(root), Path(model_dir)
    protocol = get_protocol(protocol_ref)
    if protocol['stage'] != 'portfolio': raise ValueError('not a portfolio protocol')
    contract = verify_contract(model_dir/'prospective_forward_contract.json', model_dir=model_dir)
    paths = [model_dir/name for name in ('frozen_model_bundle.json','raw_preprocessing.parquet',
        'formula_preprocessing.parquet','candidate_shortlist.json','prospective_forward_contract.json')]
    paths += sorted((root/'certalpha').rglob('*.py')) + sorted((root/'scripts').glob('*.py'))
    files = {str(p.resolve()):sha(p) for p in paths}
    body = {'schema':'certalpha.separate-portfolio-forward-plan/v1',
        'status':'REGISTERED_WAITING_EXECUTOR_CERTIFICATION_AND_MATURITY',
        'registered_at_utc':now.isoformat(), 'first_signal_date':first_signal_date,
        'minimum_signal_dates':126,'label_horizon_sessions':5,
        'signal_dates':'first 126 verified eligible sessions on/after first_signal_date',
        'prediction_contract_sha256':contract['contract_sha256'],
        'existing_prediction_contract_unchanged':True,
        'protocol_ref':protocol_ref,'protocol_snapshot':protocol,
        'execution':{'top_n':10,'rebalance_days':5,'capital_cny':1000000.,'participation_rate':0.01},
        'universe':'same frozen security order as the existing prediction execution bundle; exact bundle required before access',
        'comparison':'candidate vs frozen direct Ridge baseline; same pool/dates/costs/execution',
        'acceptance':{'all_required':True,'candidate_compounded_net_return_gt':0.,
            'candidate_minus_baseline_compounded_net_return_gt':0.},
        'claim_scope':'realized net return in this one registered simulation window only; not statistical significance or future guaranteed profitability',
        'failure_policy':'retain failures/undefined outcomes; no replacing dates, selecting configurations or revising thresholds',
        'one_shot':True,'input_files_sha256':files,
        'execution_blockers':['full raw-to-orders prefix certification',
            'frozen portfolio worker and central one-shot access binding',
            '126 eligible signal dates and 5-session maturity',
            'point-in-time tradability and corporate-action inputs required by execution protocol'],
        'independent_evaluation':False,'profitability_established':False}
    body['sha256'] = content_hash(body)
    target=Path(destination); target.parent.mkdir(parents=True,exist_ok=True)
    ledger=EvaluationAccessLedger(ledger_path)
    # Hold the shared access transaction while publishing the plan: predictive
    # input access cannot race between checking the state and registration.
    with ledger._db() as db:
        ledger._check(db)
        row=db.execute('SELECT * FROM campaigns WHERE contract=?',
                       (contract['contract_sha256'],)).fetchone()
        if row is None or row['state']!='REGISTERED' or row['snapshot'] or row['result']:
            raise ValueError('prediction input access already started or not centrally registered')
        with target.open('x',encoding='utf-8') as handle:
            json.dump(body,handle,ensure_ascii=False,indent=2,allow_nan=False)
    return body


def verify_plan(path):
    body=json.loads(Path(path).read_text(encoding='utf-8'))
    if body.get('sha256')!=content_hash({k:v for k,v in body.items() if k!='sha256'}):
        raise ValueError('portfolio plan modified')
    for p, expected in body['input_files_sha256'].items():
        if sha(p)!=expected: raise ValueError('bound model/code changed: '+p)
    if _added_source_files(body):
        raise ValueError('source inventory changed; new prospective registration required')
    if content_hash(get_protocol(body['protocol_ref']))!=content_hash(body['protocol_snapshot']):
        raise ValueError('portfolio protocol drift')
    return {'status':'BLOCKED','execution_authorized':False,
            'blockers':body['execution_blockers'],'plan_sha256':body['sha256']}


def inspect_plan_readiness(path, *, verified_sessions=(), asof=None):
    """Read-only readiness audit. Does not consume a model input or a label.

    Session dates must come from a separately verified exchange calendar. Missing
    calendar means unknown maturity, never 126 inferred weekday observations.
    Code drift requires a new registration; editing old fingerprints is forbidden.
    """
    import pandas as pd
    body = json.loads(Path(path).read_text(encoding='utf-8'))
    if body.get('sha256') != content_hash({k: v for k, v in body.items() if k != 'sha256'}):
        raise ValueError('portfolio plan modified')
    drift, missing = [], []
    for name, expected in body['input_files_sha256'].items():
        p = Path(name)
        if not p.is_file():
            missing.append(name)
        elif sha(p) != expected:
            drift.append(name)
    added = _added_source_files(body)
    protocol_error = None
    try:
        protocol_drift = content_hash(get_protocol(body['protocol_ref'])) != content_hash(body['protocol_snapshot'])
    except (ValueError, OSError, KeyError) as exc:
        protocol_drift, protocol_error = True, str(exc)
    today = pd.Timestamp(asof or datetime.now(ZoneInfo('Asia/Shanghai')).date())
    days = pd.DatetimeIndex(verified_sessions)
    if days.hasnans or days.tz is not None or not days.equals(days.normalize()) or days.has_duplicates or not days.is_monotonic_increasing:
        raise ValueError('verified calendar must contain unique increasing local dates without times')
    available = days[(days >= pd.Timestamp(body['first_signal_date'])) & (days <= today)]
    required = body['minimum_signal_dates'] + body['label_horizon_sessions']
    blockers = list(body['execution_blockers'])
    if drift or missing or added or protocol_drift:
        blockers.insert(0, 'bound code/model changed or missing; new prospective registration required')
    if protocol_drift:
        blockers.append('frozen portfolio protocol changed or is unavailable')
    if not len(days):
        blockers.append('verified forward calendar not supplied; maturity unknown')
    elif len(available) < required:
        blockers.append(f'calendar maturity incomplete: {len(available)}/{required} sessions; eligibility still requires evidence')
    return {'schema': 'certalpha.portfolio-forward-readiness/v1', 'status': 'BLOCKED',
        'plan_sha256': body['sha256'], 'asof': str(today.date()),
        'code_or_model_drift': drift, 'missing_bound_files': missing,
        'added_source_files': added, 'protocol_drift': protocol_drift,
        'protocol_error': protocol_error,
        'requires_new_registration': bool(drift or missing or added or protocol_drift),
        'calendar_sessions_elapsed': len(available) if len(days) else None,
        'required_signal_sessions': body['minimum_signal_dates'],
        'required_label_maturity_sessions': body['label_horizon_sessions'],
        'calendar_mature': len(available) >= required if len(days) else None,
        'blockers': blockers, 'execution_authorized': False, 'labels_accessed': False,
        'independent_history_available': False, 'delta_u': None}
