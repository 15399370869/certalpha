"""Prospective, cumulative development trials. Never reconstruct a cohort from winners."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .evaluation_protocol import content_hash
from .task_control import atomic_write_text, file_lock
from .trade_journal import validate_journal


def register(directory, scope, expression, params):
    """Freeze the prefix known before this trial. Later trials cannot rewrite it."""
    folder = Path(directory).resolve()
    ident = folder.name
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}', ident):
        raise ValueError('无效的预筛运行编号')
    key = content_hash(scope)
    path = folder.parent / 'prescreen_search' / (key + '.json')
    with file_lock(path) as locked:
        if not locked:
            raise RuntimeError('无法锁定预筛搜索清单，未开始评价')
        body = dict(scope=scope, candidate_ids=[], candidate_hashes=[])
        if path.exists():
            body = json.loads(path.read_bytes())
            sha = body.pop('sha256')
            if sha != content_hash(body) or scope != body['scope']:
                raise ValueError('搜索清单指纹不一致')
        ids = body['candidate_ids']
        if len(ids) != len(set(ids)) or ident in ids or len(ids) != len(body['candidate_hashes']):
            raise ValueError('预筛运行重复或候选清单不完整')
        candidate = dict(run_id=ident, expression=expression, direction=params.get('direction'),
                         trading_design=params.get('trading_design'),
                         registered_at=datetime.now(timezone.utc).isoformat())
        ids.append(ident)
        body['candidate_hashes'].append(content_hash(candidate))
        registry = dict(body, sha256=content_hash(body))
        registration = dict(registry, candidate=candidate)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'prescreen_roster.json').open('x', encoding='utf8') as stream:
            json.dump(registration, stream, ensure_ascii=False)
        atomic_write_text(path, json.dumps(registry, ensure_ascii=False))
    return registration


def observe(ic, journal):
    import pandas as pd
    return dict(ic_dates=pd.DatetimeIndex(ic.index).strftime('%Y-%m-%d').tolist(),
                ic_series=[None if pd.isna(v) else float(v) for v in ic],
                journal_sha256=(journal or {}).get('sha256'))


def campaign(directory, registration, observation, journal):
    """Bind the frozen prefix to realized ledger identities for development tests only."""
    from .history_forward_validation import source
    ids = registration['candidate_ids']
    target = ids[-1]
    records = {}
    keys = ('protocol_hash', 'data_hash', 'cost_hash', 'universe_hash')
    baseline = None
    for i, ident in enumerate(ids):
        try:
            if ident == target:
                reg, obs, ledger = registration, observation, journal
            else:
                snap, _ = source(Path(directory).parent, ident)
                reg, obs = snap['search_registration'], snap['search_observation']
                ledger = snap['portfolio_execution']['trade_journal']
            prefix = dict(scope=registration['scope'], candidate_ids=ids[:i+1],
                          candidate_hashes=registration['candidate_hashes'][:i+1])
            candidate = reg['candidate']
            if (reg != dict(prefix, sha256=content_hash(prefix), candidate=candidate)
                    or candidate['run_id'] != ident or content_hash(candidate) != prefix['candidate_hashes'][-1]):
                return {}, f'{ident} 登记指纹不一致'
            direction = candidate['direction']
            if type(direction) is not int or direction not in (-1, 1):
                return {}, f'{ident} 缺少事前预测方向'
            if not ledger or ledger.get('complete') is not True or obs['journal_sha256'] != ledger['sha256']:
                return {}, f'{ident} 缺完整成交账本或指纹不符'
            net = validate_journal(ledger)
            design = candidate['trading_design']
            if design is not None and (
                    ledger['identity'].get('trading_design_hash') != content_hash(design)
                    or ledger['identity'].get('protocol_ref') != design['cost_assumption_ref']):
                return {}, f'{ident} 交易设计或成本协议与执行账本不一致'
            identity = {k: ledger['identity'][k] for k in keys}
            identity.update(dates=ledger['dates'], ic_dates=obs['ic_dates'])
            if baseline is None:
                baseline = identity
            for k, v in baseline.items():
                if v != identity[k]:
                    return {}, f'{ident} 与 {ids[0]} 的 {k} 不一致，禁止裁剪或剔除'
            records[ident] = dict(dates=ledger['dates'], ic_dates=obs['ic_dates'], ic_series=obs['ic_series'],
                                  direction=direction, journal=ledger, net_returns=net)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
            return {}, f'{ident} 仍在运行、失败或证据不完整，保留在清单中'
    if len(ids) < 2:
        return {}, '当前仅登记 1 个候选，尚不能检验搜索偏差'
    roster = dict(baseline, campaign_id=registration['sha256'], candidate_ids=ids)
    roster['sha256'] = content_hash(roster)
    for record in records.values():
        record['roster_sha256'] = roster['sha256']
    return dict(roster=roster, records=records, target=target), ''
