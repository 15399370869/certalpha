"""Versioned external D2 inputs. Validation precedes fitting and prediction alike.

This contract intentionally makes no CSMAR equivalence or PIT-vintage claim.
Historical reconstruction is usable only for scoped development/shadow work.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from importlib.metadata import version
import platform
import numpy as np
import pandas as pd
from certalpha.public_factor_catalog import file_sha, json_sha
from certalpha.d2_input_assembly import FIELDS, assemble, history_requirement

SCHEMA = 'certalpha.d2-external-contract/v1'
DEPENDENCIES = (
    'certalpha/d2_external_contract.py', 'certalpha/d2_input_assembly.py',
    'certalpha/d2_factor_learning.py', 'certalpha/public_factor_values.py',
    'certalpha/orchestrator.py', 'certalpha/pku_factor_runtime.py',
    'scripts/run_d2_external.py',
    'scripts/run_d2_factor_learning.py', 'scripts/collect_d2_external.py',
)
ROOT = Path(__file__).resolve().parents[1]


class InputRejected(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__(json.dumps(issues[:5], ensure_ascii=False))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def code_binding():
    return {p: file_sha(ROOT/p) for p in DEPENDENCIES}


def make_contract(manifest, stocks, decision_dates):
    return dict(schema=SCHEMA, provider='baostock', version='1.0.0',
        units=dict(ohlc='CNY/share * backAdjustFactor', volume='unadjusted_shares', amount='unadjusted_CNY'),
        adjustment='raw_ohlc_times_asof_backAdjustFactor; base_1_before_first_event; no_price_fill',
        eligibility='ipoDate <= day < outDate; type=1; tradestatus=1; ST_included; unknown_is_error',
        calendar='baostock.query_trade_dates:is_trading_day=1',
        vintage='current_query_reconstruction; NOT historical publication PIT',
        scope='EXTERNAL_DEVELOPMENT_AND_SHADOW_ONLY', production_use_allowed=False,
        stocks=list(stocks), training_decision_dates=list(decision_dates),
        max_label_date='2023-08-31', label_horizon=5,
        feature_spec=manifest, warmup_sessions=history_requirement(manifest)['warmup_sessions'],
        runtime=dict(python=platform.python_version(), **{p:version(p) for p in ('numpy','pandas','scikit-learn','torch')}),
        implementation=code_binding())


def verify_contract(contract):
    if contract.get('schema') != SCHEMA or contract.get('provider') != 'baostock':
        raise InputRejected([dict(type='UNSUPPORTED_CONTRACT')])
    if contract.get('implementation') != code_binding():
        raise InputRejected([dict(type='IMPLEMENTATION_CHANGED')])
    stocks = contract['stocks']; dates = contract['training_decision_dates']
    if not stocks or len(stocks) != len(set(stocks)) or stocks != sorted(stocks):
        raise InputRejected([dict(type='INVALID_ROSTER')])
    if not dates or dates != sorted(set(dates)) or dates[-1] > contract['max_label_date']:
        raise InputRejected([dict(type='UNAUTHORIZED_TRAINING_INTERVAL')])
    expected = make_contract(contract['feature_spec'], stocks, dates)
    if contract != expected:
        raise InputRejected([dict(type='CONTRACT_SEMANTICS_CHANGED')])


def load_capture(path, contract):
    """Verify every referenced source file before reading; no outside paths."""
    path = Path(path).resolve(); manifest = read(path/'manifest.json')
    plan = read(path/'plan.json')
    required = {'plan.json', 'calendar.json', 'basic.json'}
    required.update(c+s+'.json' for c in contract['stocks'] for s in ('_bars', '_adjust'))
    if set(manifest['files']) != required:
        raise InputRejected([dict(type='CAPTURE_FILE_SET_MISMATCH')])
    if manifest['plan_sha256'] != file_sha(path/'plan.json'):
        raise InputRejected([dict(type='CAPTURE_PLAN_CHANGED')])
    if plan['provider'] != contract['provider'] or plan['stocks'] != contract['stocks']:
        raise InputRejected([dict(type='SOURCE_OR_ROSTER_MISMATCH')])
    responses = {}
    for name, digest in manifest['files'].items():
        if file_sha(path/name) != digest:
            raise InputRejected([dict(type='SOURCE_HASH_MISMATCH', file=name)])
        if name == 'plan.json':
            continue
        envelope = read(path/name); r = envelope['payload']
        if envelope['sha256'] != json_sha(r) or r['provider'] != contract['provider']:
            raise InputRejected([dict(type='RESPONSE_BINDING_MISMATCH', file=name)])
        if r['error_code'] != '0':
            raise InputRejected([dict(type='UPSTREAM_ERROR', file=name, reason=r['error_msg'])])
        responses[name] = r
    if (responses['calendar.json']['parameters'] != dict(start_date=plan['start'], end_date=plan['end'])
        or responses['calendar.json']['endpoint'] != 'query_trade_dates'
        or responses['basic.json']['parameters'] != dict(stocks=contract['stocks'])
        or responses['basic.json']['endpoint'] != 'query_stock_basic'):
        raise InputRejected([dict(type='CALENDAR_OR_LIFECYCLE_REQUEST_MISMATCH')])
    return plan, responses, file_sha(path/'manifest.json')


def _table(response, required):
    if not set(required).issubset(response['columns']):
        raise InputRejected([dict(type='SOURCE_SCHEMA_CHANGED', expected=list(required))])
    return pd.DataFrame(response['rows'], columns=response['columns'])


def validate_market(contract, plan, responses, first, last):
    """Return six raw panels and eligibility, or exact dated failure reasons.

    Listing dates explain out-of-life rows; absence inside the listing interval
    never implies a suspension. A suspension needs an explicit status record.
    """
    if first > last or first < plan['start'] or last > plan['end']:
        raise InputRejected([dict(type='CAPTURE_INTERVAL_MISMATCH', first=first, last=last)])
    cal = _table(responses['calendar.json'], ['calendar_date', 'is_trading_day'])
    if cal.calendar_date.duplicated().any() or not cal.calendar_date.is_monotonic_increasing:
        raise InputRejected([dict(type='INVALID_CALENDAR')])
    # Calendar must explicitly classify weekends and holidays as well.
    all_days = pd.date_range(plan['start'], plan['end']).strftime('%Y-%m-%d').tolist()
    if cal.calendar_date.tolist() != all_days or not cal.is_trading_day.isin(['0', '1']).all():
        raise InputRejected([dict(type='INCOMPLETE_CALENDAR')])
    sessions = cal.loc[cal.is_trading_day.eq('1'), 'calendar_date'].tolist()
    if last not in sessions:
        raise InputRejected([dict(type='NOT_A_COMPLETED_SESSION', date=last)])
    selected = [d for d in sessions if first <= d <= last]
    index = pd.DatetimeIndex(selected)
    stocks = contract['stocks']
    frames = {f: pd.DataFrame(np.nan, index=index, columns=stocks) for f in FIELDS}
    eligible = pd.DataFrame(False, index=index, columns=stocks, dtype=bool)
    reasons = pd.DataFrame('', index=index, columns=stocks)
    basic = _table(responses['basic.json'], ['code', 'ipoDate', 'outDate', 'type', 'status'])
    issues = []
    def issue(kind, code, days=None, **extra):
        issues.append(dict(type=kind, stock=code, dates=list(days) if days is not None else [], **extra))
    for c in stocks:
        if not c.startswith(('0', '3', '6')):
            issue('UNSUPPORTED_EXCHANGE', c); continue
        symbol = ('sh.' if c.startswith('6') else 'sz.')+c
        master = basic[basic.code.eq(symbol)]
        if len(master) != 1:
            issue('UNKNOWN_LIFECYCLE', c); continue
        m = master.iloc[0]
        if m.type != '1' or not m.ipoDate or m.status not in ('0','1') or (m.status == '0' and not m.outDate):
            issue('INVALID_LIFECYCLE', c); continue
        try:
            ipo = pd.Timestamp(m.ipoDate); end = pd.Timestamp(m.outDate) if m.outDate else pd.Timestamp.max
            if end <= ipo: raise ValueError('invalid dates')
        except (ValueError, TypeError):
            issue('INVALID_LIFECYCLE_DATES', c); continue
        live = (index >= ipo) & (index < end)
        reasons.loc[index < ipo, c] = 'NOT_LISTED'
        reasons.loc[index >= end, c] = 'DELISTED'
        br = responses[c+'_bars.json']; ar = responses[c+'_adjust.json']
        params = br['parameters']
        if (br['endpoint'] != 'query_history_k_data_plus' or ar['endpoint'] != 'query_adjust_factor'
            or params.get('code') != symbol or params.get('adjustflag') != '3'
            or params.get('frequency') != 'd' or params.get('start_date') != plan['start']
            or params.get('end_date') != plan['end'] or ar['parameters'] !=
            dict(code=symbol, start_date='1990-01-01', end_date=plan['end'])):
            issue('SOURCE_REQUEST_MISMATCH', c); continue
        bars = _table(br, ['date','code',*FIELDS,'tradestatus','isST'])
        if (bars.date.duplicated().any() or not bars.date.is_monotonic_increasing
            or not bars.code.eq(symbol).all() or not bars.date.isin(sessions).all()):
            issue('INVALID_BAR_AXES', c); continue
        bars.index = pd.to_datetime(bars.date)
        b = bars.reindex(index)
        bad_status = live & ~b.tradestatus.isin(['0','1']).to_numpy()
        if bad_status.any(): issue('MISSING_DAILY_STATUS_OR_BAR', c, index[bad_status].strftime('%Y-%m-%d'))
        inconsistent = ~live & b.tradestatus.eq('1').to_numpy()
        if inconsistent.any(): issue('LIFECYCLE_BAR_CONFLICT', c, index[inconsistent].strftime('%Y-%m-%d'))
        active = live & b.tradestatus.eq('1').to_numpy()
        suspended = live & b.tradestatus.eq('0').to_numpy()
        reasons.loc[active, c] = 'TRADING'; reasons.loc[suspended, c] = 'SUSPENDED'
        values = b[list(FIELDS)].apply(pd.to_numeric, errors='coerce')
        px = values[['open','high','low','close']]
        valid = (np.isfinite(values).all(axis=1) & (px > 0).all(axis=1)
                 & (values[['volume','amount']] >= 0).all(axis=1)
                 & (px.high >= px.max(axis=1)) & (px.low <= px.min(axis=1)))
        bad = active & ~valid.to_numpy()
        if bad.any(): issue('INVALID_OR_MISSING_MARKET_FIELDS', c, index[bad].strftime('%Y-%m-%d'))
        no_trade = active & (values[['volume','amount']] <= 0).any(axis=1).to_numpy()
        if no_trade.any(): issue('TRADING_STATUS_WITHOUT_TURNOVER', c, index[no_trade].strftime('%Y-%m-%d'))
        if (active & ~b.isST.isin(['0','1']).to_numpy()).any(): issue('UNKNOWN_DAILY_ST', c)
        events = _table(ar, ['code','dividOperateDate','backAdjustFactor'])
        if (events.dividOperateDate.duplicated().any() or not events.code.eq(symbol).all()
            or not events.dividOperateDate.is_monotonic_increasing
            or (events.dividOperateDate > plan['end']).any()):
            issue('INVALID_ADJUSTMENT_AXES', c); continue
        mult = pd.to_numeric(events.backAdjustFactor, errors='coerce')
        if not (np.isfinite(mult) & (mult > 0)).all():
            issue('INVALID_ADJUSTMENT_FACTOR', c); continue
        event_dates = pd.DatetimeIndex(events.dividOperateDate)
        positions = event_dates.searchsorted(index, side='right') - 1
        factor = np.ones(len(index))
        has_event = positions >= 0
        factor[has_event] = mult.to_numpy()[positions[has_event]]
        # No fabrication of suspended-day market fields; retain only actual valid rows.
        for f in FIELDS:
            observed = values[f].where(live & valid.to_numpy())
            frames[f][c] = observed * factor if f in ('open','high','low','close') else observed
        eligible[c] = active
    if issues:
        raise InputRejected(issues)
    return frames, eligible, reasons, sessions


def assemble_capture(contract, capture, dates):
    verify_contract(contract)
    plan, responses, digest = load_capture(capture, contract)
    dates = list(dates)
    if not dates or dates != sorted(set(dates)):
        raise InputRejected([dict(type='INVALID_DECISION_DATES')])
    cal = _table(responses['calendar.json'], ['calendar_date','is_trading_day'])
    sessions = cal.loc[cal.is_trading_day.eq('1'), 'calendar_date'].tolist()
    if any(d not in sessions for d in dates):
        raise InputRejected([dict(type='MISSING_DECISION_SESSION')])
    first_pos = sessions.index(dates[0]); last_pos = sessions.index(dates[-1])
    if dates != sessions[first_pos:last_pos+1] or first_pos < contract['warmup_sessions']:
        raise InputRejected([dict(type='INCOMPLETE_HISTORY_OR_DECISION_GRID')])
    first = sessions[first_pos-contract['warmup_sessions']]
    frames, eligibility, reasons, sessions = validate_market(contract, plan, responses, first, dates[-1])
    manifest = contract['feature_spec']
    pack = assemble(frames, eligibility, manifest, pd.DatetimeIndex(dates), contract['stocks'])
    # Algebraic feature NaNs (e.g. zero variance) are governed by the frozen
    # train-only scaling/imputation rule, not confused with missing raw quotes.
    evidence = dict(capture_manifest_sha256=digest, contract_sha256=json_sha(contract),
        market_fingerprint=market_fingerprint(frames,eligibility),
        first=first, last=dates[-1], decision_sessions=len(dates), stocks=len(contract['stocks']),
        eligibility_reason_counts={str(k):int(v) for k,v in reasons.stack().value_counts().items()},
        feature_missing_fraction=float((~np.isfinite(pack['x'][pack['eligible']])).mean()),
        input_validation='PASSED', independent_evaluation=False, production_use_allowed=False)
    return pack, frames, sessions, evidence


def market_fingerprint(frames, eligibility):
    """Detect retrospective revisions on the model's frozen training window."""
    result = dict(axes=json_sha(dict(dates=eligibility.index.strftime('%Y-%m-%d').tolist(),
                                    stocks=eligibility.columns.tolist())),
                  eligibility=hashlib.sha256(eligibility.to_numpy(bool).tobytes()).hexdigest())
    for field in FIELDS:
        values = frames[field].to_numpy(dtype='<f8',copy=True)
        values[np.isnan(values)] = np.nan
        result[field] = hashlib.sha256(values.tobytes()).hexdigest()
    return result
