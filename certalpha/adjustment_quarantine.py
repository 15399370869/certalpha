"""Known source-field discrepancies; block adjusted panels, preserve raw quotes."""
import pandas as pd
import hashlib
import json

# Event investigated against adjacent raw closes, comparable-price factors,
# issuer announcements and Tencent quotes. The user-ruled override is explicit below.
QUARANTINE = {('002076', '2024-06-21'): ('Adjprcwd', 'Adjprcnd')}

USER_ADJUSTMENT_POLICY = {
    'version': '002076-user-ruling-6.7202-3pp-v1',
    'authority': 'explicit_user_ruling_2026-11-03',
    'code': '002076', 'date': '2024-06-21', 'field': 'Adjprcwd',
    'source_close': 1.61, 'source_comparable_price': 9.284216,
    'factor': 6.7202, 'absolute_return_error_limit': 0.03,
    'classification': 'USER_ACCEPTED_VENDOR_DATA_EXCEPTION',
    'full_chain_certified': False,
}


def adjustment_policy_metadata():
    policy = dict(USER_ADJUSTMENT_POLICY)
    policy['sha256'] = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return policy


def prepare_adjustment(raw, dates, codes, adjustment):
    """Apply only the ruled source cell; all other quarantines still fail closed."""
    accepted = set()
    policy = USER_ADJUSTMENT_POLICY
    code, day = policy['code'], pd.Timestamp(policy['date'])
    if adjustment == 'csmar_total_return' and code in codes and day in dates:
        mask = raw['code'].eq(code) & raw['dt'].eq(day)
        if mask.any():
            if mask.sum() != 1 or not {'Clsprc', 'Adjprcwd'}.issubset(raw.columns):
                raise ValueError('MANUAL_ADJUSTMENT_SOURCE_MISMATCH')
            close = pd.to_numeric(raw.loc[mask, 'Clsprc'], errors='coerce').iloc[0]
            price = pd.to_numeric(raw.loc[mask, 'Adjprcwd'], errors='coerce').iloc[0]
            if pd.isna(close) or pd.isna(price) or abs(close-policy['source_close'])>1e-9 or abs(price-policy['source_comparable_price'])>1e-9:
                raise ValueError('MANUAL_ADJUSTMENT_SOURCE_MISMATCH')
            raw = raw.copy()
            raw.loc[mask, 'Adjprcwd'] = close * policy['factor']
            accepted.add((code, policy['date'], policy['field']))
    require_adjustment_quality(raw, dates, codes, adjustment, accepted_manual_cells=accepted)
    return raw


def require_adjustment_quality(raw, dates, codes, adjustment, *, accepted_manual_cells=()):
    if adjustment == 'raw':
        return
    field = {'csmar_total_return':'Adjprcwd', 'csmar_price_return':'Adjprcnd'}.get(adjustment)
    if field is None:
        return
    for (code, day), fields in QUARANTINE.items():
        if (code, day, field) in accepted_manual_cells:
            continue
        if code in codes and pd.Timestamp(day) in dates and field in fields:
            affected = raw[raw['code'].eq(code) & raw['dt'].eq(pd.Timestamp(day))]
            if not affected.empty:
                raise ValueError('ADJUSTMENT_SOURCE_QUARANTINED: '+code+' '+day+' '+field+
                    '; raw close/return retained; reviewed replacement requires new source version')
