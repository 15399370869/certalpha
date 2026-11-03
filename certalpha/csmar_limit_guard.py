"""Vectorized raw CSMAR cross-constraints before publishing tradability flags."""
import pandas as pd
from .production_anomalies import audit_rows, require_report, digest


def require_consistent_limits(raw):
    # This policy is CNY A-share only. Shanghai B shares use a different
    # currency/tick; applying a half-cent CNY equality to them is invalid.
    if 'Markettype' in raw:
        raw = raw[pd.to_numeric(raw['Markettype'], errors='coerce').isin([1, 4, 16, 32, 64])]
    if raw.empty or not {'LimitUp', 'LimitDown'} <= set(raw):
        return
    n = {k: pd.to_numeric(raw[k], errors='coerce') for k in
         ('Opnprc', 'Hiprc', 'Loprc', 'Clsprc', 'LimitUp', 'LimitDown', 'LimitStatus')}
    up, down, close, status = (n[k] for k in ('LimitUp', 'LimitDown', 'Clsprc', 'LimitStatus'))
    tol = 0.0051
    bad = (up.notna() & up.le(0)) | (down.notna() & down.le(0)) | (up <= down)
    for key in ('LimitUp', 'LimitDown'):
        bad |= raw[key].notna() & (n[key].isna() | n[key].isin([float('inf'), -float('inf')]))
    for k in ('Opnprc', 'Hiprc', 'Loprc', 'Clsprc'):
        bad |= n[k].gt(up + tol) | n[k].lt(down - tol)
    bounded = up.gt(down) & down.gt(0) & close.notna() & status.isin([-1, 0, 1])
    bad |= bounded & ((close.sub(up).abs().le(tol) != status.eq(1)) |
                      (close.sub(down).abs().le(tol) != status.eq(-1)))
    if not bad.any():
        return
    rows = []
    for _, r in raw.loc[bad].iterrows():
        row = {'instrument': r['code'], 'date': str(pd.Timestamp(r['dt']).date())}
        for target, source in [('open', 'Opnprc'), ('high', 'Hiprc'), ('low', 'Loprc'),
            ('close', 'Clsprc'), ('upper_limit_price', 'LimitUp'), ('lower_limit_price', 'LimitDown'),
            ('limit_status', 'LimitStatus')]:
            row[target] = None if pd.isna(r[source]) else r[source]
        rows.append(row)
    require_report(audit_rows(rows, kind='market_state', source='CSMAR/TRD_Dalyr/observed-content',
        source_sha256=digest(rows), start=str(raw['dt'].min().date()), end=str(raw['dt'].max().date())))
