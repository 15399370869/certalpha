"""Read archived index outcomes and derive prior-close portfolio weights."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from certalpha.industry_pit import industry_pit_asof

def checked(run, manifest, name):
    raw = (run / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest[name]:
        raise ValueError('行情归档文件指纹不匹配')
    return json.loads(raw)

def active_index_archive(project):
    root = Path(project) / 'certalpha_runs/market_tools'
    ident = json.loads((root/'active.json').read_bytes())['run_id']
    run = root/'runs'/ident
    manifest = json.loads((run/'manifest.json').read_bytes())
    dashboard = checked(run, manifest, 'dashboard.json')
    return run, manifest, {r['code']: r['name'] for r in dashboard['indices']
                           if r['code'] in dashboard['index_roster']}

def index_returns(run, manifest, code, days, prior):
    for name in sorted(k for k in manifest if k.startswith('raw_') and k.endswith('.json')):
        raw = checked(run, manifest, name)
        req = raw['request']
        if req.get('tool') != 'get_a_share_index_prices_historical' or req['arguments'].get('thscode') != code:
            continue
        table = pd.DataFrame(raw['response']['structuredContent']['data']['item'])
        table['date'] = pd.to_datetime(table.date_ms, unit='ms', utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
        table = table.set_index('date').sort_index().loc[prior:days[-1]]
        if list(table.index) != [prior, *days]:
            raise ValueError('基准行情未覆盖首日前收盘和全部连续结算日')
        close = table.close_price.astype(float)
        if not np.isfinite(close).all() or (close <= 0).any():
            raise ValueError('指数收盘价无效')
        csv = close.pct_change(fill_method=None).iloc[1:].rename('benchmark_return').to_csv().encode()
        return csv, dict(code=code, source=raw['source'], run=run.name, file=name, sha256=manifest[name],
                         observed_at=raw['observed_at'], previous_close_day=prior,
                         csv_sha256=hashlib.sha256(csv).hexdigest())
    raise ValueError('所选指数没有已登记的日行情回执')

def market_backdrop(run, manifest, indices, days, prior):
    """Keep other indices separate from the selected attribution benchmark."""
    import io
    import math
    rows = []
    for code, name in indices.items():
        try:
            raw, source = index_returns(run, manifest, code, days, prior)
            values = pd.read_csv(io.BytesIO(raw))['benchmark_return'].tolist()
        except (OSError, KeyError, ValueError, AttributeError):
            rows.append(dict(code=code, name=name, available=False))
            continue
        rows.append(dict(code=code, name=name, available=True, source=source,
                         cumulative=math.prod(1+v for v in values)-1, daily=dict(zip(days,values))))
    return rows


def opening_sectors(journal, records):
    daily = journal['daily']
    dates = [journal['initial_date']] + [d['date'] for d in daily[:-1]]
    groups = {}
    for p in journal['positions']:
        groups.setdefault(p['date'], []).append(p)
    codes = sorted({p['instrument'] for p in journal['positions']})
    panel, _ = industry_pit_asof(records, pd.DatetimeIndex(dates), codes)
    rows = []
    for i, (prior, d) in enumerate(zip(dates, daily)):
        equity = d['begin_equity_cents']
        if equity <= 0 or equity != (daily[i-1]['equity_cents'] if i else journal['initial_cash_cents']):
            raise ValueError('期初净资产与前收盘不一致')
        vals = {}
        for p in groups.get(prior, []):
            industry = panel.loc[pd.Timestamp(prior), p['instrument']]
            key = '行业未覆盖' if pd.isna(industry) else str(industry)
            vals[key] = vals.get(key, 0) + p['market_value_cents']
        residual = equity - sum(vals.values())
        if residual < 0:
            raise ValueError('期初持仓市值超过净资产')
        vals['现金及其他净资产'] = residual
        for sector, amount in vals.items():
            rows.append(dict(date=d['date'], sector=sector, portfolio_weight=amount/equity,
                             benchmark_weight=None, portfolio_return=None, benchmark_return=None,
                             holdings_as_of=prior))
    return pd.DataFrame(rows)
