"""Tonghuashun bulk close data for the website's market observations."""
from pathlib import Path
import math
import shutil
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests


FIELDS = ['open_price', 'high_price', 'low_price', 'close_price', 'volume', 'turnover']
PRICES = FIELDS[:4]
EVENT_FIELDS = ['dividend_per_share', 'per_share_bonus', 'allotment_ratio', 'allotment_price']
DAY = 86_400_000
CODE = r'[0-9]{6}\.(?:SH|SZ|BJ)'


def download_dump(kind, path):
    from scripts.collect_hithink_d2_increment import credential

    try:
        response = requests.get(
            f'https://fuyao.aicubes.cn/api/dump/market-dumps/{kind}/download-url',
            headers={'X-api-key': credential()}, timeout=(10, 30), allow_redirects=False,
        )
        if response.status_code != 200:
            raise ValueError(f'批量文件签名 HTTP {response.status_code}')
        body = response.json()
        if body.get('code') != 0:
            raise ValueError(f"批量文件业务状态 {int(body['code'])}")
        url = body['data']['presigned_url']
        if urlsplit(url).scheme != 'https':
            raise ValueError('批量文件地址不是 HTTPS')
        # Do not forward the API key or retain the signed URL.
        with requests.get(url, stream=True, timeout=(15, 90)) as stream:
            stream.raise_for_status()
            with path.open('xb') as out:
                for block in stream.iter_content(1024 * 1024):
                    out.write(block)
    except (requests.RequestException, KeyError) as exc:
        raise ValueError(f'{kind} 批量文件传输失败（{type(exc).__name__}）') from None


def read_daily(path, lower, upper):
    frame = pd.read_parquet(path, filters=[('date_ms', '>=', lower), ('date_ms', '<=', upper)])
    if frame.empty or not frame.thscode.str.fullmatch(CODE).all():
        raise ValueError('日线为空或证券代码异常')
    if not (frame.currency.eq('CNY') & frame.interval.eq('1d') & frame.adjusted.eq('none')).all():
        raise ValueError('日线币种、周期或复权口径异常')
    frame = frame.drop_duplicates()
    if frame.duplicated(['thscode', 'date_ms']).any():
        raise ValueError('批量日线包含冲突主键')
    fields = frame[FIELDS].to_numpy(dtype=float)
    valid = np.isfinite(fields).all(axis=1) & (fields[:, :4] > 0).all(axis=1) & (fields[:, 4:] >= 0).all(axis=1)
    valid &= (frame.low_price <= frame[['open_price', 'close_price']].min(axis=1))
    valid &= (frame.high_price >= frame[['open_price', 'close_price']].max(axis=1))
    return frame.loc[valid].copy(), frame.loc[~valid, ['thscode', 'date_ms']]


def adjust_history(group, events):
    """Scale prices before each ex-date using the theoretical ex-rights price."""
    group = group.copy()
    if events is None:
        return group
    dates = group.date_ms.to_numpy()
    raw_close = group.close_price.to_numpy()
    multipliers = np.ones(len(group))
    for event in events.itertuples(index=False):
        i = int(np.searchsorted(dates, event.ex_date_ms))
        if i == 0 or i == len(group):
            continue
        cash, bonus, rights, price = (getattr(event, name) for name in EVENT_FIELDS)
        if not all(map(math.isfinite, (cash, bonus, rights, price))):
            raise ValueError('复权事件字段缺失')
        denominator = 1 + bonus + rights
        theoretical = (raw_close[i-1] - cash + rights * price) / denominator if denominator > 0 else 0
        if theoretical <= 0:
            raise ValueError('复权事件无法计算')
        multipliers[i-1] *= theoretical / raw_close[i-1]
    group[PRICES] = group[PRICES].mul(np.cumprod(multipliers[::-1])[::-1], axis=0)
    return group


def collect(run, previous_run, target, call, analyze, tz, seed=None):
    upper = int(pd.Timestamp(target, tz=tz).timestamp() * 1000)
    lower = upper - 365 * DAY
    catalog = call('meta', 'get_meta_tickers_list', {'asset_type':'a-share', 'limit':10000, 'offset':0})['data']['item']
    names = {row['thscode']: row['name'] or row['thscode'] for row in catalog}
    if len(names) != len(catalog) or not 1000 < len(names) < 10000:
        raise ValueError('A股代码表数量异常')

    recent_file = run / 'daily-k-10d.parquet'
    events_file = run / 'adjustment-factors.parquet'
    download_dump('daily-k-10d', recent_file)
    recent, invalid = read_daily(recent_file, lower, upper)
    today = set(recent.loc[recent.date_ms.eq(upper), 'thscode'])
    prior_dates = recent.loc[recent.date_ms.lt(upper), 'date_ms']
    previous_count = recent.date_ms.eq(prior_dates.max()).sum()
    if len(today) < max(1000, previous_count * .95):
        raise ValueError('目标日全市场日线尚未到齐')
    download_dump('adjustment-factors', events_file)

    base_path = previous_run / 'market_history.parquet'
    base = None
    if base_path.is_file():
        base, _ = read_daily(base_path, lower, upper)
        if len(set(base.date_ms).intersection(recent.date_ms)) < 2:
            base = None
    if base is None:
        raw_path = run / 'daily-k.parquet'
        if seed is not None:
            shutil.copyfile(seed, raw_path)
        else:
            download_dump('daily-k', raw_path)
        base, _ = read_daily(raw_path, lower, upper)
        if len(set(base.date_ms).intersection(recent.date_ms)) < 2:
            raise ValueError('历史底库与增量缺少重叠交易日')

    # On dates refreshed by the provider, its new file is authoritative, including omissions.
    history = pd.concat([base[~base.date_ms.isin(recent.date_ms)], recent], ignore_index=True)
    history = history.sort_values(['thscode', 'date_ms'])
    history.to_parquet(run / 'market_history.parquet', index=False)
    history['date'] = pd.to_datetime(history.date_ms, unit='ms', utc=True).dt.tz_convert(tz).dt.strftime('%Y-%m-%d')
    events = pd.read_parquet(events_file)
    events = events.loc[events.ex_date_ms.between(lower, upper)].drop_duplicates()
    conflict = set(events.loc[events.duplicated(['thscode', 'ex_date_ms'], keep=False), 'thscode'])
    events_by_code = dict(tuple(events.groupby('thscode', sort=False)))

    rows, charts, adjustment_issues = [], {}, []
    for code, group in history.groupby('thscode', sort=False):
        source = '同花顺日线·事件前复权'
        try:
            if code in conflict:
                raise ValueError('同日复权事件冲突')
            adjusted = adjust_history(group, events_by_code.get(code))
        except ValueError:
            adjustment_issues.append(code)
            adjusted = group
            source = '同花顺未复权日线·复权待核对'
        row, chart = analyze(adjusted, code, names.get(code, code), source, allow_warmup=True,
                             signal_enabled=source == '同花顺日线·事件前复权')
        rows.append(row)
        charts[code] = chart
    no_history = sorted(set(names) - set(charts))
    rows.extend({'code': code, 'name': names[code], 'source': '同花顺代码表', 'state': '无窗口行情', 'signal': '—'}
                for code in no_history)
    summary = {
        'catalog': len(names), 'covered_today': len(today), 'priced_in_window': len(charts),
        'catalog_covered_today': len(today.intersection(names)),
        'ready_today': sum(row.get('date') == target and row['state'] in ('偏强', '偏弱') for row in rows),
        'missing_today': sorted(set(names) - today), 'no_history': no_history,
        'unmapped_today': sorted(today - set(names)), 'adjustment_issues': adjustment_issues,
        'invalid_today': sorted(set(invalid.loc[invalid.date_ms.eq(upper), 'thscode'])),
    }
    return rows, charts, summary
