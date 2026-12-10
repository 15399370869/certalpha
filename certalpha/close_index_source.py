"""Incremental CSI300 daily bars. Preserve raw evidence and reject gaps/revisions."""
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .public_factor_catalog import file_sha
from .web_market_data import api_key


class WaitingData(ValueError):
    pass


def checked_file(root, ref):
    path = (root / ref['path']).resolve()
    if not path.is_relative_to(root / 'certalpha_runs') or file_sha(path) != ref['sha256']:
        raise ValueError('已登记输入路径或哈希不匹配')
    return path


def validate_bars(body, expected):
    code = body.get('code')
    if code != 0:
        error = WaitingData if code in (3002, 4001, 5001, 5002, 5003) else ValueError
        raise error('指数日线接口业务错误，code=' + str(code))
    if not isinstance(body.get('data'), dict):
        raise ValueError('指数日线接口数据结构无效')
    data = body['data']
    if data.get('adjust') is not None:
        raise ValueError('指数不应具有复权方式')
    rows = []
    for row in data.get('item', []):
        day = datetime.fromtimestamp(row['date_ms'] / 1000, ZoneInfo('Asia/Shanghai')).date().isoformat()
        values = [float(row[k]) for k in ('open_price', 'high_price', 'low_price', 'close_price')]
        op, high, low, close = values
        if not all(math.isfinite(v) and v > 0 for v in values) or not low <= min(op, close) <= max(op, close) <= high:
            raise ValueError('指数 OHLC 无效')
        rows.append((day, close))
    dates = [d for d, _ in rows]
    if len(set(dates)) != len(dates):
        raise ValueError('指数返回重复日期')
    # Unexpected dates cannot disappear through filtering.
    if set(dates) - set(expected):
        raise ValueError('指数日期超出登记交易日历或请求区间')
    missing = sorted(set(expected) - set(dates))
    if missing:
        raise WaitingData('指数日线尚未齐备：' + ', '.join(missing[:8]))
    return dict(rows)


def refresh(root, session, evidence, *, get=requests.get):
    root = Path(root).resolve()
    profile = root / 'profiles/pku_certalpha/close_automation_inputs.json'
    if not profile.exists():
        raise WaitingData('尚未登记沪深 300 历史行情与完整交易日历')
    config = json.loads(profile.read_text(encoding='utf-8-sig'))
    baseline = checked_file(root, config['market'])
    calendar = checked_file(root, config['calendar'])
    m = pd.read_csv(baseline, dtype={'date': str})
    c = pd.read_csv(calendar, dtype={'date': str})
    days = c.date.tolist()
    if days != sorted(set(days)) or session not in days:
        raise ValueError('完整交易日历未覆盖目标交易日')
    if m.date.tolist() != sorted(set(m.date)) or m.empty or m.date.iloc[-1] > session:
        raise ValueError('历史指数基线日期无效')
    # Daily retries reuse the last verified staged package without changing the frozen baseline.
    latest = root / 'certalpha_runs/market_current'
    if (latest / 'inputs.json').exists():
        prior = json.loads((latest / 'inputs.json').read_text(encoding='utf-8'))
        if (prior.get('automation_baseline') == config and prior['session'] <= session
                and all(file_sha(latest / n) == h for n, h in prior['sha256'].items())):
            m = pd.read_csv(latest / 'market.csv', dtype={'date': str})
    start = m.date.iloc[max(0, len(m) - 3)]
    wanted = [d for d in days if start <= d <= session]
    if len(wanted) > 250:
        raise WaitingData('指数基线落后超过 250 个交易日，需要更新登记基线')
    tz = ZoneInfo('Asia/Shanghai')
    params = {'thscode': '000300.SH', 'interval': '1d',
              'start': int(datetime.fromisoformat(start).replace(tzinfo=tz).timestamp() * 1000),
              'end': int((datetime.fromisoformat(session).replace(tzinfo=tz) + timedelta(days=1)).timestamp() * 1000) - 1}
    requested_at = datetime.now(tz).isoformat()
    try:
        response = get('https://fuyao.aicubes.cn/api/a-share-index/prices/historical',
                       params=params, headers={'X-api-key': api_key()}, timeout=(10, 45))
        response.raise_for_status()
        body = response.json()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        error = ValueError if status in (400, 401, 403, 404) else WaitingData
        raise error(f'指数行情请求失败（{type(exc).__name__}, HTTP {status}）') from None
    except ValueError:
        raise ValueError('指数凭据未就绪或响应 JSON 无效') from None
    evidence.mkdir(parents=True, exist_ok=True)
    raw = evidence / 'index_response.json'
    raw.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    (evidence / 'request.json').write_text(json.dumps({
        'params': params, 'requested_at': requested_at, 'received_at': datetime.now(tz).isoformat(),
        'raw_sha256': file_sha(raw), 'source': 'Hithink index daily',
        'independent_cross_source_verified': False,
    }, ensure_ascii=False), encoding='utf-8')
    bars = validate_bars(body, wanted)
    existing = dict(zip(m.date, m.close))
    conflicts = [d for d in bars if d in existing and abs(float(existing[d]) - bars[d]) > .011]
    if conflicts:
        raise ValueError('历史重叠窗口发生修订，需核对：' + ', '.join(conflicts))
    existing.update(bars)
    expected = [d for d in days if '2017-01-03' <= d <= session]
    if set(expected) - set(existing):
        raise ValueError('完整历史指数仍有缺口')
    output = evidence / 'market.csv'
    pd.DataFrame({'date': expected, 'close': [existing[d] for d in expected]}).to_csv(output, index=False)
    from scripts.publish_hmm_current import stage, _write
    source = 'CSI300 baseline + Hithink index daily; independent_cross_source_verified=false'
    manifest = stage(root, output, calendar, source=source)
    manifest.update(automation_baseline=config, raw_sha256=file_sha(raw), raw_path=str(raw),
                    fetched_at=datetime.now(tz).isoformat(), independent_cross_source_verified=False)
    _write(latest / 'inputs.json', manifest)
    return {'status': 'COMPLETED', 'message': '沪深 300 日线已齐备；重叠窗口核对通过，未宣称独立跨源验证',
            'session': session, 'raw_sha256': file_sha(raw)}
