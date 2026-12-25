"""Verify consecutive civil days in independent BaoStock Shanghai/Shenzhen calendars."""
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path


def expected_sessions(day, count):
    path = Path(os.environ.get('CERTALPHA_AGENT_CALENDAR_MANIFEST') or
                Path(__file__).with_name('strategy_calendars')/'manifest.json')
    manifest = json.loads(path.read_bytes())
    if manifest['market'] != 'CN-A-SH-SZ' or manifest['source'] != 'BaoStock query_trade_dates':
        raise ValueError('沪深 A 股交易日历来源不符')
    sessions = []
    used = {}
    year = date.fromisoformat(day).year
    while len(sessions) < count:
        expected = manifest['years'].get(str(year))
        if not expected:
            raise ValueError(f'独立交易日历未覆盖 {year} 年，无法确认窗口')
        raw = (path.parent/f'calendar_{year}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('交易日历内容与来源指纹不一致')
        doc = json.loads(raw)
        first, stop = date(year,1,1), date(year+1,1,1)
        all_days = [(first+timedelta(days=i)).isoformat() for i in range((stop-first).days)]
        rows = doc['rows']
        if (doc.get('endpoint')!='query_trade_dates' or str(doc.get('error_code'))!='0'
                or doc.get('fields')!=['calendar_date','is_trading_day']
                or [r[0] for r in rows]!=all_days or any(len(r)!=2 or r[1] not in ('0','1') for r in rows)):
            raise ValueError('交易日历不完整，无法区分缺失与休市')
        open_days = [d for d, flag in rows if flag=='1' and d<=day]
        if day[:4]==str(year) and day not in open_days:
            raise ValueError(f'{day} 为沪深市场休市日，不生成交易日观察')
        sessions = open_days + sessions
        used[str(year)] = expected
        year -= 1
    return sessions[-count:], used
