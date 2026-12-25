"""Assemble dated observations for the current SH/SZ A-share research universe.

This is a source-backed snapshot, not a historical PIT universe or execution grant.
Missing observations remain unknown. Today's membership must not backfill history.
"""
from __future__ import annotations

import re
from datetime import date


SCOPE = 'CURRENT_SHSZ_A_EXCLUDING_DELISTING'


def stock_code(value):
    value = str(value).strip()
    if not re.fullmatch(r'\d{6}', value):
        raise ValueError(f'invalid six-digit stock code: {value!r}')
    return value


def assemble_roster(sources, asof):
    """Exchange current lists are primary; exclude pending IPO and delisting.

    ST/*ST alone is not delisting. A delisting short name is quarantined rather
    than admitted; the exclusion ledger retains the exact source observation.
    """
    date.fromisoformat(asof)
    rows, excluded, seen = [], [], set()
    for source, records in sources.items():
        if source not in {'sh_main', 'sh_star', 'sz'}:
            raise ValueError('unsupported primary exchange roster')
        for record in records:
            sz = source == 'sz'
            code = stock_code(record['A股代码' if sz else '证券代码'])
            name = str(record['A股简称' if sz else '证券简称'])
            listed = str(record['A股上市日期' if sz else '上市日期'])[:10]
            exchange = 'SZ' if sz else 'SH'
            if code in seen:
                raise ValueError(f'duplicate exchange roster code: {code}')
            seen.add(code)
            row = dict(code=code, name=name, exchange=exchange, source=source,
                       listed_date=listed, roster_asof=asof, scope=SCOPE)
            reason = None
            # Use exchange A-share lists, not an obsolete list of three-digit
            # prefixes: e.g. the current SZ roster contains 302132.
            if not code.startswith(('00', '30') if sz else ('60', '68')):
                reason = 'NON_SHSZ_A_CODE'
            elif '退' in name:
                reason = 'DELISTING_NAME_EXCLUDED'
            else:
                try:
                    listed_day = date.fromisoformat(listed)
                    if listed_day > date.fromisoformat(asof):
                        reason = 'NOT_YET_LISTED'
                except ValueError:
                    reason = 'UNKNOWN_LISTING_DATE'
            if reason:
                excluded.append({**row, 'reason': reason})
            else:
                rows.append(row)
    return sorted(rows, key=lambda r: r['code']), excluded


def attach_trade_states(roster, observations, requested_day):
    date.fromisoformat(requested_day)
    lookup = {}
    for observation in observations:
        raw = observation['code']
        if raw in lookup:
            raise ValueError(f'duplicate trade-state observation: {raw}')
        lookup[raw] = observation
    output = []
    for stock in roster:
        item = lookup.get(stock['exchange'].lower() + '.' + stock['code'], {})
        state = {'0': 'SUSPENDED', '1': 'TRADING'}.get(item.get('tradeStatus'), 'UNKNOWN')
        if stock['listed_date'] > requested_day:
            state = 'NOT_YET_LISTED'
        output.append({**stock, 'trade_state': state, 'trade_state_date': requested_day,
                       'trade_state_source': 'Baostock/query_all_stock',
                       'trade_state_source_name': item.get('code_name'),
                       'trading_authorized': False})
    return output


def suspension_observations(records, requested_day, allowed_codes):
    output = []
    for record in records:
        code = stock_code(record['代码'])
        if code not in allowed_codes:
            continue
        effective_start = str(record.get('停牌时间') or '')[:10]
        output.append({'code': code, 'requested_day': requested_day,
                       'observed_start': effective_start or None,
                       'observed_end': str(record.get('停牌截止时间') or '')[:10] or None,
                       'matches_requested_start_day': effective_start == requested_day,
                       'usable_as_requested_day_snapshot': effective_start == requested_day,
                       'raw': record})
    return output
