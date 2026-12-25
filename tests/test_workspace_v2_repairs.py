from unittest.mock import Mock

import pytest

from certalpha import chat_quote
from certalpha.paper_trading import content_hash
from certalpha.paper_version_draft import draft


def test_mixed_quote_clock_and_glossary(monkeypatch):
    q = '请先写出北京时间日期和星期，再调用 market_snapshot 获取贵州茅台 600519 今日快照，不要填历史日期。解释 RankIC。不生成因子。'
    monkeypatch.setattr(chat_quote, 'stock_catalog', lambda: [{'code':'600519.SH','name':'贵州茅台'}])
    fetch = Mock(return_value=chat_quote.HEADER)
    assert chat_quote.matches(q, [])
    reply = chat_quote.request(q, [], fetch)
    fetch.assert_called_once_with(['600519.SH'], None)
    assert '北京时间' in reply and '星期' in reply and '**RankIC**' in reply
    assert not chat_quote.matches('不要调用 market_snapshot 获取 600519 的行情', [])
    assert not chat_quote.matches('研究因子，写 600519 今日快照接口实现', [])


def test_history_preserved():
    fetch = Mock(return_value=chat_quote.NO_DATA)
    for q in ['昨天', '上周', '历史行情', '2026-11-03 2026-11-04', '14:00']:
        chat_quote.request('今日快照 600519.SH，不要填历史日期，比较' + q, [], fetch)
    fetch.assert_not_called()
    chat_quote.request('600519.SH 今日快照，不要填历史日期，2026-10-10', [], fetch)
    fetch.assert_called_once_with(['600519.SH'], '2026-10-10')


def test_receipt_time_is_not_trade_day():
    row = dict(thscode='600519.SH', last_price=11, prev_price=10, high_price=12,
               low_price=9, open_price=10, price_change=1, price_change_ratio_pct=10)
    result = chat_quote.render(dict(status='PASS', items=[row], provider_ready_at='2026-12-12T05:12:10Z',
                                   received_at='2026-12-12T05:12:57Z'))
    assert '13:12:10' in result and '13:12:57' in result and '交易日未核实' in result
    compact = chat_quote.render(dict(status='PASS', items=[row], provider_ready_at='2026-12-12T05:12:10Z',
                                    received_at='2026-12-12T05:12:57Z'), compact=True)
    reply = chat_quote.request('北京时间星期几，获取 600519.SH 今日快照，解释 RankIC', [], lambda *_: compact)
    assert len(reply) <= 180 and '13:12:57' in reply and '交易日未核实' in reply
    overnight = chat_quote.render(dict(status='PASS', items=[row], provider_ready_at='2026-12-11T15:59:59Z',
                                      received_at='2026-12-11T16:00:01Z'), compact=True)
    assert '2026-12-11 23:59:59' in overnight and '2026-12-12 00:00:01' in overnight


def test_draft_keeps_signed_weight_and_rejects_tampering():
    contract = dict(schema='paper-trading/v1', id='paper_old', name='组合', anchor='2026-11-09',
                    history_start='2022-01-01', universe='hs300', execution={'top_n':30},
                    code_sha256='old', factors=[dict(expression='rank(close)', weight=-1, direction=-1)])
    contract['sha256'] = content_hash(contract)
    result = draft(contract)
    assert result['new_anchor'] is None and result['status'] == 'DRAFT_ONLY'
    assert result['proposal']['factors'] == contract['factors']
    with pytest.raises(ValueError):
        draft(dict(contract, name='tampered'))
