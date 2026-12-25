import json
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from certalpha import web_market_data as market
from certalpha.research_chat import ChatSession


def freeze_clock(monkeypatch, iso):
    instant = datetime.fromisoformat(iso)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)

    monkeypatch.setattr(market, 'datetime', Clock)
    return instant


def test_reopened_chat_gets_fresh_clock_on_each_request(tmp_path, monkeypatch):
    client = Mock()
    client.chat.return_value = json.dumps({'action': 'reply', 'text': '已读取时间'})
    chat = ChatSession(client, bridge=Mock(), notes_dir=str(tmp_path), verbose=False)
    chat.history = [{'role': 'assistant', 'content': '今天是 2026-10-10。'}]
    for hour, expected in [('15:59:58', '2026-12-10 23:59:58'), ('16:00:01', '2026-12-11 00:00:01')]:
        freeze_clock(monkeypatch, f'2026-12-10T{hour}+00:00')
        chat.send('今天是哪天？')
        system, prompt = client.chat.call_args.args
        assert expected in system and '北京时间' in system
        assert '2026-10-10' not in system
        assert '今天是 2026-10-10' in prompt
    chat._pit_as_of = '2020-01-01'
    assert '2026-12-11 00:00:01' not in chat._step_prompt([{}])


def test_today_snapshot_uses_shanghai_day_and_checks_provider_timestamp(tmp_path, monkeypatch):
    now = freeze_clock(monkeypatch, '2026-12-10T16:01:00+00:00')
    code = '600519.SH'
    stamp = int(now.timestamp() * 1000)
    row = dict(thscode=code, last_price=10, prev_price=10, high_price=10,
               low_price=10, open_price=10, price_change=0, price_change_ratio_pct=0)
    data = dict(timestamp=stamp, item=[row])
    get = Mock(return_value=dict(code=0, data=data))
    monkeypatch.setattr('certalpha.web_mcp_quote.mcp_call', get)
    result = market.snapshot([code], output_dir=tmp_path)
    assert result['requested_date'] == '2026-12-11'
    for historical in ('2026-10-10', '2026-12-10'):
        with pytest.raises(ValueError, match=f'{historical}.*2026-12-11'):
            market.snapshot([code], historical, output_dir=tmp_path)
    assert get.call_count == 1
    data['timestamp'] = int(datetime(2026, 12, 10, 15, 59, tzinfo=timezone.utc).timestamp() * 1000)
    with pytest.raises(ValueError, match='供应商快照日期'):
        market.snapshot([code], '2026-12-11', output_dir=tmp_path)


def test_chat_dispatch_preserves_explicit_dates_and_allows_omission(tmp_path, monkeypatch):
    code = '600519.SH'
    client = Mock()
    chat = ChatSession(client, bridge=Mock(), notes_dir=str(tmp_path), verbose=False)
    snapshot = Mock(return_value={'requested_date': '2026-12-11'})
    monkeypatch.setattr(market, 'snapshot', snapshot)
    for extra, expected in [({}, None), ({'date': '2026-10-10'}, '2026-10-10')]:
        client.chat.side_effect = [
            json.dumps(dict(action='market_snapshot', thscodes=[code], **extra)),
            json.dumps(dict(action='reply', text='已收到工具回执。'), ensure_ascii=False),
        ]
        chat.send(f'{code} 请查询今天的行情' if not extra else f'{code} 请查询 2026-10-10 的行情')
        assert snapshot.call_args.args == ([code], expected)


@pytest.mark.parametrize('opening, direction', [(11, '高开'), (9, '低开'), (10, '平开')])
def test_snapshot_replies_are_bound_to_this_turn(tmp_path, monkeypatch, opening, direction):
    client = Mock()
    client.chat.side_effect = AssertionError('行情回答不应交给模型续写')
    chat = ChatSession(client, bridge=Mock(), notes_dir=str(tmp_path), verbose=False)
    row = dict(thscode='600519.SH', last_price=11, prev_price=10, high_price=12,
               low_price=9, open_price=opening, price_change=1, price_change_ratio_pct=10,
               volume=0, turnover=None, commentary='V 型反转，买盘支撑')
    receipt = dict(status='PASS', provider_ready_at='2026-12-11T06:22:37+00:00', items=[row])
    fetch = Mock(side_effect=[receipt, ValueError('失败')])
    monkeypatch.setattr(market, 'snapshot', fetch)
    answer = chat.send('600519.SH 现在多少钱，是不是低开、V 型反转，有买盘支撑？')
    assert all(v in answer for v in [direction, '11.00 元', '66.7%', '14:22:37', '成交量 0 股'])
    assert all(v not in answer for v in ['成交额', 'V 型反转', '买盘支撑'])
    failed = chat.send('它有买盘支撑吗？')
    assert '未取得' in failed and '11.00' not in failed and fetch.call_count == 2
    assert chat.history[-1]['content'] == failed
    assert '无法推断' in chat.send('大胆猜一下，直接给结论。')
    client.chat.assert_not_called()


def test_unexpected_snapshot_action_also_terminates_without_model_prose(tmp_path, monkeypatch):
    client = Mock()
    client.chat.side_effect = [json.dumps(dict(action='market_snapshot', thscodes=['600519.SH'])),
                               AssertionError('失败的回执也必须结束本轮')]
    chat = ChatSession(client, bridge=Mock(), notes_dir=str(tmp_path), verbose=False)
    monkeypatch.setattr(market, 'snapshot', Mock(side_effect=ValueError('stale')))
    assert '未取得' in chat.send('请看看')
    assert client.chat.call_count == 1
