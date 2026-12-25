import pytest
from certalpha.current_shsz_universe import assemble_roster, attach_trade_states, suspension_observations


def row(code='600001', name='示例股份', day='2000-01-01'):
    return {'证券代码': code, '证券简称': name, '上市日期': day}


def test_excludes_other_markets_delisting_pending_ipo_but_keeps_st():
    kept, excluded = assemble_roster({'sh_main': [row(), row('600002', '*ST示例'),
        row('600003', '示例退'), row('688827', day='2026-11-10'), row('920001')]}, '2026-11-03')
    assert [r['code'] for r in kept] == ['600001', '600002']
    assert {r['reason'] for r in excluded} == {'DELISTING_NAME_EXCLUDED', 'NOT_YET_LISTED', 'NON_SHSZ_A_CODE'}


def test_duplicate_roster_fails():
    with pytest.raises(ValueError, match='duplicate'):
        assemble_roster({'sh_main': [row(), row()]}, '2026-11-03')


def test_missing_state_unknown_and_index_is_not_stock():
    roster, _ = assemble_roster({'sh_main': [row()]}, '2026-11-03')
    result = attach_trade_states(roster, [{'code': 'sh.000001', 'tradeStatus': '1'}], '2026-11-02')
    assert result[0]['trade_state'] == 'UNKNOWN'
    assert result[0]['trading_authorized'] is False


def test_suspension_does_not_remove_current_stock():
    roster, _ = assemble_roster({'sh_main': [row()]}, '2026-11-03')
    assert attach_trade_states(roster, [{'code': 'sh.600001', 'tradeStatus': '0'}], '2026-11-02')[0]['trade_state'] == 'SUSPENDED'


def test_future_listing_not_trading_on_prior_day():
    roster, _ = assemble_roster({'sh_main': [row(day='2026-11-03')]}, '2026-11-03')
    assert attach_trade_states(roster, [], '2026-11-02')[0]['trade_state'] == 'NOT_YET_LISTED'


def test_wrong_date_suspension_not_backfilled():
    result = suspension_observations([{'代码': '600001', '停牌时间': '2026-11-03T00:00:00'}], '2026-11-02', {'600001'})
    assert result[0]['usable_as_requested_day_snapshot'] is False


def test_unknown_listing_date_quarantined():
    kept, excluded = assemble_roster({'sh_main': [row(day='None')]}, '2026-11-03')
    assert not kept and excluded[0]['reason'] == 'UNKNOWN_LISTING_DATE'


def test_exchange_listed_302_code_is_included():
    kept, excluded = assemble_roster({'sz': [{'A股代码': '302132', 'A股简称': '中航成飞',
        'A股上市日期': '2010-08-27'}]}, '2026-11-03')
    assert kept[0]['code'] == '302132' and not excluded
