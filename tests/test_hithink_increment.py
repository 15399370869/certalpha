import copy
import pandas as pd
import pytest
from certalpha.hithink_increment import envelope, normalize_raw, compare_raw


def payload():
    return {'code': 0, 'data': {'thscode': '000001.SZ', 'adjust': 'none', 'interval': '1d', 'item': [
        {'date_ms': int(pd.Timestamp('2026-09-14', tz='Asia/Shanghai').timestamp()*1000),
         'open_price': 10, 'high_price': 12, 'low_price': 9, 'close_price': 11,
         'volume': 1200, 'turnover': 13200}]}}


def normalize(body):
    return normalize_raw(body, '000001', '2026-09-12', '2026-09-30')


def test_raw_units_and_local_date_preserved():
    row = normalize(payload()).iloc[0]
    assert row.date == '2026-09-14'
    assert row.volume == 1200 and row.amount == 13200


def test_wrong_stock_response_rejected():
    body = payload(); body['data']['thscode'] = '600000.SH'
    with pytest.raises(ValueError, match='identity'): normalize(body)


@pytest.mark.parametrize('adjust', ['forward', 'backward', None])
def test_adjusted_response_cannot_masquerade_as_raw(adjust):
    body = payload(); body['data']['adjust'] = adjust
    with pytest.raises(ValueError): normalize(body)


@pytest.mark.parametrize('fault', ['duplicate', 'future', 'nan', 'inverted'])
def test_corrupt_bars_rejected(fault):
    body = payload(); row = body['data']['item'][0]
    if fault == 'duplicate': body['data']['item'].append(copy.deepcopy(row))
    if fault == 'future': row['date_ms'] += 100*86400000
    if fault == 'nan': row['volume'] = float('nan')
    if fault == 'inverted': row['low_price'] = 13
    with pytest.raises(ValueError): normalize(body)


def test_no_events_is_not_successful_business_response():
    with pytest.raises(ValueError): envelope({'structuredContent': {'code': 3002, 'data': {}}})


def test_missing_values_and_missing_rows_are_not_agreement():
    original = normalize(payload()); candidate = original.copy()
    candidate.loc[0, 'close'] = float('nan')
    result = compare_raw(candidate, original, {'close': .011})
    assert result['fields']['close']['invalid_pairs'] == 1
    assert result['fields']['close']['outside_tolerance'] == 1
    result = compare_raw(original.iloc[:0], original, {'close': .011})
    assert result['paired_rows'] == 0 and result['reference_unpaired'] == 1


def test_duplicate_join_rejected():
    original = normalize(payload())
    with pytest.raises(ValueError): compare_raw(pd.concat([original, original]), original, {'close': .01})
