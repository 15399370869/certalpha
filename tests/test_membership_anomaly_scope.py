import pandas as pd
from certalpha.universe_coverage import replay_membership


def inputs():
    members = [str(i).zfill(6) for i in range(1, 301)]
    seed = {'index_code': '000300', 'members': members,
            'effective_date': '2020-01-01', 'available_date': '2020-01-01'}
    # Invalid removal plus addition: 301. Next day's valid removal: 300 again.
    events = pd.DataFrame({'dt': ['2020-01-03'] * 2 + ['2020-01-06'],
                           'code': ['888888', '999999', '000001'], 'Chgsmp04': [2, 1, 2]})
    return seed, events, members + ['999999']


def test_daily_block_preserves_prior_days_and_does_not_clear_at_300():
    seed, events, codes = inputs()
    original = events.copy(deep=True)
    m = replay_membership(['2020-01-02', '2020-01-03', '2020-01-06'], codes, events, '000300', seed)
    audit = m.attrs['universe_coverage']
    assert [r['acceptance_status'] for r in audit['daily']] == ['PASS', 'BLOCKED', 'BLOCKED']
    assert [r['reconstructed_members'] for r in audit['daily']] == [300, 301, 300]
    assert audit['membership_complete'] is False
    assert audit['membership_blocked_from'] == '2020-01-03'
    issue = audit['event_integrity_errors'][0]['issues'][0]
    assert issue == {'code': '888888', 'reason_code': 'REMOVE_ABSENT_MEMBER',
                     'reason': '剔除前成员不存在', 'status': 'UNRESOLVED'}
    pd.testing.assert_frame_equal(events, original)


def test_late_query_cannot_hide_earlier_invalid_event():
    seed, events, codes = inputs()
    audit = replay_membership(['2020-01-07'], codes, events, '000300', seed).attrs['universe_coverage']
    assert audit['daily'][0]['reconstructed_members'] == 300
    assert audit['daily'][0]['acceptance_status'] == 'BLOCKED'
    assert audit['membership_blocked_from'] == '2020-01-03'


def test_new_complete_seed_only_recovers_new_range():
    seed, events, codes = inputs()
    old = replay_membership(['2020-01-07'], codes, events, '000300', seed).attrs['universe_coverage']
    new_seed = dict(seed, effective_date='2020-01-06', available_date='2020-01-07',
                    members=seed['members'][1:] + ['999999'])
    new = replay_membership(['2020-01-07'], codes, events, '000300', new_seed).attrs['universe_coverage']
    assert old['membership_complete'] is False
    assert new['membership_complete'] is True
    assert new['membership_blocked_from'] is None
    # This synthetic test checks replay boundaries, not acceptance of real new seeds.


def test_missing_seed_or_panel_columns_never_get_daily_pass():
    seed, _, codes = inputs()
    empty = pd.DataFrame(columns=['dt', 'code', 'Chgsmp04'])
    missing_seed = replay_membership(['2020-01-02'], codes, empty, '000300').attrs['universe_coverage']
    missing_column = replay_membership(['2020-01-02'], codes[1:], empty, '000300', seed).attrs['universe_coverage']
    assert missing_seed['daily'][0]['acceptance_status'] == 'BLOCKED'
    assert missing_column['daily'][0]['acceptance_status'] == 'BLOCKED'
