from decimal import Decimal
import pytest
from certalpha.rights_issue_replay import ex_reference,replay_subscription


def kwargs():
    return dict(old_shares=1000,cash=10000,ratio='.3',subscription_price='7.71',
                payment_date='2020-03-23',ex_date='2020-03-31',available_date='2020-04-09')


def prices():
    return [{'date':d,'close':p} for d,p in [('2020-03-20','15.89'),('2020-03-23','15.89'),('2020-03-31','14.16'),('2020-04-09','15.31')]]


def test_cash_and_locked_shares_not_double_counted():
    r=replay_subscription(prices(),**kwargs())
    assert Decimal(r[0]['nav'])==Decimal(r[1]['nav'])
    assert Decimal(r[1]['cash'])==7687
    assert Decimal(r[2]['tradable_shares'])==1000
    assert Decimal(r[2]['locked_shares'])==300
    assert Decimal(r[3]['tradable_shares'])==1300
    assert Decimal(r[3]['locked_shares'])==0
    assert sum(Decimal(x['subscription_debit']) for x in r)==2313


def test_announced_actual_issuance_reconciles_return():
    ref=ex_reference('15.89','7.71',57909102,194547916)
    assert abs(Decimal('14.16')/ref-1-Decimal('.010443'))<Decimal('.0000005')


@pytest.mark.parametrize('change',[{'cash':1},{'old_shares':1},{'available_date':'2020-03-20'}])
def test_invalid_or_unfunded_subscription_rejected(change):
    k=kwargs();k.update(change)
    with pytest.raises(ValueError):replay_subscription(prices(),**k)
