from fractions import Fraction
import pytest
from certalpha.strict_execution_inputs import SettlementBook
from test_backtest_repair_20261029 import event

@pytest.mark.parametrize('qty', [0,1,10,100,12345])
def test_floor_ceil_are_integer_and_preserve_residual(qty):
    outputs=[]
    for mode in ('floor','ceil'):
        b=SettlementBook([event(cash_dividend_per_share=0,split_numerator=13000447,
            split_denominator=10000000,share_available_date='2022-01-05')], '2022-01-03',fractional_policy=mode)
        b.after_close('2022-01-04',{'000001':qty})
        a,s=b.before_open('2022-01-05',{'000001':qty},residual_prices_cny={'000001':'20'})
        x=b.audit[-1]; outputs.append(x['shares_created'])
        theoretical=Fraction(qty*3000447,10000000)
        assert x['floor_extra_shares']==int(theoretical)
        assert Fraction(x['residual_numerator'],x['residual_denominator'])==theoretical-int(theoretical)
        assert x['residual_value_is_cash'] is False
        assert b.receivable_cents==0
        assert s['000001']==qty+x['shares_created']
        assert len(a)==int(x['shares_created']>0)
    assert outputs[1]-outputs[0] in (0,1)

def test_exact_remains_blocked_and_unknown_policy_rejected():
    b=SettlementBook([event(split_numerator=3,split_denominator=2,share_available_date='2022-01-05')], '2022-01-03')
    b.after_close('2022-01-04',{'000001':1})
    with pytest.raises(ValueError,match='fractional'): b.before_open('2022-01-05',{'000001':1})
    with pytest.raises(ValueError,match='policy'): SettlementBook([], '2022-01-03',fractional_policy='round')
