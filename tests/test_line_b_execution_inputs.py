import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('line_b',ROOT/'scripts/line_b_execution_inputs.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_absent_zero_or_invalid_price_is_unknown_and_trade_permission_not_inferred():
    r=module.normalize({'f57':'000001','f58':'平安银行','f60':10,'f51':'-','f52':0,'f47':0},
                       '000001','2026-10-30T13:30:00+00:00',{'test':True})
    assert r['reference_price_cny']==10
    assert r['limit_up_cny'] is None and r['limit_down_cny'] is None
    assert r['observed_trades_in_quote_day'] is False
    assert r['suspended'] is None and r['M_trade'] is None
    assert r['name_marker_is_official_st_status'] is False
    assert r['known_before_order_submission'] is False

def test_bad_identity_and_inverted_range_are_rejected():
    with pytest.raises(ValueError,match='identity'):module.normalize({'f57':'000002'},'000001','2026-10-30T13:30:00+00:00',{})
    with pytest.raises(ValueError,match='range'):module.normalize({'f57':'000001','f51':9,'f52':11},'000001','2026-10-30T13:30:00+00:00',{})

def test_name_marker_is_not_official_state():
    r=module.normalize({'f57':'000001','f58':'*ST测试'},'000001','2026-10-30T13:30:00+00:00',{})
    assert r['name_has_st_marker'] is True
    assert r['name_marker_is_official_st_status'] is False
    assert r['buy_allowed'] is None

def test_quote_timestamp_cannot_be_from_future():
    with pytest.raises(ValueError,match='future'):module.normalize({'f57':'000001','f86':9999999999},'000001','2026-10-30T13:30:00+00:00',{})
