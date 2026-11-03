import pandas as pd
import pytest

from certalpha.production_anomalies import audit_rows, ProductionDataBlocked
from certalpha.csmar_limit_guard import require_consistent_limits


def report(**kw):
    row = dict(instrument='000011', date='2012-01-05', limit_status=0,
               upper_limit_price=6.36, lower_limit_price=5.76, close=6.0)
    row.update(kw)
    return audit_rows([row], kind='market_state', source='synthetic', source_sha256='a'*64,
                      start='2012-01-05', end='2012-01-05')


@pytest.mark.parametrize('kw', [dict(close=5.46), dict(high=6.38), dict(low=5.70),
    dict(close=6.36), dict(close=6.0, limit_status=1), dict(is_limit_down=True),
    dict(upper_limit_price=float('nan')), dict(lower_limit_price=-1),
    dict(is_one_price_limit_up=True, open=6.36, close=6.0),
    dict(raw_close=5.46), dict(close=float('inf')), dict(upper_limit_price=5.76)])
def test_conflicts_not_rescued_by_valid_status(kw):
    assert 'LIMIT_STATE_CONFLICT' in report(**kw)['reason_counts']


@pytest.mark.parametrize('kw', [dict(), dict(close=6.36, limit_status=1, is_limit_up=True),
    dict(close=5.76, limit_status=-1), dict(close=6.35),
    dict(close=6.0, high=6.36), dict(close=6.36, open=6.36, high=6.36, low=6.36,
        limit_status=1, is_one_price_limit_up=True)])
def test_valid_states_and_intraday_touch(kw):
    assert report(**kw)['status'] == 'OBSERVED_RULES_PASS'


def test_real_000011_shape_blocks_csmar_status_adapter():
    raw = pd.DataFrame([dict(code='000011', dt=pd.Timestamp('2012-01-05'),
        Opnprc=5.75, Hiprc=5.98, Loprc=5.45, Clsprc=5.46,
        LimitUp=6.36, LimitDown=5.76, LimitStatus=0)])
    with pytest.raises(ProductionDataBlocked):
        require_consistent_limits(raw)
    raw[['Opnprc', 'Hiprc', 'Loprc', 'Clsprc']] = [6., 6.1, 5.9, 6.]
    require_consistent_limits(raw)


def test_cny_half_cent_rule_does_not_certify_or_reject_usd_b_shares():
    raw = pd.DataFrame([dict(code='900937', dt=pd.Timestamp('2023-01-31'), Markettype=2,
        Opnprc=.5, Hiprc=.51, Loprc=.49, Clsprc=.508, LimitUp=.51, LimitDown=.45, LimitStatus=0)])
    require_consistent_limits(raw)  # outside this policy; not evidence of B-share validity


def test_legacy_bundle_cannot_publish_flags_for_conflicting_raw_prices(monkeypatch):
    from certalpha import csmar_loader as loader
    raw = pd.DataFrame([dict(Stkcd='000011', Trddt='2012-01-05', Markettype=4,
        Opnprc=5.75, Hiprc=5.98, Loprc=5.45, Clsprc=5.46, LimitUp=6.36,
        LimitDown=5.76, LimitStatus=0, PreClosePrice=6.06, Dretwd=-.099,
        Dnshrtrd=10000, Dnvaltrd=54600)])
    monkeypatch.setattr(loader, '_load_table', lambda *a, **kw: raw.copy())
    with pytest.raises(ProductionDataBlocked):
        loader.load_price_bundle('2012-01-05', '2012-01-05', codes=['000011'])
