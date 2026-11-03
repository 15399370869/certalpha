import pandas as pd
import pytest

from certalpha.financial_temporal_guard import validate_events, FinancialTemporalError


def event(**kw):
    row = dict(code='000554', rp='2012-12-31', eff='2013-03-20',
               DeclareDate='2013-03-20', _first_publication='2013-03-20',
               IfCorrect=0, value=100.)
    row.update(kw)
    frame = pd.DataFrame([row])
    for key in ('rp', 'eff', 'DeclareDate', '_first_publication'):
        frame[key] = pd.to_datetime(frame[key])
    return frame


def check(frame, **kw):
    return validate_events(frame, table='FS_Combas', field='total_assets',
        codes=kw.get('codes', ['000554']), end=kw.get('end', '2014-01-01'))


@pytest.mark.parametrize('kw,reason', [
    (dict(eff='2012-06-09', IfCorrect=1), 'AVAILABILITY_BEFORE_PERIOD_END'),
    (dict(eff='2013-03-19', IfCorrect=1), 'CORRECTION_BEFORE_FIRST_PUBLICATION'),
    (dict(_first_publication='2012-06-09'), 'FIRST_PUBLICATION_BEFORE_PERIOD_END'),
    (dict(IfCorrect=None), 'INVALID_VERSION'),
    (dict(IfCorrect=-1), 'INVALID_VERSION'),
    (dict(IfCorrect=0.5), 'INVALID_VERSION'),
])
def test_reject_invalid_temporal_versions(kw, reason):
    with pytest.raises(FinancialTemporalError) as ex:
        check(event(**kw))
    assert reason in {v['reason'] for v in ex.value.violations}


def test_conflicting_values_same_version_rejected():
    with pytest.raises(FinancialTemporalError, match='CONFLICTING_VALUES'):
        check(pd.concat([event(), event(value=200.)]))


def test_valid_correction_and_identical_duplicate_allowed():
    check(pd.concat([event(), event(), event(IfCorrect=1, eff='2013-04-01', value=200.)]))


def test_unrelated_security_and_future_version_cannot_block_past():
    check(event(eff='2012-06-09'), codes=['000001'])
    check(event(IfCorrect=-1), end='2013-03-19')


def test_loader_rejects_real_counterexample_shape(monkeypatch):
    from certalpha import csmar_loader as loader
    tables = {
        'FIN_PreDisclosure': pd.DataFrame([dict(Stkcd='000554', Accper='2012-12-31', Actudt='2013-03-20')]),
        'FS_Combas': pd.DataFrame([dict(Stkcd='000554', Accper='2012-12-31',
            DeclareDate='2012-06-09', IfCorrect=1, Typrep='A', A001000000=997247245.17)]),
    }
    empty = pd.DataFrame(columns=['Stkcd', 'Accper', 'DeclareDate', 'IfCorrect', 'Typrep'])
    monkeypatch.setattr(loader, '_load_table', lambda name: tables.get(name, empty).copy())
    with pytest.raises(FinancialTemporalError, match='000554'):
        loader.load_finance_panels_b(pd.to_datetime(['2012-06-11']), ['000554'])
    panels, _ = loader.load_finance_panels_b(pd.to_datetime(['2012-06-08']), ['000554'])
    assert pd.isna(panels['total_assets'].iloc[0, 0])
