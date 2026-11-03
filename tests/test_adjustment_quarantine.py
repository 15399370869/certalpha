import pandas as pd
import pytest
from certalpha.adjustment_quarantine import require_adjustment_quality
from certalpha.adjustment_quarantine import prepare_adjustment


@pytest.mark.parametrize('mode',['csmar_total_return','csmar_price_return'])
def test_known_bad_comparable_price_is_blocked(mode):
    dates=pd.to_datetime(['2024-06-21'])
    raw=pd.DataFrame({'code':['002076'],'dt':dates})
    with pytest.raises(ValueError,match='ADJUSTMENT_SOURCE_QUARANTINED'):
        require_adjustment_quality(raw,dates,['002076'],mode)


@pytest.mark.parametrize('mode,day,code',[('raw','2024-06-21','002076'),
    ('csmar_total_return','2024-06-20','002076'),('csmar_total_return','2024-06-21','000001')])
def test_raw_other_date_other_security_not_blocked(mode,day,code):
    dates=pd.to_datetime([day]);raw=pd.DataFrame({'code':[code],'dt':dates})
    require_adjustment_quality(raw,dates,[code],mode)


def source_row():
    return pd.DataFrame({'code':['002076'],'dt':pd.to_datetime(['2024-06-21']),
                         'Clsprc':[1.61],'Adjprcwd':[9.284216],'Adjprcnd':[8.693981]})


def test_user_override_is_scoped_and_preserves_original():
    raw=source_row()
    fixed=prepare_adjustment(raw,pd.DatetimeIndex(raw.dt),['002076'],'csmar_total_return')
    assert fixed.Adjprcwd.iloc[0] == pytest.approx(10.819522)
    assert raw.Adjprcwd.iloc[0] == 9.284216
    assert fixed.Adjprcnd.iloc[0] == 8.693981


def test_user_override_does_not_release_other_mode():
    raw=source_row()
    with pytest.raises(ValueError,match='QUARANTINED'):
        prepare_adjustment(raw,pd.DatetimeIndex(raw.dt),['002076'],'csmar_price_return')


@pytest.mark.parametrize('column,value',[('Clsprc',1.62),('Adjprcwd',10.0),('Adjprcwd',float('nan'))])
def test_changed_source_requires_new_ruling(column,value):
    raw=source_row();raw.loc[0,column]=value
    with pytest.raises(ValueError,match='SOURCE_MISMATCH'):
        prepare_adjustment(raw,pd.DatetimeIndex(raw.dt),['002076'],'csmar_total_return')
