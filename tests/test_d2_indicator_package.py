import numpy as np
import pandas as pd
from scripts.build_d2_indicator_package import labels, summarize

def test_label_maturity_and_intervening_missing_quote():
    close=pd.DataFrame({'a':np.arange(12)+10.})
    eligible=close.gt(0);eligible.loc[3,'a']=False
    y,r=labels(close,close,eligible,5)
    assert y.iloc[:4].isna().all().all()
    assert np.isfinite(y.iloc[4,0])
    assert y.iloc[-5:].isna().all().all()
    assert pd.isna(r.iloc[1,0])

def test_empty_signals_never_report_zero_return_as_success():
    blank=np.full((25,20),np.nan)
    m=summarize(blank,np.ones_like(blank),np.zeros_like(blank),dict(top_k=20,cost_bps=20,minimum_ic_days=20))
    assert m['diagnostic_net_return'] is None
    assert m['return_status']=='BLOCKED_DATA_GAP'
