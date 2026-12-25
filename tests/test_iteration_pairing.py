"""Regression tests across the worker, the PIT sample and paired inference."""
import numpy as np
import pandas as pd
import pytest

from certalpha.orchestrator import compile_expression
from certalpha.paired_evidence import FILE, paired_metrics, save_panel
from certalpha.prescreen import daily_rank_ic, prescreen_with_ic
from certalpha.spec import FactorSpec
from certalpha.statistical_validation import InferencePolicy, statistical_report
from scripts import _ws_run_factor as worker


def test_single_warmup_and_same_pit_series_through_worker(tmp_path,monkeypatch):
    dates = pd.bdate_range('2022-12-19',periods=119)
    rng = np.random.default_rng(12)
    close = pd.DataFrame(rng.uniform(20,50,(119,30)),index=dates,
                         columns=[f"{i:06d}" for i in range(30)])
    mask = close.notna()
    mask.iloc[:60,:8] = False
    mask.iloc[60:,-8:] = False
    history = pd.concat(dict(open=close,close=close,universe_member=mask),axis=1)
    labels = close.shift(-5)/close-1
    expr = "rank(delay(close,20)/close)"
    fn = compile_expression(FactorSpec("test","test","test",expr),history)
    meta = {}
    p,y,scores,active = worker._prescreen_window(history,labels,fn(history),mask,metadata=meta)
    assert meta["signal_window"]["warmup_days"] == 20 and len(p)==99
    expected = daily_rank_ic((close.shift(20)/close).where(mask),labels).reindex(p.index)
    assert expected.count() == 94
    assert abs(daily_rank_ic(close.shift(20)/close,labels).mean()-expected.mean())>1e-5
    pr,ic = prescreen_with_ic(lambda _:scores,p,y,universe_mask=active,info_metrics=False)
    pd.testing.assert_series_equal(ic,expected)
    assert pr.coverage == 1 and pr.mean_rankic == round(expected.mean(),5)
    stats = statistical_report(ic,direction=1,policy=InferencePolicy(horizon=5))["ic"]
    assert stats["n"]==94 and stats["raw_mean"]==pytest.approx(expected.mean())
    monkeypatch.setattr(worker,"_live",lambda *a:None)
    chart,_ = worker._chart_series(lambda _:scores,p,y,str(tmp_path),
                                   universe_mask=active,calendar_ic=ic)
    assert len(chart["ic20"])==19
    for pt in chart["ic20"]:
        assert pt["v"] == round(expected.loc[:pt["d"]].dropna().tail(20).mean(),4)
    sample = save_panel(tmp_path,scores,y,active,calendar_ic=ic)
    assert sample["dates"]==94 and sample["cells"]==94*22
    with np.load(tmp_path/FILE,allow_pickle=False) as data:
        np.testing.assert_allclose(data["daily_ic"],expected,equal_nan=True)
    parent = (close.shift(16)/close).where(mask).iloc[16:]
    pair = paired_metrics(parent,labels.loc[parent.index],scores,y,dates,5,folder=tmp_path)
    assert pair["dates"]==94 and pair["original_dates"]==[98,94]
    daily = pd.read_csv(tmp_path/pair["daily"]["file"])
    np.testing.assert_allclose(daily.delta,daily.child-daily.parent,atol=1e-12)
    assert pair["inference"]["n"] == 94 and pair["inference"]["hac_lag"]>=4
    assert daily.delta.mean() == pytest.approx(pair["inference"]["raw_mean"])
    assert daily.stocks.eq(22).all() and pair["cells"]==94*22
