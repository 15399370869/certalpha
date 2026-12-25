"""Diagnostic regressions. Only synthetic panels, no runtime or registry writes."""
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import multifactor_comparison as mc, multifactor_diagnostics as diag
from test_multifactor_p1 import market


def test_absolute_before_averaging_on_shared_ranks():
    a = pd.Series(np.arange(24, dtype=float))
    b = a.copy()
    b.iloc[5:11] = np.nan
    c = mc.correlation_report(["a", "b"], [[a,b],[a,-b],[a, a*0]])
    assert c["matrix"][0][1] == 0 and c["abs_matrix"][0][1] == 1
    assert c["avg_abs_offdiag"] == 1 and c["counts"][0][1] == 2
    assert c["max_pair"]["mean_abs"] == 1 and c["max_pair"]["corr"] == 0


@pytest.mark.parametrize("length", [41, 44])
def test_block_interval_against_direct_resampling(length):
    rng = np.random.default_rng(901)
    x = rng.normal(size=(length,3))
    x[3,1] = np.nan
    result = mc.paired_delta(x[:,0],x[:,1:])
    x = np.delete(x,3,axis=0)
    n = len(x)
    ids = np.random.default_rng(mc.SEED).integers(n,size=(mc.DRAWS,(n+7)//8))
    sample = x[((ids[:,:,None]+np.arange(8))%n).reshape(mc.DRAWS,-1)[:,:n]]
    ir = sample.mean(1) / sample.std(1,ddof=1)
    direct = np.quantile(ir[:,0] - ir[:,1:].max(axis=1), [.025,.975])
    assert result["paired_dates"] == n
    assert result["ci95"] == pytest.approx(direct, abs=1e-6)
    assert mc.paired_delta(x[:,0], x[:,0])["ci95"] == [0.,0.]
    assert mc.paired_delta(x[:7,0],x[:7,1])["ci95"] is None
    assert mc.paired_delta(x[:,0],x[:,0]*0)["delta_icir"] is None


def fixture(monkeypatch):
    pit = market(155, 31)
    rng = np.random.default_rng(88)
    for key in ["open","close"]:
        pit.data[key] = rng.uniform(3.,9.,(155,31))
    monkeypatch.setattr(diag,"get_panel",lambda **kw: pit)
    p = dict(factors=[dict(expression="close",weight=.3,name="same"),
                      dict(expression="open",weight=.7,name="same")], top_n=5,
             horizon=5,rebalance_days=5,start=str(pit.data.index[70].date()),
             end=str(pit.data.index[-1].date()),max_dates=None)
    return pit,p


def test_ordered_addition_is_paired_recomposition(monkeypatch):
    pit,p=fixture(monkeypatch)
    r=diag.calculate(p)
    json.dumps(r,allow_nan=False)
    first,second=r["orthogonal"]
    assert first["incremental_icir"] is None and first["addition"] is None
    assert second["order"] == 2 and second["name"] == first["name"]
    assert second["incremental_icir"] == r["composite"]["drop_one"][1]["delta_icir"]
    assert second["addition"]["ci95"] == r["composite"]["drop_one"][1]["ci95"]
    assert second["incremental_icir"] == pytest.approx(
        r["composite"]["icir"]-r["factors"][0]["icir"],abs=.00011)
    assert second["incremental_icir"] != pytest.approx(second["residual_icir"]-first["residual_icir"],abs=.00011)


def test_four_way_matched_rolling_and_future_price_perturbation(monkeypatch):
    pit,p=fixture(monkeypatch)
    result=diag.calculate(p)
    c=result["weight_comparison"]
    assert c["available"] and c["n"] == 16 and not c["excluded"]
    assert c["methods"]["manual"]["icir"] == result["composite"]["icir"]
    assert len(c['pairs'])==6
    for row in c["rows"]:
        assert row["fit_last_exit"] == row["date"]
        assert row["weights"]["manual"] == [.3,.7]
        assert row["weights"]["equal"] == [.5,.5]
        assert row["weights"]["shrunk"] == pytest.approx(.25 + .5*np.array(row["weights"]["rolling"]))
        assert row["n_common"]==31
    date=pit.data.index[85]
    pit.data.loc[pit.data.index>date,('close','000001')]=999.
    mutated=diag.calculate(p)["weight_comparison"]
    for i in range(4):
        assert mutated["rows"][i]["weights"] == c["rows"][i]["weights"]
    assert mutated["rows"][3]["ic"] != c["rows"][3]["ic"]


def test_training_shortfall_and_no_positive_factor(monkeypatch):
    x=np.arange(60,dtype=float)
    w,fallback=mc.rolling_weights(np.column_stack((-x,-x)))
    assert fallback and list(w)==[.5,.5]
    assert mc.rolling_weights(np.column_stack((x,x))[:-1]) is None
    pit,p=fixture(monkeypatch)
    p["start"]=str(pit.data.index[55].date())
    r=diag.calculate(p)["weight_comparison"]
    assert len(r["excluded"])==2 and r["start"]==str(pit.data.index[65].date())
    assert all(s["n"]==r["n"] for s in r["methods"].values())


def test_pit_metadata_is_preserved_and_not_used_as_signal(monkeypatch):
    pit,p=fixture(monkeypatch)
    pit.data.attrs["universe_coverage"] = {"audit":["constant"]}
    original=pit.data.copy()
    r=diag.calculate(p)
    assert r["weight_comparison"]["available"]
    assert pit.data.attrs==original.attrs
    pd.testing.assert_frame_equal(pit.data, original)


def test_undefined_residual_does_not_hide_paired_increment(monkeypatch):
    pit,p=fixture(monkeypatch)
    p["factors"][1]["expression"]="2*close"
    r=diag.calculate(p)
    assert r["orthogonal"][1]["residual_icir"] is None
    assert r["orthogonal"][1]["incremental_icir"] == 0
    assert r["orthogonal"][1]["addition"]["ci95"] == [0.,0.]
