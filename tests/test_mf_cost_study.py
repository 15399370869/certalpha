import pandas as pd
import numpy as np
import pytest

from certalpha.mf_cost_study import constrain, relative, residual, exposures, make_scores, EXPRESSIONS
from scripts.run_mf_cost_study import main


def test_path_from_applied_not_raw():
    p = [.5,.5]
    for x, expected in zip([1,1,1,0,0,0,0,0], [.6,.7,.7,.6,.5,.4,.3,.3]):
        new = constrain([x,1-x], p)
        np.testing.assert_allclose(new, [expected,1-expected])
        assert np.abs(new-p).max() <= .1+1e-12
        p = new
    np.testing.assert_allclose(constrain([0,1],p,change=1), [.3,.7])
    for kw in [dict(cap=.45),dict(change=-.1),dict(change=.05,cap=.5)]:
        with pytest.raises(ValueError):
            constrain([1,0],p,**kw)


def test_orthogonal_and_unobserved():
    rng = np.random.default_rng(7)
    x = exposures(pd.DataFrame(dict(size=rng.normal(size=60), vol=rng.normal(size=60),
                                     industry=["11","12","13"]*20)))
    score = x["size"]*2 + x.vol - rng.normal(size=60)
    r = residual(score, x)
    np.testing.assert_allclose(r.groupby(x.industry).mean(), 0, atol=1e-12)
    np.testing.assert_allclose(x[["size","vol"]].T @ r, 0, atol=1e-12)
    with pytest.raises(ValueError):
        residual(score, x.iloc[:-1])
    with pytest.raises(ValueError):
        residual(score, x.mask(x.index.to_series().eq(0)))


def test_relative_stops_at_observed_prefix():
    n = pd.Series([1,1.2,1.1,1.5])
    b = pd.Series([100,110,105])
    r = relative(n,b)
    assert r["excess"] == pytest.approx(.05)
    a = np.array([.1,1.1/1.2-105/110])
    assert r["ir"] == pytest.approx(np.sqrt(252)*a.mean()/a.std(ddof=1))
    assert relative(n,n)["ir"] is None
    for bad in (b.drop(1), b.mask(b.eq(110)), b.shift(1), b.rename(index={1:4})):
        with pytest.raises(ValueError):
            relative(n,bad)


def test_tampered_input_never_runs(tmp_path):
    (tmp_path/"manifest.json").write_text('{"files":{"panel.parquet":"wrong"}}')
    (tmp_path/"panel.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="input changed"):
        main(tmp_path,tmp_path/"out",1)
    assert not (tmp_path/"out").exists()


def test_labels_do_not_choose_stocks(monkeypatch):
    # Generate two dates. Substitute only the external P2 parity check.
    rng = np.random.default_rng(12)
    days = pd.bdate_range("2024-01-02",periods=111)
    def frame(data):
        return pd.DataFrame(data, index=days, columns=[f"{i:06d}" for i in range(50)])
    close = frame(100+rng.normal(size=(len(days),50)))
    panel = pd.concat(dict(close=close, open=close.copy(), volume=close**2+rng.normal(size=close.shape),
        total_mv=close*1000, is_listed=frame(1), is_delisted=frame(0), universe_member=frame(1),
        has_market_row=frame(1), adjustment_factor=frame(1)), axis=1)
    groups = frame("11")
    groups.iloc[100,0] = None
    cfg = dict(start=str(days[100].date()), factors=[dict(expression=x,weight=w)
        for x,w in zip(EXPRESSIONS,[.3,.7])], horizon=5, rebalance_days=5, universe="hs300",top_n=30)
    ref = pd.DataFrame(0.,index=days[[100,105]], columns=[k+"_"+suffix
        for k in ("equal","manual","rolling","shrunk") for suffix in ("ic","weight_1","weight_2")])
    monkeypatch.setattr(np.testing, "assert_allclose", lambda *a,**kw:None)
    scores, _ = make_scores(panel,ref,cfg,groups)
    panel.loc[days[101],("open","000002")] = np.nan
    changed, _ = make_scores(panel,ref,cfg,groups)
    for k in scores:
        pd.testing.assert_series_equal(scores[k].iloc[0],changed[k].iloc[0])
    assert pd.notna(scores["manual"].iloc[0,0])
    for k in ("manual_matched","industry","size","vol","joint"):
        assert scores[k].iloc[0].isna().sum() == 1


def test_net_ci_paired_on_whole_holding_periods():
    from certalpha.mf_cost_study import paired_net
    a = pd.Series(np.power(1.001,np.arange(126)))
    b = pd.Series(np.power(1.0005,np.arange(126)))
    result = paired_net(a,b)
    assert result["net_periods"] == 25
    for key in ["net_mean_delta","net_ci_low","net_ci_high"]:
        assert result[key] == pytest.approx(1.001**5 - 1.0005**5)
    with pytest.raises(ValueError):
        paired_net(a,b.shift(1))
    with pytest.raises(ValueError):
        paired_net(a[:-1],b[:-1])
