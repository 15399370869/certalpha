import json

import numpy as np
import pytest

from certalpha import comparison_diversity as diversity


def test_canonical_order_sign_and_repeated_terms():
    x = ["momentum", 20, 1]
    y = ["low_vol", 20, -1]
    assert diversity.formula([x,y]) == diversity.formula([y,x])
    assert diversity.formula([x,x]) == diversity.formula([x])
    assert diversity.formula([x]) != diversity.formula([x[:2]+[-1]])
    # Missing observations still matter even when coefficients cancel.
    assert diversity.formula([x,x[:2]+[-1]]) != diversity.formula([y,y[:2]+[1]])


def test_actual_closing_weights_after_blocked_fill_and_fees():
    journal = dict(executions=[dict(date="d1",code="A",side="buy",filled_cny=60),
                               dict(date="d1",code="B",side="buy",filled_cny=0),
                               dict(date="d2",code="A",side="sell",filled_cny=20)],
                   holding_pnl=[dict(date="d1",by_code_cny={}),dict(date="d2",by_code_cny={"A":10})])
    days=[dict(date="d1",cash_cny=39,equity=99),dict(date="d2",cash_cny=58,equity=108)]
    weights=diversity.closing_weights(days,journal,["A","B"])
    np.testing.assert_allclose(weights,[[60/99,0,39/99],[50/108,0,58/108]])
    with pytest.raises(ValueError,match="对账"):
        diversity.closing_weights([days[0],dict(days[1],equity=120)],journal,["A","B"])


def test_maximum_separation_is_order_independent():
    dist={("A","B"):.1,("A","C"):.1,("B","C"):.2}
    for ids in (["A","B","C"],["C","C","B","A"]):
        assert diversity.representatives(ids,dist,.2)==["B","C"]
        assert diversity.representatives(ids,dist,.3)==["A"]
    assert diversity.representatives([],{},.2)==[]


def test_reuse_checks_each_archived_result():
    with pytest.raises(ValueError,match="不一致"):
        diversity.check_summary(dict(net_return=.1),dict(net_return=.11))


def test_changed_evidence_is_refused_before_replay(tmp_path):
    t=tmp_path/"factorial"
    t.mkdir()
    for name, obj in (("protocol",{}),("attempts",{}),("results",dict(protocol_sha256='old',attempts_sha256='old'))):
        (t/(name+".json")).write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="冻结版本"):
        diversity.calculate(tmp_path)

@pytest.mark.parametrize("response,stage", [
    (None,"before_response_archive"),("broken","response_json"),
    ('{"terms":[["bogus",5,1]],"hypothesis":"x"}',"proposal_validation")])
def test_failure_stage_uses_the_saved_boundary(response,stage):
    row=dict(id="example",terms=None,request={},failure_stage="generation",
             failure_reason="无有效生成结果（RuntimeError）")
    if response is not None:
        row["response"]=response
    result=diversity.failed_stage(row)
    assert result["stage"]==stage and result["backtest"]=="not_reached"
    if response is None:
        assert result["root_cause"]=="unknown" and result["response_at_provider"]=="unknown"


def test_pair_metrics_separate_score_intersection_and_own_top_lists():
    import pandas as pd
    dates=pd.to_datetime(["2023-01-03","2023-01-10"])
    x=pd.DataFrame([[5,5,3,10,np.nan],[1,1,1,1,np.nan]],index=dates,columns=list("ABCDE"))
    y=pd.DataFrame([[5,5,3,np.nan,10],[1,2,np.nan,np.nan,np.nan]],index=dates,columns=x.columns)
    def picks(f): return {d.date().isoformat(): r.dropna().sort_values(ascending=False,kind="stable").head(3).index.tolist() for d,r in f.iterrows()}
    v=diversity.pair_signals(x,y,picks(x),picks(y),3)
    assert v["signal_days"]==2 and v["defined_rho_days"]==v["full_top_days"]==1
    assert v["mean_spearman"]==pytest.approx(1) and v["mean_overlap"]==pytest.approx(2/3)
    a,b=v["daily"]
    assert a["common_valid"]==3 and a["common_picks"]==2
    assert b["rho"] is None and b["overlap_fraction"] is None
    with pytest.raises(ValueError,match="不一致"):
        diversity.pair_signals(x,y.iloc[::-1],picks(x),picks(y),3)
