import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
from test_rd_research_upgrade import IncrementTests, run_record
from certalpha.incremental_evaluation import evaluate_increment, evaluate_ablation
from certalpha.experiment_protocol import update_best
from certalpha.research_feedback import ResearchFeedback
from certalpha.llm_evolve import LLMEvolutionSearch


def fixture():
    t=IncrementTests();t.setUp();return t.frame,t.protocol


def test_revision_never_promoted():
    state={}; assert not update_best(run_record(9,status="needs_revision"),state)
    assert state["research_candidates"]["r1"]["status"]=="needs_revision"


def test_metric_basis_never_mixed():
    state={}; assert update_best(run_record(.1),state)
    other=run_record();other["result"]["metrics"]={"rankic":.05}
    assert update_best(other,state);assert len(state["best_by_protocol"])==2


def test_schema_alias_and_authority():
    f=ResearchFeedback("x",partition="implementation",failure_stage="parse",observed_metrics={"icir":99},
        baseline_id="b",delta_metrics={"icir":4},suggested_next_action="repair",research_hypothesis="h")
    out=f.prompt_record();assert out["observed_metrics"]=={} and out["delta_metrics"]=={}
    assert out["suggestion_authority"]=="advisory_only" and out["failure_stage"]=="parse"
    with pytest.raises(ValueError): ResearchFeedback("x",metrics={"ic":1},observed_metrics={"ic":2})


def test_windows_and_ablation_common_sample():
    f,p=fixture();f["extra"]=np.random.default_rng(2).normal(size=len(f));f.loc[0,"extra"]=np.nan
    r=evaluate_ablation(f,["base"],["candidate","extra"],p)
    assert r["common_rows"]==749
    assert r["full_vs_baseline"]["delta_metrics"]["rankic"]>.7
    assert len(r["full_vs_baseline"]["window_stability"])==3
    assert r["leave_one_out"]["candidate"]["n_train"]==r["leave_one_out"]["extra"]["n_train"]
    assert r["full_vs_baseline"]["execution_comparison"]["status"]=="not_evaluated"


def test_native_execution_adapter_same_options_and_drawdown():
    f,p=fixture();panel=pd.DataFrame(index=pd.bdate_range(p["valid_start"],p["valid_end"]))
    calls=[]
    def runner(scores,panel,**options):
        calls.append((scores,options))
        return {"status":"COMPUTED","protocol_hash":"same","summary":{"net_return":.1*len(calls),"turnover":len(calls)},
          "trade_journal":{"complete":True,"initial_cash_cents":100,"daily":[{"equity_cents":120},{"equity_cents":90}]}}
    with patch("certalpha.portfolio_execution.run_portfolio_execution",side_effect=runner):
        result=evaluate_increment(f,["base"],"candidate",p,execution_panel=panel,execution_options={"corporate_actions":[]})
    assert calls[0][1]==calls[1][1]
    assert calls[0][0].index.equals(calls[1][0].index)
    ex=result["execution_comparison"]
    assert ex["delta_metrics"]["net_return"]==pytest.approx(.1)
    assert ex["metrics"]["baseline"]["max_drawdown"]==pytest.approx(.25)


def test_arity_diagnostic_and_original_hypothesis(tmp_path):
    class Client:
        def chat(self,s,u):
            assert "original hypothesis" in u
            return "Final Alpha: ts_mean(close)"
    idx=pd.bdate_range("2020-01-01",periods=50);f=pd.DataFrame({"a":np.arange(50)},index=idx)
    obj=LLMEvolutionSearch(Client(),f,f,idx[25],idx[40],[],workdir=str(tmp_path),research_hypothesis="original hypothesis")
    result=obj._evolve_one("close","close",0)
    assert result.failure_type=="arguments" and result.error_location["operator"]=="ts_mean"


def test_invalid_seed_excluded(tmp_path):
    idx=pd.bdate_range("2020-01-01",periods=50);f=pd.DataFrame({"a":np.arange(50)},index=idx)
    obj=LLMEvolutionSearch(None,f,f,idx[25],idx[40],[{"expression":"close"}],workdir=str(tmp_path))
    with patch.object(obj,"_icir",return_value=float("nan")),patch("certalpha.trial_ledger.increment",return_value=1),patch("certalpha.trial_ledger.append_observation") as obs:
        assert obj.run()==[];obs.assert_not_called()
    assert "statistical_insufficiency" in (tmp_path/"attempts.jsonl").read_text()


def test_real_execution_integration():
    from test_portfolio_execution_layer import _panel
    _, panel = _panel(n_days=75, n_stocks=10)
    f,p=fixture()
    dates=panel.index
    f["date"]=np.repeat(dates,10)
    f["label_end"]=f.date+pd.Timedelta(days=1)
    f["instrument"]=list(panel["close"].columns)*75
    p.update(train_start=str(dates[0]),train_end=str(dates[39]),valid_start=str(dates[40]),
             valid_end=str(dates[-1]+pd.Timedelta(days=2)),holdout_start="2023-01-01")
    out=evaluate_increment(f,["base"],"candidate",p,execution_panel=panel.loc[dates[40]:],
                           execution_options={"corporate_actions":[]})
    execution=out["execution_comparison"]
    assert execution["status"]=="computed"
    assert {"net_return","max_drawdown","turnover"}<=set(execution["delta_metrics"])
    for arm in execution["arms"].values():
        assert arm["trade_journal"]["complete"] and arm["summary"]["commission"]>=0
