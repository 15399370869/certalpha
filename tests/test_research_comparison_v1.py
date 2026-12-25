from types import SimpleNamespace
from pathlib import Path
from threading import RLock
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from certalpha import research_comparison_v1 as rc
from certalpha import chat_experiment_evidence as ce
from certalpha import joint_development as joint


def test_2x2_information_boundaries():
    docs=[dict(id="ht",date="2018-01-02",title="title",summary="note",private_key="never")]
    fail=dict(id="both-1",status="failed",failure_reason="inner gate",failure_stage="2022",terms=[],
              comparison_2023="never")
    good={**fail,"id":"both-2","status":"dev_pass"}
    for arm,(r,f) in rc.ARMS.items():
        q=rc.context(arm,3,docs,[fail,good])
        assert bool(q["reports"])==r and bool(q["failures"])==f
        assert "never" not in str(q) and "both-2" not in str(q)


def test_factorial_effects_and_missing_attempt():
    assert rc.effects(dict(zip(rc.ARMS,[0,2,3,7])))==dict(rag=3.,feedback=4.,interaction=2)
    assert rc.effects(dict(zip(rc.ARMS,[0,None,3,7]))) is None


def test_source_cutoff_precedes_market_data_and_is_backed_by_report_text():
    docs=rc.sources()
    assert len(docs)==2 and all(x["date"]<rc.PROTOCOL["rag_cutoff"] for x in docs)
    assert all(len(x["source_sha256"])==64 for x in docs)


@pytest.mark.parametrize("terms",[[["future",5,1]],[["momentum",True,1]],[["momentum",5,0]],[]])
def test_grammar_rejects_invalid_formulas(terms):
    with pytest.raises(ValueError):rc.valid(dict(hypothesis="h",terms=terms))


def test_joint_grids_share_budget_and_anchor_and_form_cross():
    assert all(len(v)==len(set(v))==4 and (0,"equal") in v for v in joint.GRIDS.values())
    assert all(m=="equal" for _,m in joint.GRIDS["factor_only"])
    assert all(i==0 for i,_ in joint.GRIDS["model_only"])
    assert joint.GRIDS["joint"]==[(0,"equal"),(0,"ridge100"),(1,"equal"),(1,"ridge100")]


def test_labels_mature_before_cut_and_validation_prices_cannot_alter_them():
    days=pd.bdate_range("2021-12-01", periods=45)
    p=pd.DataFrame({"A":np.arange(len(days))+50.},index=days);member=p.notna()
    a=joint.train_labels(p,member)
    p.loc["2022"]*=99
    pd.testing.assert_frame_equal(a,joint.train_labels(p,member))
    assert a.iloc[-6:].isna().all().all() and a.iloc[:-6].notna().all().all()


def test_evidence_routes_and_fail_closed(tmp_path):
    assert "2/30" in ce.answer("这轮 AI 比模板好吗？")
    assert "原始判定摘录" in ce.answer("为什么 f_20260901_001 被淘汰？")
    assert "请指定" in ce.answer("为什么这个因子被淘汰？")
    assert "请指定" in ce.answer("为什么这个因子被淘汰？",[{"role":"assistant","text":"例如 `f_20260901_001`"}])
    assert "0.0091" in ce.answer("为什么这个因子被淘汰？",[{"role":"assistant","text":"实验 `d3_agent_real`，候选 `f_20260901_001`。"}])
    assert "事后" in ce.answer("截至2020年 AI 比模板好吗？")
    assert "不可用" in ce.answer("这轮 AI 比模板好吗？",public=tmp_path)
    assert ce.answer("帮我解释换手率") is None


@pytest.mark.parametrize("field,val",[("pit_as_of","2020-01-01"),("attachments",["note"]),("strategy_task",{"task":1})])
def test_context_bypass_disabled(field,val):
    assert not ce.handle_turn(None,{field:val},"这轮 AI 比模板好吗？","",0)


def test_manager_reaches_evidence_without_provider(tmp_path,monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,"CHAT_SESSIONS_FILE",tmp_path/"sessions.json")
    mgr=ws.ChatManager()
    sid,err=mgr.start_turn("这轮 AI 比模板好吗？",llm={})
    assert not err
    reply=mgr.sessions[sid]["messages"][-1]
    assert reply["model"]=="实验档案" and "逐候选明细" in reply["text"]


def test_all_features_are_prefix_invariant_with_historical_membership():
    dates=pd.bdate_range("2020-01-01",periods=90)
    rand=np.random.default_rng(2)
    close=pd.DataFrame(100+rand.normal(size=(90,3)).cumsum(axis=0),index=dates,columns=list("ABC"))
    vol=pd.DataFrame(rand.uniform(10,100,size=(90,3)),index=dates,columns=list("ABC"))
    mask=close.notna();mask.iloc[:46,0]=False
    data=pd.concat(dict(close=close,high=close+2,low=close-1,volume=vol),axis=1)
    def mk(data,mask):
        m=rc.Market.__new__(rc.Market);m.p=data;m.close=data["close"];m.member=mask;m.cache={}
        return m
    m=mk(data,mask);truncated=mk(data.iloc[:65],mask.iloc[:65])
    for f in rc.ATOMS:
        s=m.feature(f,10)
        pd.testing.assert_frame_equal(s.iloc[:65],truncated.feature(f,10))
        assert s.iloc[:46,0].isna().all()


def test_prior_four_arm_context_is_not_mislabeled_as_template_experiment():
    r=ce.answer("这轮 AI 比模板好吗？",[{"role":"assistant","text":"实验 research_comparison_v1"}])
    assert "没有规则模板对照" in r
