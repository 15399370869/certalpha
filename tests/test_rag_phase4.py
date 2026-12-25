import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import factor_choices as fc, factor_choice_chat as chat, chat_subagents
from certalpha import rag_phase4 as pilot, research_comparison_v1 as rc
from certalpha.costeer_development import validate
from certalpha.rag_phase4_report import adjust, hac
from certalpha.rag_neural import cached_matrix


def slot(i=0):
    return dict(request=dict(task="测试",reports=[dict(id="R1")]),**fc.options(i,{}))


def test_inverse_return_duplicates_removed_but_different_windows_kept():
    previous={"p":[["momentum",10,-1]]}
    menu=fc.options(0,previous)
    assert len(menu["removed"])==1 and len(menu["choices"])==7
    assert any("p" in row["similar"] for row in menu["choices"].values())
    assert fc.identity([["reversal",10,1]])==fc.identity(previous["p"])
    assert fc.identity([["reversal",10,1]])!=fc.identity([["reversal",5,1]])
    with pytest.raises(ValueError):
        fc.describe([["momentum",5,1],["reversal",5,1]])


@pytest.mark.parametrize("code",["", "X1","A2","A00","A9","I1","Ａ0",None])
def test_out_of_contract_codes_rejected(code):
    with pytest.raises(ValueError):
        fc.resolve(slot(),code)


def test_decoding_space_and_abstention():
    s=slot()
    assert pilot.allowed(s,"A")==["0","1"]
    assert pilot.allowed(s,"X")==["0"] and fc.resolve(s,"X0") is None
    s["request"]["reports"]=[]
    assert pilot.allowed(s,"A")==["0"]
    with pytest.raises(ValueError):
        fc.resolve(s,"A1")


@pytest.mark.parametrize("key,value",[("predictions",["高"]),("predictions",[]),
    ("hypothesis","跨股票池稳定有效"),("terms",[["reversal",20,1]]),("refs",["R2"]),("extra",42)])
def test_mismatch_rejected(key,value):
    s=slot()
    result = fc.resolve(s,"A1")
    assert fc.check(s,"A1",json.dumps(result))
    result[key]=value
    with pytest.raises(ValueError):
        fc.check(s,"A1",json.dumps(result))


def test_duplicate_keys_and_changed_mapping():
    s=slot()
    obj=fc.resolve(s,"A1")
    with pytest.raises(ValueError):
        fc.check(s,"A1",'{"refs":[],'+json.dumps(obj)[1:])
    s["choices"]["A"]["expression"]="rank(close)"
    with pytest.raises(ValueError):
        fc.check(s,"A1",json.dumps(obj))


def test_all_executable_drafts_equal_registered_scoring_with_ties_missing_and_membership():
    from certalpha.orchestrator import compile_expression
    rng=np.random.default_rng(203)
    days=pd.bdate_range("2022-01-03",periods=65)
    prices=pd.DataFrame(rng.uniform(10,12,(65,9)),index=days)
    volume=prices*1000
    volume.iloc[-2:,1]=np.nan
    prices[4]=prices[5]
    prices.iloc[6,2]=np.nan
    members=prices.notna()
    members.iloc[-8:,6]=False
    panel=pd.concat(dict(close=prices,volume=volume,high=prices+.3,low=prices-.2,universe_member=members),axis=1)
    market=rc.Market.__new__(rc.Market)
    market.close,market.p,market.member,market.cache=prices,panel,members,{}
    count=0
    for i in range(4):
        for c in slot(i)["choices"].values():
            expr=chat.executable(c["terms"])
            assert validate(expr,"csmar")["ok"]
            score=compile_expression(SimpleNamespace(expression=expr),panel)(panel)
            np.testing.assert_allclose(score,rc.score_for(market,c["terms"]),atol=1e-10,equal_nan=True)
            count+=1
    assert count==32


def test_bh_keeps_registered_budget():
    assert hac([1.]*24) is None and hac([1.,0.]*6) is None
    stats=adjust({"f":dict(daily=[dict(raw=.01,neutral=x) for x in [-.1,.15]*24])},12)
    assert 0<stats["f"]["p"]<1
    assert stats["f"]["q"]==min(1,12*stats["f"]["p"])


def test_cache_incremental_and_fail_closed(tmp_path):
    p=tmp_path/"v.db"
    calls=[]
    def embed(texts):
        calls.append(texts)
        return [[0.,1.] for _ in texts]
    def run(texts,profile="m1"):
        return cached_matrix(p,profile,texts,embed,2)[1]
    assert run(["a","b"])["encoded"]==2
    assert run(["b","a"])["encoded"]==0
    assert run(["a","c"])["reused"]==1 and calls[-1]==["c"]
    with sqlite3.connect(p) as db:
        assert db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]==2
        db.execute("UPDATE embeddings SET value=x'1234'")
    assert run(["a"])["encoded"]==1
    assert run(["a"],"m2")["encoded"]==1
    with pytest.raises(ValueError):
        cached_matrix(p,"m3",["a"],lambda _: [[np.nan,2.]],2)


def test_frozen_round_ignores_unselected_refs_and_forbids_cross_scope(monkeypatch,tmp_path):
    s=dict(slot(),topic=0,arm="none",id="none-1")
    s["request"]["reports"]=[]
    monkeypatch.setattr(chat,"records",lambda: (dict(slots=[s]),dict(attempts=[])))
    turn=dict(operation="revise",dataSource="csmar",universe="hs300")
    text="约束生成 短期反转"
    assert "answer" in chat.freeze(text,dict(turn,operation="explain"),[])
    assert "answer" in chat.freeze(text,dict(turn,universe="zz1000"),[])
    snap=chat_subagents.freeze_materials(tmp_path,None,[],dict(factorTurn=turn,text=text))
    record=snap["record"]
    client=SimpleNamespace(model="stub",chat=lambda *a:'{"choice":"A1"}')
    monkeypatch.setattr(chat_subagents.task_llm,"client",lambda *a,**kw:client)
    def submit():
        return chat_subagents.factor_turn(text,dict(api_key="stub"),lambda:False,turn,record)
    assert "costeer" not in submit()
    client.chat=lambda *a:'{"choice":"A0"}'
    assert "costeer" not in submit()
    legacy={k:v for k,v in record["choiceV4"].items() if k in ("slot","system","plan")}
    assert chat.answer(legacy,client,SimpleNamespace(require=lambda _:None),lambda:False)["costeer"]["accepted"]
    client.chat=lambda *a:'{"名称":"过度抛售后的修复","窗口":5,"对照对象":"同池等权"}'
    answer=submit()
    assert answer["costeer"]["accepted"] and "未启动回测" in answer["text"]
    assert 'proposal_reviews' in record['choiceV4']
    assert answer['text'].index('提案前三问') < answer['text'].index('研究假设 ·')
    prev=dict(role="assistant",childRole="factor-iteration",factorTurn=turn,costeer=answer["costeer"])
    assert "A" not in chat.freeze(text,turn,[prev])["slot"]["choices"]
    with pytest.raises(ValueError):
        chat_subagents.factor_turn(text,{},lambda:False,dict(turn,operation="explain"),record)


@pytest.mark.parametrize("i",range(4))
def test_direct_drafts_are_stricter_than_competing_pilot_hypotheses(i,monkeypatch):
    s=dict(slot(i),topic=i,arm="none",id="none-1")
    s["request"]["reports"]=[]
    plan=dict(slots=[s])
    results=dict(attempts=[])
    monkeypatch.setattr(chat,"records",lambda:(plan,results))
    turn=dict(operation="revise",dataSource="csmar",universe="hs300")
    text="约束生成 "+fc.TOPICS[i][0]
    choices=chat.freeze(text,turn,[])["slot"]["choices"]
    assert set(choices)==set("ABEF" if i==0 else "ABCD")
    assert all(not chat.intent_note(i,c["terms"]) for c in choices.values())
    results["attempts"] = list(choices.values())
    assert "不重复" in chat.freeze(text,turn,[])["answer"]


def test_reverse_lookup_differentiates_retrieval_and_citation():
    audit=[dict(doc="ht_texts/ht08.txt",id="R2")]
    plan=dict(slots=[dict(id=k,topic=1,audit=audit) for k in ("r1","r2")])
    results=dict(attempts=[dict(formula="F01",refs=[]),dict(formula="F02",refs=["R2"])])
    answer=chat.lookup(plan,results,"HT08")
    assert "r1 · F01 · 仅收到" in answer and "r2 · F02 · 已引用" in answer
    assert "本次没有收到" in chat.lookup(plan,results,"ht09")


def test_local_archive_answers_not_reused_as_normal_model_context():
    scope=dict(childRole="factor-iteration",factorTurn=dict(dataSource="csmar",universe="hs300"))
    command=dict(scope,role="user",factorMaterials=dict(record={"choiceV4":{}}))
    result=dict(scope,role="assistant",text="第四期历史结果")
    normal=dict(scope,role="user",text="解释其他因子")
    assert chat_subagents._recent_dialogue([command,result,normal],{"cases":[]},"csmar","hs300")==[normal]


def test_guarded_routing_keeps_access_checks_and_refusal(monkeypatch):
    from certalpha import rag_neural as neural
    search=neural.LocalSearch.__new__(neural.LocalSearch)
    search.index=object()
    checks=[]
    search.check_version=lambda:checks.append("check")
    search._rank=lambda q,k:checks.append("rerank") or [dict(doc="other.txt")]
    packet=dict(retrieved_docs=[],entries=[])
    monkeypatch.setattr(neural,"build_evidence_packet",lambda *a,**kw:packet)
    assert search.guarded_documents("虚构的无关问题")==[]
    packet.update(retrieved_docs=["title.txt"],
                  entries=[dict(heading="股票动量的风险来源",retrieval_confidence="strong")])
    assert search.guarded_documents("股票动量的风险来源")==["title.txt"]
    assert search.guarded_documents("动量")==["title.txt"]
    assert search.guarded_documents("动量与反转的关系")==["title.txt","other.txt"]
    assert checks==["check"]*4+["rerank"]
    with pytest.raises(ValueError):
        search.guarded_documents("动量",as_of="2020-01-01")
