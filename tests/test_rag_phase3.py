import json

import pytest

from certalpha.rag_trial import ARMS, TASKS, save, fingerprint
from certalpha.rag_trial_report import inspect, read_calls, summary
from certalpha.rag_neural import LocalSearch, rank_pool
from certalpha.rag_trial_diagnostic import unwrap
from certalpha.rag_trial_links import formula_id, mechanism, neighbors
from certalpha.rag_neural import preserve_baseline
from scripts.evaluate_rag_phase3 import grades, BLIND


def response(terms=None, predictions=None, refs=None):
    return dict(terms=terms if terms is not None else [["reversal", 10, 1]], hypothesis="假设",
                predictions=predictions if predictions is not None else ["低"],
                falsifier="样本外反向", refs=refs if refs is not None else ["R1"])


def parse(obj):
    slot = dict(arm="fusion", request={"reports":[dict(id="R1")]})
    return inspect(slot,dict(id="fusion-1",usage={"total_tokens":400},stage="response",
                             response=obj if isinstance(obj,str) else json.dumps(obj)))


def test_formula_validity_and_explanation_are_independent():
    assert parse(response())["contract"]
    bad = parse(response(predictions=["高"], refs=["R2"]))
    assert bad["stage"]=="eligible" and not bad["contract"]
    assert bad["invalid_refs"]==["R2"] and not bad["direction_ok"]
    assert parse(response([["momentum",20,1]], ["高"]))["contract"]
    assert parse(response([["range_contraction",10,-1]], ["高"]))["contract"]
    assert parse(response(refs="R1"))["contract"] is False


@pytest.mark.parametrize("terms", [[],[["future",10,1]], [["low_vol",True,1]],
                                  [["reversal",10,1],["reversal",10,-1]], [["momentum",2,1]]])
def test_bad_formula(terms):
    assert parse(response(terms))["stage"]=="formula"


def test_invalid_json_never_repaired_and_failures_count():
    assert parse('{"terms":[],"terms":[]}')["stage"]=="json"
    rows = [dict(parse("not JSON"),arm=arm) for arm in ARMS for _ in TASKS]
    assert summary(rows,{},.2)["none"]["tokens_per_distinct"] is None
    rows[0] = dict(parse(response()),arm="none",formula="F01")
    out = summary(rows,{},.2)["none"]
    assert out["tokens_per_distinct"]==1600 and out["distinct"]==1 and out["attempts"]==4
    with pytest.raises(ValueError):
        summary(rows[1:],{},.2)


def test_pinned_calls_reject_missing_and_modified(tmp_path,monkeypatch):
    from certalpha import rag_trial_report as study
    slot=dict(id="none-1",arm="none",request=dict(reports=[]))
    plan=dict(model="q",slots=[slot])
    monkeypatch.setattr(study,"design",lambda:plan)
    save(tmp_path/"plan.json",plan)
    calls=tmp_path/"calls"
    calls.mkdir()
    save(calls/"none-1.reserved",dict(plan=fingerprint(plan),slot=fingerprint(slot)))
    save(calls/"none-1.json",dict(id="none-1",model="q",stage="response",usage=dict(total_tokens=50),
                                  response=json.dumps(response(refs=[]))))
    save(tmp_path/"calls_seal.json",{p.name:study.rc.digest(p) for p in calls.iterdir()})
    assert read_calls(tmp_path)[1][0]["contract"]
    with pytest.raises(FileExistsError):
        save(calls/"none-1.json",{})
    (calls/"none-1.json").write_text("{}",encoding="utf8")
    with pytest.raises(ValueError):
        read_calls(tmp_path)


def test_local_reranking_does_not_bypass_restrictions():
    obj = LocalSearch.__new__(LocalSearch)
    with pytest.raises(ValueError):
        obj.search("成交量",as_of="2020-01-01")
    with pytest.raises(ValueError):
        obj.search("指标:RankIC")
    rows = [dict(doc=d,lexical_rank=i or None) for i,d in enumerate((
        "unrelated", "ht_kb/ht09.md", "ht_digests/ht09_digest.txt","ht_kb/ht10.md"))]
    hits = rank_pool(rows,[-.1,.3,.4,.2],4)
    assert [h["doc"] for h in hits]==[rows[2]["doc"],rows[3]["doc"]]
    with pytest.raises(ValueError):
        rank_pool(rows,[1,2],4)


def test_blind_review_requires_all_labels_and_unchanged_questions():
    q = BLIND[0]
    entry = dict(query=q,text="段落",id="x",grade=None)
    labels = dict(items=[entry],reviewer="fixture")
    mapping = dict(keys=dict(x=dict(digest=fingerprint([q,"段落"]),ranks=dict(neural=1))))
    assert grades(labels,mapping)["complete"]==0
    entry["grade"] = 2
    scored = grades(labels,mapping)["scores"]
    assert scored["neural"]["ndcg4"]==1 and scored["fusion"]["ndcg4"]==0
    entry["text"] = "替换"
    with pytest.raises(ValueError):
        grades(labels,mapping)


def test_shadow_diagnostic_removes_only_one_complete_wrapper():
    body = json.dumps(response())
    wrapper = chr(96)*3
    raw = wrapper+"json\n"+body+"\n"+wrapper
    assert parse(raw)["stage"]=="json"
    assert unwrap(raw)==body
    for value in (raw+" text",raw+raw,raw[:-2],body):
        assert unwrap(value)==value
    assert parse(unwrap(wrapper+"json\n"+body[:-1]+"\n"+wrapper))["stage"]=="json"


def test_family_and_exact_identity_are_separate():
    a=(("low_vol",5,1,1),)
    b=(("low_vol",10,1,1),)
    assert mechanism(a)==mechanism(b) and formula_id(a)!=formula_id(b)
    assert mechanism(a)!=mechanism((("low_vol",5,-1,1),))
    edge=dict(source="q",relation="cited",target="r")
    graph=dict(nodes={"q":{},"r":{},"x":{}},edges=[edge])
    assert neighbors(graph,"r")==neighbors(graph,"q")


def test_guarded_replay_keeps_refusal_and_top_source():
    assert preserve_baseline([],["irrelevant"],4)==[]
    assert preserve_baseline(["ht_kb/ht09.md","other"],["ht_digests/ht09_digest.txt","new"],3)==[
        "ht_kb/ht09.md","new","other"]
