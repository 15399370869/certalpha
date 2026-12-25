import json
from types import SimpleNamespace

import pytest

from certalpha import factor_choices as fc, factor_choice_chat as chat, hypothesis_study as study
from certalpha import hypothesis_report as report, hypothesis_quality as quality


def fixture_slot(topic=0, arm="discovery", reverse=False):
    choices=fc.options(topic,{})["choices"]
    terms=study.ordered([o["terms"] for o in choices.values()],reverse)
    refs={} if arm=="none" else {
        "1":dict(doc="wrong",method=False,direction=False),
        "2":dict(doc="right",method=arm=="discovery",direction=False)}
    return dict(id=f"{topic}-{arm}-{reverse}",topic=topic,arm=arm,reverse=reverse,terms=terms,
                request={"答案":study.ordered(list("甲乙丙丁"),reverse)},correct="D" if reverse else "A",refs=refs)


def row(code,**kw):
    return report.assess(fixture_slot(**kw),dict(code=code,prompt_tokens=100))


def test_multiple_metrics_must_not_be_conflated():
    x=row("A2A2")
    assert x["aligned"] and x["unsupported"] and x["method"] and x["supported"]
    x=row("C0A1")
    assert not x["aligned"] and x["method"] and not x["supported"] and x["bad_method_ref"]
    x=row("X0A2")
    assert not x["aligned"] and x["stage"]=="abstain" and x["supported"]
    x=row("A0B2")
    assert not x["method"] and not x["supported"] and x["bad_method_ref"]
    assert row("A0A2",arm="none")["stage"]=="error"
    assert row("X2A2")["stage"]=="error"
    assert row("A0X0",reverse=True)["terms"]!=row("A0X0")["terms"]


def test_paired_gain_denominator_and_semantic_consistency():
    rows=[]
    for arm in study.ARMS:
        for t in range(4):
            for rev in [True,False]:
                code="X0X0"
                if t==0 and arm=="discovery":
                    code="H0D2" if rev else "A0A2"
                if t==0 and arm=="none":
                    code="A0A0" if not rev else "A0X0"
                if t==1 and arm=="fusion":
                    code=""
                rows.append(row(code,topic=t,arm=arm,reverse=rev))
    stats,changes=report.compare(rows)
    assert stats["discovery"]["stable"]==[0]
    assert stats["fusion"]["total"]==8 and stats["fusion"]["failed"]==2
    assert changes["discovery/none"]["aligned"]==dict(gain=1,loss=0,net=1)
    assert len(changes["discovery/none"]["new_supported"])==1
    with pytest.raises(ValueError):
        report.compare(rows[:-1])
    with pytest.raises(ValueError):
        report.compare(rows+[rows[0]])


def test_spurious_keyword_and_wrong_doc_cannot_support_direction_or_method():
    def label(doc, text):
        return study.labels(1,dict(audit=[dict(doc=doc,id="R1",offsets=[])],
                                   request=dict(reports=[dict(id="R1",text=text)])))["1"]
    phrase="滚动训练集的方式，因子存在动量效应"
    assert label("ht03.txt",phrase)["method"]
    assert not label("ht03.txt",phrase)["direction"]
    assert not label("ht08.txt",phrase)["method"]
    assert not label("ht03.txt","MomentumOptimizer")["method"]


def test_full_joint_hypothesis_checked():
    for terms in ([["low_vol",5,1]], [["low_vol",5,1],["momentum",5,-1]],
                  [["low_vol",5,1],["momentum",10,1]], [["low_vol",5,True],["momentum",5,1]]):
        with pytest.raises(ValueError):
            quality.challenge(1,terms)
    checks=quality.challenge(1,[["low_vol",5,1],["momentum",5,1]])
    assert "纯动量" in checks["test"] and "不支持" in checks["reject"]


def test_draft_has_competing_explanation_without_forwarding_fragments_or_past_returns(monkeypatch):
    s=dict(topic=2,arm="none",request=dict(task="缩量",reports=[{"text":"不许转发原文"}]),**fc.options(2,{}))
    monkeypatch.setattr(chat,"records",lambda: (dict(slots=[s]),dict(attempts=[],net="不许转发收益")))
    local=dict(doc="ht18",slot="discovery-3",ref="R1",note="不许转发方法")
    monkeypatch.setattr(chat,"method_note",lambda *a:local)
    record=chat.freeze("约束生成 成交量收缩",dict(operation="revise",dataSource="csmar",universe="hs300"),[])
    def choose(system,prompt):
        assert "不许转发" not in prompt and "对照" in prompt
        menu=json.loads(prompt)["choices"]
        assert len(menu)==1 and menu[0]["可选窗口"]==[5,10,20,40]
        return '{"名称":"缩量下跌后抛压减弱","窗口":5,"对照对象":"纯反转"}'
    ans=chat.answer(record,SimpleNamespace(chat=choose),SimpleNamespace(require=lambda _:None),lambda:False)
    assert "纯反转" in ans["text"] and "对照方案" in ans["text"] and "替代解释" in ans["text"]
    assert ans["costeer"]["review"]["alternative"]
    assert "不许转发方法" in ans["text"] and ans["costeer"]["method"]==local
    record["menu"]["A"]["机制"]="另一个主题"
    with pytest.raises(ValueError):
        chat.answer(record,SimpleNamespace(chat=choose),SimpleNamespace(require=lambda _:None),lambda:False)


def test_no_unsealed_summary_or_cross_plan_labels():
    assert "校验未通过" in chat.study_summary({})
    assert "未经核对" in chat.review_limit({},"ht_texts/ht08.txt")


def test_semantic_choice_invariant_to_order_and_rejects_wrong_comparator():
    from certalpha import hypothesis_selection as selection
    options=fc.options(0,{})["choices"]
    menu=selection.prompt_choices(0,{k:v for k,v in options.items() if not quality.intent_note(0,v["terms"])})
    selected={"名称":"过度抛售后的修复","窗口":10,"对照对象":"同池等权"}
    assert selection.select(dict(reversed(menu.items())),selected)==selection.select(menu,selected)=="B0"
    assert selection.select(menu,{"放弃":True})=="X0"
    for bad in ({"choice":"A0"},dict(selected,窗口=40),dict(selected,窗口=True),
                dict(selected,对照对象="纯反转"),dict(selected,说明="高收益"),{"放弃":1}):
        with pytest.raises(ValueError):
            selection.select(menu,bad)
