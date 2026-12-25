"""Offline paper -> signal -> proposed extensions. No paid calls or returns."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from certalpha.chat_research_state import restore_sources
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.paper_miner import pdf_dir
from certalpha.research_chat import ChatSession

BASE = "rank(1/pb)"
DERIVED = "rank(1/pb)*rank(-total_mv)"
EXPLORATION = "rank(1/pb)*rank(roe)"
VOL = "rank(-ts_std(close/delay(close,1)-1,20))"


@pytest.fixture
def paper(tmp_path):
    folder = Path(pdf_dir(str(tmp_path)))
    folder.mkdir(parents=True)
    pdf = folder / "example.pdf"
    facts = {
        "variables": ("METHOD_SPECIFICATION", "The signal is book-to-market.", "按账面市值比排序"),
        "sorting": (
            "METHOD_SPECIFICATION",
            "Sort into quintiles after removing the smallest 30% by size.",
            "剔除市值最小30%再分五组",
        ),
        "mechanism": ("ECONOMIC_MECHANISM", "Shell prices may distort valuation.", "壳价值可能干扰估值"),
        "sample": ("DATA_SCOPE", "Chinese equities with monthly returns.", "中国股票月度收益"),
    }
    with pymupdf.open() as doc:
        for _, quote, _ in facts.values():
            doc.new_page().insert_text((72, 72), quote)
        doc.save(pdf)
    path = folder / "example.pages.json"
    store = write_pdf_page_store(pdf, path)
    src = restore_sources(
        [
            dict(
                id="example",
                url="https://example.org/value",
                title="Example",
                pdf_name=pdf.name,
                pdf_sha256=store["pdf_sha256"],
                page_store_name=path.name,
                page_store_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        ],
        str(tmp_path),
    )[0]
    claims = [
        dict(
            claim_id=k,
            claim_type="PAPER_EXPLICIT",
            claim_role=role,
            claim_text=text,
            paper_id=src["paper_id"],
            pdf_sha256=src["pdf_sha256"],
            page_number=n,
            quote=quote,
            quote_offsets=[0, len(quote)],
            section="Methods",
            retrieval_score=1.0,
            human_review_status="PENDING",
            entailment_label="NOT_CHECKED",
        )
        for n, (k, (role, quote, text)) in enumerate(facts.items(), 1)
    ]
    derived = dict(
        layer="derived",
        hypothesis="剔除尾部后，较小股票的价值溢价仍更高",
        change="以剩余市值排序为条件，检验规模与价值的交互效应",
        expression=DERIVED,
        test="比较同池价值和规模单因子以及交互项",
        reject="控制两个主效应后交互项不为正",
        why={
            "field:total_mv": "用剩余规模区分壳风险暴露",
            "direction:negative": "剩余小市值优先",
            "arithmetic:mul": "检验两种暴露同时出现",
        },
    )
    exploration = dict(
        layer="exploration",
        hypothesis="盈利质量能帮助识别价值陷阱",
        change="增加论文以外的盈利能力特征",
        expression=EXPLORATION,
        test="与同池价值和盈利单因子做增量对照",
        reject="加入盈利后增量不为正",
        why={"field:roe": "以资本回报率衡量盈利质量", "arithmetic:mul": "要求低估和盈利同时成立"},
    )
    design = dict(
        anchors={k: k for k in facts},
        signals={"pb": "book-to-market"},
        filters={"total_mv": "smallest 30% by size"},
        adaptation="正市净率倒数近似账面市值比，按原频率形成组合",
        candidates=[derived, exploration],
    )
    contract = dict(
        expression=BASE,
        observable_fields=["pb"],
        data_source="static",
        mechanism="壳价值污染",
        falsifiable_hypothesis="剔除最小市值股票后价值效应增强",
        observable_variable="市净率倒数",
        failure_scenarios="盈利失真",
        validation_scope="月度分组",
        sources=[
            dict(
                url=src["url"],
                title="Example",
                excerpt=claims[0]["quote"],
                evidence_level="论文原文PDF已下载并校验（须核对页码与语境）",
            )
        ],
        knowledge_model=dict(schema="certalpha-knowledge-provenance-v1", claims=claims),
        paper_design=design,
    )
    return src, contract


def chat(tmp_path, src, *items):
    prompts = []

    def reply(system, prompt):
        prompts.append(prompt)
        item = items[min(len(prompts) - 1, len(items) - 1)]
        return json.dumps(item, ensure_ascii=False)

    session = ChatSession(
        SimpleNamespace(chat=reply),
        bridge=SimpleNamespace(skills_prompt=lambda: ""),
        notes_dir=str(tmp_path),
        verbose=False,
        max_turns=5,
    )
    session.history = [dict(role="assistant", content="前文论文讨论价值效应")]
    session.tools.sources = [src]
    session.tools.mine_factor = lambda *a, **k: pytest.fail("no mining")
    return session, prompts


def command(contract):
    return dict(action="reply", text="4. 因子表达式\n`" + contract["expression"] + "`", contract=contract)


def test_chat_renders_three_levels_without_promoting_draft(tmp_path, paper):
    src, c = paper
    s, prompts = chat(tmp_path, src, command(c))
    result = s.send("根据前文论文构造几个不同的因子表达式")
    assert "paper_design" in prompts[0] and "原文方法" in result
    assert "机制推导" in result and "AI 探索" in result and "第 2 页" in result
    assert DERIVED in result and EXPLORATION in result
    assert "资本回报率" in result and "控制两个主效应" in result
    assert "月度收益" in result and "smallest 30%" in result and "经典" in result
    assert "草稿" in result and s._turn_contract_status == "draft" and len(prompts) <= 2


def test_legacy_unstructured_formula_gets_one_repair(tmp_path, paper):
    src, c = paper
    bad = dict(action="reply", text="候选 `" + VOL + "`")
    s, prompts = chat(tmp_path, src, bad, command(c))
    out = s.send("根据前文论文提出几个因子")
    assert "paper_design" in prompts[1] and VOL not in out and DERIVED in out


@pytest.mark.parametrize(
    "damage", ["quote", "paper", "type", "role", "duplicate", "unbound", "forged_field", "filter"]
)
def test_false_direct_evidence_cannot_be_rebranded(tmp_path, paper, damage):
    src, c = paper
    claims = c["knowledge_model"]["claims"]
    if damage == "quote":
        claims[0]["quote"] = "incorrect"
    if damage == "paper":
        claims[-1]["paper_id"] = "pdf:" + "0" * 64
    if damage == "type":
        claims[0]["claim_type"] = "AI_HYPOTHESIS"
    if damage == "role":
        claims[1]["claim_role"] = "EMPIRICAL_RESULT"
    if damage == "duplicate":
        claims.append(claims[0])
    if damage == "unbound":
        c["sources"][0]["url"] = "https://example.org/another"
    if damage == "forged_field":
        c["paper_design"]["signals"]["pb"] = "profitability"
    if damage == "filter":
        c["paper_design"]["filters"] = {"unavailable_field": "size"}
    s, prompts = chat(tmp_path, src, command(c))
    out = s.send("基于前文论文给出因子表达式")
    assert BASE not in out and DERIVED not in out and "未交付" in out and len(prompts) == 2


@pytest.mark.parametrize(
    "issue,expected",
    [
        ("missing", "field:roe"),
        ("drift", "偏离"),
        ("window", "窗口"),
        ("same_order", "等序"),
        ("unavailable", "未挂载"),
        ("repeat", "重复"),
        ("wrong_class", "探索"),
        ("no_test", "反证"),
    ],
)
def test_extensions_are_reviewed_individually(tmp_path, paper, issue, expected):
    src, c = paper
    d, e = c["paper_design"]["candidates"]
    if issue == "missing":
        e["why"].pop("field:roe")
    if issue == "drift":
        e["expression"] = VOL
    if issue == "window":
        e["expression"] = "rank(ts_mean(1/pb,10))"
        d["expression"] = "rank(ts_mean(1/pb,20))"
        d["why"] = e["why"] = {"operator:ts_mean": "跨期平滑估值噪声"}
    if issue == "same_order":
        e["expression"] = "rank(2*(1/pb)+1)"
    if issue == "unavailable":
        e["expression"] = "rank(1/pb)*rank(equity_parent)"
    if issue == "repeat":
        e["expression"] = d["expression"]
    if issue == "wrong_class":
        e["layer"] = "derived"
    if issue == "no_test":
        e["reject"] = ""
    s, prompts = chat(tmp_path, src, command(c))
    out = s.send("依据前文论文提出因子表达式")
    assert expected in prompts[1] and expected in out and len(prompts) == 2
    assert BASE in out and "草稿" in out
    if issue not in ("repeat", "wrong_class"):
        assert e["expression"] not in out


def test_rewrite_can_replace_rejected_candidate(tmp_path, paper):
    src, good = paper
    bad = copy.deepcopy(good)
    bad["paper_design"]["candidates"][0]["expression"] = VOL
    s, prompts = chat(tmp_path, src, command(bad), command(good))
    out = s.send("根据前文的论文，挖掘新的因子")
    assert len(prompts) == 2 and "偏离" in prompts[1] and VOL not in out and DERIVED in out


def test_scope_change_is_a_control_not_novel_formula(tmp_path, paper):
    src, c = paper
    d = c["paper_design"]["candidates"][0]
    d.update(expression=BASE, scope_change="全体合格股对照剔除市值尾部30%的子样本", why={})
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("根据前文论文提出因子表达式")
    assert "条件对照" in out and "不计为新公式" in out and "全体合格股" in out


def test_unrelated_followup_not_forced_into_design(tmp_path, paper):
    src, c = paper
    s, prompts = chat(tmp_path, src, dict(action="reply", text="前文只涉及价值排序。"))
    assert "前文只涉及" in s.send("解释前文论文的含义，不要生成因子")
    assert "paper_design" not in prompts[0] and len(prompts) == 1


@pytest.mark.parametrize(
    "text,expected",
    [
        ("根据论文提出因子表达式，不要生成代码", True),
        ("根据这篇文章设计因子，先不要挖掘", True),
        ("基于 https://arxiv.org/abs/2305.04838 设计可验证的因子", True),
        ("请解释论文中这个因子构造", False),
        ("评价这篇论文提出的因子", False),
        ("说明论文结论，先别提出因子", False),
    ],
)
def test_targeted_route(text, expected):
    from certalpha.paper_candidate_review import requested

    assert requested(text, followup=False, has_paper=True, candidate=False, hypothesis=False) == expected


def test_unknown_inline_formula_must_not_pass_as_gap(tmp_path, paper):
    src, c = paper
    s, prompts = chat(tmp_path, src, dict(action="reply", text="建议的因子为 " + VOL))
    out = s.send("根据前文论文设计一个因子，不要生成代码")
    assert VOL not in out and "未交付" in out and len(prompts) == 2


def test_factor_cannot_manufacture_paper_variables_via_filters(tmp_path, paper):
    src, c = paper
    c["paper_design"]["filters"] = {"roe": "smallest 30% by size"}
    c["paper_design"]["candidates"][1]["layer"] = "derived"
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("根据前文论文提出因子表达式")
    assert "未交付" in out and EXPLORATION not in out


def test_only_control_must_not_become_an_unrelated_formula(tmp_path, paper):
    src, c = paper
    e = c["paper_design"]["candidates"][1]
    e.update(
        expression="rank(ts_std(pb,20))*rank(roe)", why={**e["why"], "operator:ts_std": "比较估值波动率"}
    )
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("根据前文论文提出因子表达式")
    assert e["expression"] not in out and "偏离" in out and DERIVED in out


def test_missing_data_can_be_reported_without_a_dummy_expression(tmp_path, paper):
    src, c = paper
    s, prompts = chat(
        tmp_path, src, dict(action="reply", text="CSMAR 未挂载所需市值字段，无法构造基准。")
    )
    out = s.send("基于前文提出因子假设")
    assert "未挂载" in out and len(prompts) == 1 and "草稿" in out


def test_cannot_execute_while_repairing(tmp_path, paper):
    src, c = paper
    s, _ = chat(
        tmp_path,
        src,
        dict(action="reply", text="候选 `" + VOL + "`"),
        dict(action="gen_strategy_code", name="example", expression=VOL),
    )
    s.tools.gen_strategy_code = lambda *a, **k: pytest.fail("no export")
    assert "阻止" in s.send("基于前文论文提出新因子")


def test_frequency_change_requires_separate_attribution(tmp_path, paper):
    src, c = paper
    c["knowledge_model"]["claims"][-1]["claim_text"] = "论文使用日频收益预测"
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("根据前文论文提出新的因子")
    assert "频率" in out and "未交付" in out and BASE not in out


def test_preserve_draft_when_only_human_review_and_nli_are_pending(tmp_path, paper):
    from certalpha.knowledge_model import expression_node_inventory

    src, c = paper
    km = c["knowledge_model"]
    km["claims"].append(
        dict(
            claim_id="local",
            claim_type="SYSTEM_ADAPTATION",
            claim_role="METHOD_SPECIFICATION",
            claim_text="使用本地可得的市净率构造代理",
            paper_id="",
            pdf_sha256="",
            page_number=None,
            quote="",
            quote_offsets=[],
            section="",
            retrieval_score=0.0,
            human_review_status="PENDING",
            entailment_label="NOT_APPLICABLE",
        )
    )
    km["expression_attributions"] = [
        dict(
            **node,
            claim_type="SYSTEM_ADAPTATION",
            claim_ids=["local"],
            rationale="对可用估值信号作截面比较",
            requires_revalidation=True,
        )
        for node in expression_node_inventory(BASE)
    ]
    s, prompts = chat(tmp_path, src, command(c))
    out = s.send("基于前文论文设计几个因子")
    assert len(prompts) == 1 and "研究草稿" in out and "未进入可申请预筛状态" not in out
    assert "不得进入预筛" in out and s._turn_contract_status == "draft"


def test_unspecified_sort_does_not_invent_original_method(tmp_path, paper):
    src, c = paper
    design = c["paper_design"]
    design["anchors"]["sorting"] = "NOT_STATED"
    design["filters"] = {}
    design.update(
        candidates=[], gaps={"derived": "限制为仅还原一个基准", "exploration": "未要求额外探索"}
    )
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("基于前文论文复现一个因子")
    assert "排序与分组未定位" in out and BASE in out and "未要求额外探索" in out


def test_cannot_hide_new_expression_inside_text(tmp_path, paper):
    src, c = paper
    cmd = command(c)
    cmd["text"] += "\\n替代式 " + VOL
    s, _ = chat(tmp_path, src, cmd)
    out = s.send("根据前文论文提出因子表达式")
    assert VOL not in out and "未交付" in out


def test_missing_why_and_redundancy_do_not_become_creative(tmp_path, paper):
    src, c = paper
    c["paper_design"]["candidates"][1]["expression"] = "rank(1/pb)*rank(rank(roe))"
    s, _ = chat(tmp_path, src, command(c))
    out = s.send("根据前文论文提出新因子")
    assert "冗余" in out and DERIVED in out and "rank(rank(roe))" not in out


def test_inspiration_can_propose_an_expression_without_replication_contract(tmp_path, paper):
    src, _ = paper
    candidate = dict(action="reply", text="经济假设：低价组后续表现不同。\n因子表达式\n\x60rank(close)\x60")
    session, prompts = chat(tmp_path, src, candidate)
    out = session.send("受前文论文启发，提出一个因子表达式，不是原文复现")
    assert "rank(close)" in out and "不足之处" in out
    assert len(prompts) == 1 and session.tools.paper_context_required
    assert "paper_design" not in out and session._turn_contract_status == "draft"


def test_explicit_replication_stays_separate_from_inspiration():
    from certalpha.paper_candidate_review import inspired_request
    assert inspired_request("论文启发提出经济假设和表达式", False)
    assert inspired_request("原文仅作启发，做探索性回测", True)
    assert not inspired_request("请严格复现论文的因子，同时讨论其启发", True)
    assert not inspired_request("只解释讨论的论文，不生成因子", False)
