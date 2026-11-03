# -*- coding: utf-8 -*-
"""hypothesis_gate_tests — 文献假设证据闸门回归测试 (复审§一~§八, 2026-10-10)。

独立脚本, 不接入 tests/test_inventory.json。用 .venv 直跑:
  .venv/Scripts/python.exe scripts/hypothesis_gate_tests.py

覆盖:
  A  evidence_units: quote 连续定位 (strict/空白折叠/失败/篡改)
  B  闸门 H1-H10 逐项 (含反方审稿降级) → evidence_status / tier
  C  池上下文 H11/H12 + T4/T5 解锁语义 + NO_HYPOTHESIS
  D  paper_miner 集成: prompt v2 解析 / NO_HYPOTHESIS 分流 / 证据单元构建 /
     闸门回写 + hypothesis_registry 登记 / 引文编造被 H2 拒 / 审稿异常 fail-closed
  E  §九 臂分派层 (theory_seed_arms 两池预算 / leak / 字段族标签)
  F  §九 搜索侧接线 (factor_search.theory_policy): 臂标签确定性推导 / mine 池
     fail-closed 准入 / 跨池泄漏运行时拦截 (PoolLeakError) / bandit 理论先验
     (缺省全零 → 与接线前逐位一致)
  G  §七 [论文事实]/[模型推断] 标签边界的确定性复核 (label_integrity_check:
     paper_fact 可核数字必须在原文中找到, 否则 LABEL_INTEGRITY 降级; 零 LLM)
  H  §六 KB 检索面来源分级 (source_tier_of/tier_label/digest 标注; 自产不入 S 表,
     网页声明 S4, 路径出处 S3, 未声明 fail-closed S4; 与"证据级"轴分离)
输出: [OK]/[FAIL] 行 + 末行 JSON footer {passed,total,status}。
"""
import hashlib
import json
import os
import sys
# 统一 UTF-8 输出 (审计2026-10-11 P1): Windows GBK 环境直跑不得因治理符号崩溃
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


from certalpha.evidence_units import (EvidenceUnit, make_evidence_unit,  # noqa: E402
                                      sha256_text, verify_quote, from_dict)
from certalpha.hypothesis_evidence_gate import (ef_to_card,  # noqa: E402
                                                evaluate_hypothesis)

TEXT = ("We find that abnormal trading volume predicts significant return "
        "drift over the next five days in US large-cap equities during "
        "2000-2020, robust to size and momentum controls.")
PID = "https://arxiv.org/abs/2403.06779"
QUOTE = "abnormal trading volume predicts significant return drift over the next five days"


def mk_unit(**over):
    # 夹具带齐裁定第 2 项清单 (原文SHA/市场/频率/样本期/股票池/局限),
    # 否则引用验证按设计降级 → 不得再断言 VERIFIED
    base = dict(paper_id=PID, quote=QUOTE, title="AV paper", url=PID,
                source_tier="S3", page=3, section="Empirical Results",
                market="US equities", frequency="daily",
                sample_period="2000-2020", population="CRSP common stocks",
                limitations=["仅美国市场检验"],
                paper_sha256=hashlib.sha256(b"fixture-pdf").hexdigest(),
                claim_type="empirical_finding", evidence_strength="direct")
    base.update(over)
    u, reason = make_evidence_unit(TEXT, **base)
    return u, reason


def good_card():
    return {
        "decision": "PROPOSE",
        "hypothesis_id": "HYP-AV001",
        "expression": "rank(close/delay(close,20)-1)",
        "economic_mechanism": {"mechanism_type": "underreaction",
                               "mechanism_statement": "注意力不足导致信息未当日吸收",
                               "alternative_explanations": ["流动性补偿", "小盘暴露"]},
        "field_mapping": [{"paper_variable": "price change",
                           "project_field": "close",
                           "transformation": "close/delay(close,20)-1",
                           "availability": "t收盘可得"}],
        "expected_sign": "positive",
        "falsification": {"primary_prediction": "高分组未来5日收益高于低分组",
                          "must_fail_if": ["控制动量后条件RankIC≈0",
                                           "去除涨跌停样本后符号反转"]},
        "risk_and_scope": {"market_transfer_risk": "high",
                           "known_confounds": ["size", "industry"]},
    }


def expect(name, rep, status, tier=None, failed_has=None):
    ok = rep["evidence_status"] == status
    if tier is not None:
        ok = ok and rep["theory_tier"] == tier
    if failed_has:
        ok = ok and all(f in rep["failed"] for f in failed_has)
    check(name, ok, f"status={rep['evidence_status']} tier={rep['theory_tier']} "
                    f"failed={rep['failed']}")


print("== A. evidence_units: quote 连续定位 ==")
u1, r1 = mk_unit()
ok1, w1 = verify_quote(u1, TEXT)
check("A1 strict 定位 + 复核通过", r1 == "" and u1.quote_verify == "strict"
      and ok1 and TEXT[u1.char_start:u1.char_end] == QUOTE)

TEXT_NL = TEXT.replace("return drift", "return\ndrift")
u2, r2 = make_evidence_unit(TEXT_NL, paper_id=PID, quote=QUOTE, url=PID,
                            page=1, market="US", frequency="daily")
ok2, w2 = verify_quote(u2, TEXT_NL)
check("A2 换行差异走空白折叠且切片仍连续", r2 == "" and u2.quote_verify
      == "whitespace_normalized" and ok2)

u3, r3 = make_evidence_unit(TEXT, paper_id=PID, quote="这句在原文里根本不存在的编造引文",
                            url=PID, page=1)
check("A3 编造 quote 拒绝", r3 != "" and u3.quote_verify.startswith("FAILED"))

u4, r4 = make_evidence_unit(TEXT, paper_id=PID, quote="short", url=PID, page=1)
check("A4 过短 quote 拒绝", r4 != "")

ok5, w5 = verify_quote(u1, TEXT + " extra tampered")
check("A5a 文本被换 (sha 不匹配) 复核拒绝", not ok5 and "sha256" in w5)
u6, _ = mk_unit()
u6.char_start = u6.char_start + 1
ok6, w6 = verify_quote(u6, TEXT)
check("A5b 偏移被篡改复核拒绝", not ok6)

print("== B. 闸门 H1-H10 (全通过基线 + 逐项破坏) ==")
u, _ = mk_unit()
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT})
expect("B0 引文通过但公式未复核 → EXPLORATORY + T2", rep, "EXPLORATORY_IDEA_ONLY", "T2")
check("B0b 池未跑 → pool NOT_RUN 且 mine_eligible=False",
      rep["pool_status"] == "NOT_RUN" and not rep["mine_eligible"])
check("B0c machine_verified (fulltext+strict)", rep["citation_status"] == "machine_verified")

c = good_card(); c["decision"] = "REJECT_ME"  # 非法 decision → 按 PROPOSE 处理?
u_ok, _ = mk_unit()
u_nourl, _ = mk_unit()
u_nourl.url = ""
rep = evaluate_hypothesis(good_card(), [u_nourl], texts={PID: TEXT})
check("B1 缺 url → H1 拒", "H1" in rep["failed"] and
      rep["evidence_status"] == "EXPLORATORY_IDEA_ONLY",
      f"failed={rep['failed']}")

u_bad, _ = mk_unit()
u_bad.char_start = 0
u_bad.char_end = 30
rep = evaluate_hypothesis(good_card(), [u_bad], texts={PID: TEXT})
check("B2 quote 区间与原文不符 → H2 拒", "H2" in rep["failed"],
      f"failed={rep['failed']}")

u_loc, _ = mk_unit()
u_loc.page = None
u_loc.char_start = -1
u_loc.char_end = -1
rep = evaluate_hypothesis(good_card(), [u_loc], texts={PID: TEXT})
check("B3 无页码无字符定位 → H3 拒", "H3" in rep["failed"])

u_ind, _ = mk_unit(evidence_strength="indirect")
rep = evaluate_hypothesis(good_card(), [u_ind], texts={PID: TEXT})
check("B4a 单条独立 indirect 不够 → H4 拒", "H4" in rep["failed"])
u_i1, _ = mk_unit(evidence_strength="indirect")
u_i2, _ = mk_unit(evidence_strength="indirect",
                  paper_id="https://arxiv.org/abs/2405.00002",
                  quote="drift over the next five days", page=7)
rep = evaluate_hypothesis(good_card(), [u_i1, u_i2],
                          texts={PID: TEXT,
                                 "https://arxiv.org/abs/2405.00002": TEXT})
check("B4b 两条不同 paper 的 indirect → H4 过", "H4" not in rep["failed"],
      f"failed={rep['failed']}")

c = good_card()
c["field_mapping"] = []
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B5a 无字段映射 → H5 拒", "H5" in rep["failed"])
c = good_card()
c["expression"] = "rank(evil(close))"
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B5b 白名单外函数 → H5 拒", "H5" in rep["failed"],
      f"failed={rep['failed']}")
c = good_card()
c["expression"] = "rank(close/delay(close,-5))"   # 负滞后
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B5c 负滞后 → H5/H6 拒", "H5" in rep["failed"] or "H6" in rep["failed"],
      f"failed={rep['failed']}")

c = good_card()
c["field_mapping"][0]["availability"] = "t+1 日才可得"
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B6 availability 含未来禁词 → H6 拒", "H6" in rep["failed"],
      f"failed={rep['failed']}")

c = good_card(); c["expected_sign"] = ""
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B7 缺 expected_sign → H7 拒", "H7" in rep["failed"])

c = good_card()
c["falsification"]["must_fail_if"] = ["只有一条反证"]
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B8 反证仅1条 → H8 拒", "H8" in rep["failed"])

c = good_card(); c["risk_and_scope"]["market_transfer_risk"] = ""
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B9 缺迁移风险 → H9 拒", "H9" in rep["failed"])

u_rev, _ = mk_unit(claim_type="review_secondhand")
rep = evaluate_hypothesis(good_card(), [u_rev], texts={PID: TEXT})
check("B10a direct 挂二手转述 → H10 拒", "H10" in rep["failed"],
      f"failed={rep['failed']}")
u_s5, _ = mk_unit(source_tier="S5")
rep = evaluate_hypothesis(good_card(), [u_s5], texts={PID: TEXT})
check("B10b S5 来源禁入 → H10 拒", "H10" in rep["failed"])

c = good_card(); c["adversarial_review"] = "downgrade"
rep = evaluate_hypothesis(c, [u], texts={PID: TEXT})
check("B11 反方审稿 downgrade → 强制 EXPLORATORY + T2 封顶",
      rep["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
      and rep["theory_tier"] == "T2" and "ADVERSARIAL_REVIEW" in rep["failed"],
      f"tier={rep['theory_tier']} failed={rep['failed']}")

print("== C. 池上下文 H11/H12 + T4/T5 + NO_HYPOTHESIS ==")
from certalpha.factor_search.static_checks import static_check  # noqa: E402
canon = static_check("rank(close/delay(close,20)-1)")["canonical_hash"]
pool_ok = {"existing_canonical_hashes": ["other_hash"], "max_abs_corr": 0.9,
           "pairwise": [{"with": "F000159", "abs_corr": 0.62}]}
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pool_ctx=pool_ok)
check("C1 池全过但语义待复核 → mine_eligible=False",
      rep["pool_status"] == "PASS" and rep["mine_eligible"] is False,
      f"pool={rep['pool_status']} eligible={rep['mine_eligible']}")

pool_dup = dict(pool_ok, existing_canonical_hashes=[canon])
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pool_ctx=pool_dup)
check("C2 canonical 重复 → H11 拒 + mine_eligible=False",
      "H11" in rep["failed"] and rep["pool_status"] == "FAIL"
      and not rep["mine_eligible"])

pool_corr = dict(pool_ok, pairwise=[{"with": "F000178", "abs_corr": 0.97}])
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pool_ctx=pool_corr)
check("C3 相关性 0.97>0.9 → H12 拒", "H12" in rep["failed"]
      and rep["pool_status"] == "FAIL")

pool_half = {"existing_canonical_hashes": [], "max_abs_corr": 0.9}
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pool_ctx=pool_half)
check("C4 池声明但缺 pairwise 预计算值 → H12 fail-closed",
      "H12" in rep["failed"] and rep["pool_status"] == "FAIL",
      f"failed={rep['failed']}")

pipe4 = {"select_robust": True, "outer_robust": True, "neg_control_pass": True}
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pipeline_ctx=pipe4)
check("C5a 流水线结果不能替代语义复核 → T2", rep["theory_tier"] == "T2",
      f"tier={rep['theory_tier']}")
pipe5 = dict(pipe4, cost_pass=True, capacity_pass=True, incremental_pass=True)
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT}, pipeline_ctx=pipe5)
check("C5b 成本/容量/增量不能替代语义复核 → T2", rep["theory_tier"] == "T2",
      f"tier={rep['theory_tier']}")
rep = evaluate_hypothesis(good_card(), [u], texts={PID: TEXT})
check("C5c 缺语义复核 → T2",
      rep["theory_tier"] == "T2")

nh = {"decision": "NO_HYPOTHESIS", "reason": "缺少直接原文证据"}
rep = evaluate_hypothesis(nh, [], texts={})
check("C6 NO_HYPOTHESIS → 合法拒绝且不可入池",
      rep["evidence_status"] == "NO_HYPOTHESIS" and not rep["mine_eligible"]
      and rep["theory_tier"] is None)

rep = evaluate_hypothesis({"decision": "PROPOSE", "expression": "",
                           "falsification": {"must_fail_if": []}}, [],
                          texts={})
check("C7 零证据 + 空表达式 → T0", rep["theory_tier"] == "T0",
      f"tier={rep['theory_tier']} failed={rep['failed']}")


def mk_unit_urlless():
    u, _ = mk_unit()
    u.url = ""
    return u, ""


print("== D. paper_miner 集成 ==")
import certalpha.paper_miner as pm  # noqa: E402

DOC_TEXT = ("Abstract: This paper studies " + TEXT +
            " The strategy uses only daily OHLCV fields.")
doc = pm.DocMeta(title="AV study", source="arxiv",
                 source_url=PID, published="2024-03-11",
                 abstract="abnormal volume and drift", fulltext=DOC_TEXT,
                 pdf_name="av_study.pdf")   # 裁定第2项: 原文文件 SHA 需原件在场

PROPOSE_LINE = json.dumps({
    "decision": "PROPOSE", "hypothesis": "异常成交量后收益漂移",
    "hypothesis_id": "HYP-AV1",
    "economic_mechanism": {"mechanism_type": "information_diffusion",
                           "mechanism_statement": "注意力不足导致信息未当日吸收",
                           "causal_chain": ["异常量", "有限注意", "价格未充分计入", "未来5日正向"],
                           "alternative_explanations": ["流动性补偿"]},
    "quote": QUOTE,
    "quote_context": {"page": 3, "section": "Empirical Results"},
    "claim_type": "empirical_finding", "evidence_strength": "direct",
    "evidence_scope": {"market": "US equities", "frequency": "daily",
                       "sample_period": "2000-2020",
                       "population": "US common stocks",
                       "limitations": ["未覆盖中国涨跌停"]},
    "field_mapping": [{"paper_variable": "price change", "project_field": "close",
                       "transformation": "close/delay(close,20)-1",
                       "availability": "t收盘可得"}],
    "factor_spec": {"expression": "rank(close/delay(close,20)-1)",
                    "expected_sign": "positive", "holding_horizon": "5 trading days"},
    "falsification": {"primary_prediction": "高分组5日收益>低分组",
                      "must_fail_if": ["控动量后IC≈0", "去涨跌停后翻号"]},
    "risk_and_scope": {"market_transfer_risk": "high", "known_confounds": ["size"]},
    "labels": {"paper_fact": "US大样本发现量价漂移",
               "model_inference": "以 close/delay(close,20) 作代理",
               "transfer_risk": "未验证A股制度"},
}, ensure_ascii=False)
NH_LINE = json.dumps({"decision": "NO_HYPOTHESIS",
                      "reason": "缺少直接原文证据"}, ensure_ascii=False)


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, system, user):
        self.calls += 1
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r


fake = FakeLLM(PROPOSE_LINE + "\n" + NH_LINE)
factors = pm._extract_via_llm(DOC_TEXT, doc, fake)
check("D1a v2 解析: NO_HYPOTHESIS 分流 + PROPOSE 1 条", len(factors) == 1,
      f"n={len(factors)}")
f = factors[0]
check("D1b 卡字段齐全 (market/falsification/sign/mapping)",
      f.decision == "PROPOSE" and f.market == "US equities"
      and f.frequency == "daily" and len(f.must_fail_if) == 2
      and f.expected_sign == "positive" and len(f.field_mapping) == 1
      and f.quote_page == 3 and f.validation_error == "",
      f"err={f.validation_error}")
check("D1c 旧格式行仍可解析 (兼容)",
      pm._extract_via_llm('ignored', doc, FakeLLM(
          '{"hypothesis": "x", "expression": "rank(close)", '
          '"economic_rationale": "r", "source_citation": "c"}'))[0].expression
      == "rank(close)")

with tempfile.TemporaryDirectory() as td:
    # 原件落盘 → build_evidence_unit 才能算 paper_sha256 (缺原件=只能人工复核)
    _pdir = Path(pm.pdf_dir(td))
    _pdir.mkdir(parents=True, exist_ok=True)
    (_pdir / "av_study.pdf").write_bytes(b"%PDF-1.4\nfixture original bytes\n%%EOF")
    fake_rev = FakeLLM('{"verdict": "pass", "reasons": []}')
    f2 = factors[0]
    out = pm.gate_factors([f2], doc, llm_client=fake_rev, notes_dir=td)
    check("D2a 闸门回写状态", out[0].evidence_status
          in ("VERIFIED_THEORY_CANDIDATE", "EXPLORATORY_IDEA_ONLY")
          and out[0].quote_verify in ("strict", "whitespace_normalized"),
          f"status={out[0].evidence_status} quote={out[0].quote_verify}")
    check("D2b 反方审稿被调用且 pass", out[0].adversarial_review == "pass")
    reg = Path(td) / "hypothesis_registry.jsonl"
    check("D2c hypothesis_registry 已登记", reg.exists())
    rows = [json.loads(x) for x in reg.read_text(encoding="utf-8").splitlines()]
    check("D2d 登记行含 evidence_status/tier/failed + §九 臂字段",
          rows and rows[0]["evidence_status"]
          and "failed" in rows[0] and "quote_verify" in rows[0]
          and rows[0]["expression"] == "rank(close/delay(close,20)-1)"
          and rows[0]["mechanism_type"] == "information_diffusion"
          and rows[0]["expected_sign"] == "positive",
          json.dumps(rows[0], ensure_ascii=False)[:160])
    check("D2e H1-H10 全过但无语义复核 → 探索",
          rows[0]["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
          and rows[0]["theory_tier"] == "T2",
          f"row={rows[0]['evidence_status']}/{rows[0]['theory_tier']}")

    # D3 审稿 downgrade
    f3 = pm.ExtractedFactor(hypothesis="h", expression="rank(close)",
                            economic_rationale="r", source_citation=QUOTE,
                            doc_title="t", market="US equities",
                            frequency="daily", quote_page=3,
                            field_mapping=[{"paper_variable": "p",
                                            "project_field": "close",
                                            "transformation": "rank(close)",
                                            "availability": "t收盘可得"}],
                            expected_sign="positive",
                            must_fail_if=["a", "b"],
                            market_transfer_risk="high")
    f3.validation_error = pm.validate_expression(f3.expression)
    out3 = pm.gate_factors([f3], doc, llm_client=FakeLLM('{"verdict": "downgrade"}'),
                           notes_dir=td)
    check("D3 审稿 downgrade → EXPLORATORY + T2",
          out3[0].evidence_status == "EXPLORATORY_IDEA_ONLY"
          and out3[0].theory_tier == "T2",
          f"{out3[0].evidence_status}/{out3[0].theory_tier}")

    # D4 审稿异常 → downgrade (fail-closed)
    f4 = pm.ExtractedFactor(hypothesis="h", expression="rank(close)",
                            economic_rationale="r", source_citation=QUOTE,
                            doc_title="t", market="US equities",
                            frequency="daily", quote_page=3,
                            field_mapping=[{"paper_variable": "p",
                                            "project_field": "close",
                                            "transformation": "rank(close)",
                                            "availability": "t收盘可得"}],
                            expected_sign="positive", must_fail_if=["a", "b"],
                            market_transfer_risk="high")
    f4.validation_error = pm.validate_expression(f4.expression)
    out4 = pm.gate_factors([f4], doc, llm_client=FakeLLM(RuntimeError("boom")),
                           notes_dir=td)
    check("D4 审稿异常 → downgrade (不默认放行)",
          out4[0].adversarial_review == "downgrade"
          and out4[0].evidence_status == "EXPLORATORY_IDEA_ONLY")

    # D5 LLM 编造 quote → H2 拒
    f5 = pm.ExtractedFactor(hypothesis="h", expression="rank(close)",
                            economic_rationale="r",
                            source_citation="这句引文是模型编造的完全不存在的句子",
                            doc_title="t", market="US equities",
                            frequency="daily", quote_page=3,
                            field_mapping=[{"paper_variable": "p",
                                            "project_field": "close",
                                            "transformation": "rank(close)",
                                            "availability": "t收盘可得"}],
                            expected_sign="positive", must_fail_if=["a", "b"],
                            market_transfer_risk="high",
                            paper_fact="[论文事实] 美国样本量价漂移",
                            model_inference="[模型推断] 以收盘动量代理",
                            transfer_risk="[迁移风险] 未验A股制度")
    f5.validation_error = pm.validate_expression(f5.expression)
    out5 = pm.gate_factors([f5], doc, llm_client=FakeLLM('{"verdict": "pass"}'),
                           notes_dir=td)
    check("D5 编造 quote → H2 拒 → EXPLORATORY",
          out5[0].evidence_status == "EXPLORATORY_IDEA_ONLY"
          and "H2" in out5[0].gate_failed,
          f"failed={out5[0].gate_failed} quote={out5[0].quote_verify[:30]}")

    # D6 ingest 笔记新增行 (不破坏封存 D5 断言)
    pm.ingest_factors([out5[0]], doc, notes_dir=td)
    note = [p for p in os.listdir(td) if p.startswith("papermine_")][0]
    content = (Path(td) / note).read_text(encoding="utf-8")
    check("D6 笔记含 证据状态/理论等级/[论文事实] 行",
          "**证据状态**" in content and "**理论等级**" in content
          and "**[论文事实]**" in content and "**表达式语法检查**: 通过" in content
          and "不代表论文支持或因子有效" in content,
          note)

# D8 来源分级 fail-closed (§六)
check("D8a 来源映射: arxiv/local_pdf→S3, local_text/web/未知→S4",
      pm.tier_for_source("arxiv") == "S3"
      and pm.tier_for_source("local_pdf") == "S3"
      and pm.tier_for_source("local_text") == "S4"
      and pm.tier_for_source("web") == "S4"
      and pm.tier_for_source("") == "S4"
      and pm.tier_for_source("unknown_blog") == "S4")
with tempfile.TemporaryDirectory() as td:
    web_doc = pm.DocMeta(title="blog summary", source="web",
                         source_url="https://example.com/post", published="2026-01-01",
                         abstract="x", fulltext=DOC_TEXT)
    fw = pm.ExtractedFactor(hypothesis="h", expression="rank(close)",
                            economic_rationale="r", source_citation=QUOTE,
                            doc_title="blog", market="US equities",
                            frequency="daily", quote_page=3,
                            field_mapping=[{"paper_variable": "p",
                                            "project_field": "close",
                                            "transformation": "rank(close)",
                                            "availability": "t收盘可得"}],
                            expected_sign="positive", must_fail_if=["a", "b"],
                            market_transfer_risk="high")
    fw.validation_error = pm.validate_expression(fw.expression)
    outw = pm.gate_factors([fw], web_doc, llm_client=FakeLLM('{"verdict": "pass"}'),
                           notes_dir=td)
    check("D8b 网页来源即使引文逐字命中, direct 仍被 H10 拦 → EXPLORATORY",
          outw[0].evidence_status == "EXPLORATORY_IDEA_ONLY"
          and "H10" in outw[0].gate_failed and outw[0].quote_verify == "strict",
          f"failed={outw[0].gate_failed}")
    # 人工显式升级为 S2 (教科书/正式报告) 时可放行
    fs2 = pm.ExtractedFactor(hypothesis="h", expression="rank(close)",
                             economic_rationale="r", source_citation=QUOTE,
                             doc_title="handbook", market="US equities",
                             frequency="daily", quote_page=3, source_tier="S2",
                             sample_period="2000-2020",
                             population="US handbooks",
                             limitations=["正式报告口径"],
                             field_mapping=[{"paper_variable": "p",
                                             "project_field": "close",
                                             "transformation": "rank(close)",
                                             "availability": "t收盘可得"}],
                             expected_sign="positive", must_fail_if=["a", "b"],
                             market_transfer_risk="high")
    fs2.validation_error = pm.validate_expression(fs2.expression)
    outs2 = pm.gate_factors([fs2], web_doc, llm_client=FakeLLM('{"verdict": "pass"}'),
                            notes_dir=td)
    check("D8c S2 来源标签不能替代语义复核",
          outs2[0].evidence_status == "EXPLORATORY_IDEA_ONLY",
          f"status={outs2[0].evidence_status} failed={outs2[0].gate_failed}")

# D7 全流程 (本地规则提取, 无 LLM): 闸门接线 + 登记 (对照封存 E)
with tempfile.TemporaryDirectory() as td:
    src = Path(td) / "src"; src.mkdir()
    (src / "paper.txt").write_text(
        "因子：低波动因子，构建方法为过去60日收益率标准差。RankIC：0.03。",
        encoding="utf-8")
    notes = Path(td) / "notes"; notes.mkdir()
    written = pm.run_pipeline(source="local", path=str(src),
                              notes_dir=str(notes), use_llm=False)
    reg = notes / "hypothesis_registry.jsonl"
    check("D7a run_pipeline 走闸门并登记", written and reg.exists(),
          f"written={len(written)}")
    if reg.exists():
        rows = [json.loads(x) for x in reg.read_text(encoding="utf-8").splitlines()]
        check("D7b 规则提取候选被分池为 EXPLORATORY (无表达式不过 H5)",
              all(r["evidence_status"] == "EXPLORATORY_IDEA_ONLY" for r in rows)
              and any("H5" in r["failed"] for r in rows),
              f"statuses={[r['evidence_status'] for r in rows]}")

print("== E. §九 搜索侧: 理论标签臂 + 两池预算隔离 ==")
from certalpha.hypothesis_evidence_gate import (theory_seed_arms, mine_admits,  # noqa: E402
                                                field_family, POOL_MINE, POOL_SANDBOX)

row_mine = {"hypothesis_id": "HYP-M1", "evidence_status": POOL_MINE,
            "mine_eligible": True, "theory_tier": "T3",
            "mechanism_type": "underreaction",
            "expression": "rank(volume/ts_mean(volume,20))",
            "expected_sign": "positive", "citation_status": "machine_verified"}
row_ver_nopool = {"hypothesis_id": "HYP-V2", "evidence_status": POOL_MINE,
                  "mine_eligible": False, "theory_tier": "T3",
                  "mechanism_type": "liquidity",
                  "expression": "rank(close/delay(close,5)-1)",
                  "expected_sign": "negative"}
row_sbx = {"hypothesis_id": "HYP-S3", "evidence_status": POOL_SANDBOX,
           "mine_eligible": False, "theory_tier": "T2",
           "mechanism_type": "no_such_mechanism",
           "expression": "rank(volume)", "expected_sign": "positive"}
row_nh = {"hypothesis_id": "HYP-N4", "evidence_status": "NO_HYPOTHESIS",
          "mine_eligible": False}
res = theory_seed_arms([row_mine, row_ver_nopool, row_sbx, row_nh],
                       mine_budget=5, sandbox_budget=5)
arms = {a["hypothesis_id"]: a for a in res["arms"]}
check("E1a 旧标签缺复核证据均进沙盒",
      arms["HYP-M1"]["budget_key"] == "sandbox"
      and arms["HYP-V2"]["budget_key"] == "sandbox"
      and arms["HYP-S3"]["budget_key"] == "sandbox"
      and "HYP-N4" not in arms,
      f"keys={ {k: v['budget_key'] for k, v in arms.items()} }")
check("E1b VERIFIED 自报标签不能代替复核",
      not mine_admits(row_ver_nopool) and not mine_admits(row_mine))
check("E1c NO_HYPOTHESIS 计入 dropped 且不入任何池",
      any(d["hypothesis_id"] == "HYP-N4" for d in res["dropped"])
      and res["pools"]["mine"]["n"] == 0 and res["pools"]["sandbox"]["n"] == 3,
      f"pools={ {k: v['n'] for k, v in res['pools'].items()} }")
check("E1d 臂带机制族/字段族/方向标签",
      arms["HYP-M1"]["mechanism_family"] == "underreaction"
      and arms["HYP-M1"]["field_family"] == "volume"
      and arms["HYP-V2"]["field_family"] == "price"
      and arms["HYP-S3"]["mechanism_family"] == "unspecified"
      and arms["HYP-M1"]["expected_sign"] == "positive")
check("E1e 两池预算键互不相同且各自计数",
      set(res["pools"]) == {"mine", "sandbox"}
      and res["pools"]["mine"]["budget"] == 5)

leak_res = theory_seed_arms([
    dict(row_mine, hypothesis_id="HYP-DUP"),        # 先: 声称可进 mine
    dict(row_sbx, hypothesis_id="HYP-DUP"),         # 同 id 又以沙盒身份出现
], mine_budget=5, sandbox_budget=5)
check("E2 旧标签都归沙盒, 不伪报跨池冲突",
      len(leak_res["leak"]) == 0
      and leak_res["arms"][1]["budget_key"] == "sandbox"
      and leak_res["pools"]["mine"]["n"] == 0,
      f"leak={leak_res['leak']}")

cap_res = theory_seed_arms([dict(row_sbx, hypothesis_id=f"S{i}") for i in range(4)],
                           mine_budget=1, sandbox_budget=2)
check("E3 预算耗尽 → 超限臂丢弃且如实登记",
      len(cap_res["arms"]) == 2 and len(cap_res["dropped"]) == 2,
      f"arms={len(cap_res['arms'])} dropped={len(cap_res['dropped'])}")
check("E4 字段族标签: price+volume / other",
      field_family("rank(volume/ts_mean(volume,20))*rank(close)")
      == "price+volume" and field_family("rank(ts_mean(close,20))") == "price"
      and field_family("") == "other")

print("== F. §九 搜索侧接线: 臂标签 / 两池准入 / 跨池泄漏拦截 / bandit 理论先验 ==")
from certalpha.factor_search import dsl as _dsl  # noqa: E402
from certalpha.factor_search.bandit import ContextualThompson as _CT  # noqa: E402
from certalpha.factor_search.theory_policy import (  # noqa: E402
    PoolLeakError, TheoryPolicy, all_arm_tags, arm_tags, load_registry,
    operator_family)

# F1 臂标签由 dsl.ARMS 全参数组合确定性推导 (加臂即得标签, 无人工映射表)
_tags = all_arm_tags()
check("F1a 每个 DSL 臂都有字段族/算子族标签",
      len(_tags) == _dsl.N_ARMS
      and all(t["field_family"] in ("price", "volume", "price+volume", "other")
              for t in _tags)
      and all(t["operator_family"] for t in _tags),
      f"n={len(_tags)} fams={sorted({t['field_family'] for t in _tags})}")
check("F1b 字段族判定: 纯价格臂=price, 纯量臂=volume, 量价臂=price+volume",
      arm_tags("mom_vs_center")["field_family"] == "price"
      and arm_tags("flow_activity")["field_family"] == "volume"
      and arm_tags("vol_concentration")["field_family"] == "volume"
      and arm_tags("pv_corr")["field_family"] == "price+volume"
      and arm_tags("flow_shock")["field_family"] == "price+volume",
      f"mom_vs_center={arm_tags('mom_vs_center')['field_family']} "
      f"flow_activity={arm_tags('flow_activity')['field_family']}")
check("F1c 算子族优先级: corr>ts_std>range>momentum>level",
      arm_tags("pv_corr")["operator_family"] == "co-movement"
      and arm_tags("vol_level")["operator_family"] == "volatility"
      and arm_tags("low_pos")["operator_family"] == "range"
      and arm_tags("mom_delta")["operator_family"] == "momentum"
      and arm_tags("flow_activity")["operator_family"] == "momentum"
      and operator_family(set()) == "other")

# F2 空登记表 → mine 池为空 (fail-closed: 搜索侧不得自行补理论)
_p0 = TheoryPolicy([])
check("F2a 无登记行 → mine allowlist 为空且每臂给出拒绝理由",
      _p0.mine_allowlist() == [] and len(_p0.denied_in_mine()) == _dsl.N_ARMS
      and all("无 VERIFIED 理论证据" in d["reason"] for d in _p0.denied_in_mine()),
      f"allowed={_p0.mine_allowlist()} denied={len(_p0.denied_in_mine())}")
check("F2b 沙盒池接收全部臂 (未被 mine 准入的方向不消失)",
      all(_p0.decide(a["name"], "sandbox")[0] for a in _dsl.ARMS))
check("F2c 先验: 无证据字段族 → 0.0",
      set(_p0.prior_vector()) == {0.0} and len(_p0.prior_vector()) == _dsl.N_ARMS)

# F3 有 VERIFIED 证据的字段族才进 mine 池
_rows_v = [{"hypothesis_id": "HYP-V1", "evidence_status": "VERIFIED_THEORY_CANDIDATE",
            "mine_eligible": True, "theory_tier": "T3",
            "mechanism_type": "underreaction",
            "expression": "rank(volume/ts_mean(volume,20))", "expected_sign": "positive"},
           {"hypothesis_id": "HYP-S1", "evidence_status": "EXPLORATORY_IDEA_ONLY",
            "mine_eligible": False, "theory_tier": "T2",
            "mechanism_type": "liquidity",
            "expression": "rank(close/delay(close,5)-1)", "expected_sign": "negative"},
           {"hypothesis_id": "HYP-N1", "evidence_status": "NO_HYPOTHESIS"}]
_p1 = TheoryPolicy(_rows_v, mine_budget=5, sandbox_budget=5)
check("F3a 旧字段族标签未复核, mine 为空",
      _p1.mine_allowlist() == [],
      f"allowed={_p1.mine_allowlist()}")
check("F3b price 族只有 EXPLORATORY → 仍被拒入 mine (负面先验 −β/2)",
      not _p1.decide("mom_vs_center", "mine")[0]
      and _p1.prior_vector()[_dsl.ARM_INDEX["mom_vs_center"]] == -0.25
      and _p1.prior_vector()[_dsl.ARM_INDEX["flow_activity"]] == -0.25,
      f"price_prior={_p1.prior_vector()[_dsl.ARM_INDEX['mom_vs_center']]}")
check("F3c 字段族/机制族证据统计 + NO_HYPOTHESIS 行被丢弃不入池",
      _p1.field_evidence("volume")["VERIFIED"] == 0
      and _p1.field_evidence("price")["EXPLORATORY"] == 1
      and _p1.mechanism_evidence("underreaction")["VERIFIED"] == 0
      and _p1.summary()["verified_field_families"] == []
      and _p1.summary()["n_dropped_rows"] == 1,
      f"by_field={_p1.summary()['evidence_by_field']}")

# F4 运行时跨池泄漏拦截 (硬违规必须抛错, 不许降级放过)
try:
    _p1.guard("flow_activity", "mine", "EXPLORATORY_IDEA_ONLY")
    _leak_a = "no-raise"
except PoolLeakError:
    _leak_a = "raised"
try:
    _p1.guard("mom_vs_center", "mine", "VERIFIED_THEORY_CANDIDATE")
    _leak_b = "no-raise"
except PoolLeakError:
    _leak_b = "raised"
check("F4a EXPLORATORY 候选 + mine 池 → PoolLeakError", _leak_a == "raised")
check("F4b 未获准入臂 + mine 池 → PoolLeakError (无证据方向不得占 mine 预算)",
      _leak_b == "raised")
try:
    _p1.guard("flow_activity", "mine", "VERIFIED_THEORY_CANDIDATE")
    _unreviewed_guard = False
except PoolLeakError:
    _unreviewed_guard = True
check("F4c 旧 VERIFIED 标签没有语义复核 → 拒绝准入", _unreviewed_guard)
check("F4d VERIFIED 候选落沙盒池 → 记 leak 但放行 (不得计入 mine 统计)",
      _p1.guard("mom_vs_center", "sandbox", "VERIFIED_THEORY_CANDIDATE")
      == {"leak": True, "kind": "verified_in_sandbox", "allow": True,
          "pool": "sandbox",
          "reason": "VERIFIED 候选在沙盒池运行 → 记 leak, "
                    "该次结果不得计入 mine 池统计"})

# F5 bandit 理论先验: 只加性改 score, 默认全零 → 与接线前逐位一致
_b_off = _CT(_dsl.N_ARMS, n_batches=9, seed=7)
_b_none = _CT(_dsl.N_ARMS, n_batches=9, seed=7, theory_prior=None)
_r_off = _b_off.sample_top_arms(_dsl.N_ARMS, 1)
_r_none = _b_none.sample_top_arms(_dsl.N_ARMS, 1)
check("F5a theory_prior 缺省/None → 全零且排序与接线前逐位一致 (冻结口径)",
      [d["score"] for d in _r_off] == [d["score"] for d in _r_none]
      and [d["arm"] for d in _r_off] == [d["arm"] for d in _r_none]
      and set(_b_off.prior) == {0.0})
_b_pr = _CT(_dsl.N_ARMS, n_batches=9, seed=7,
            theory_prior={_dsl.ARM_INDEX["flow_activity"]: 0.5})
_r_pr = _b_pr.sample_top_arms(_dsl.N_ARMS, 1)
_pr_by_arm = {d["arm"]: d["score"] for d in _r_pr}
_off_by_arm = {d["arm"]: d["score"] for d in _r_off}
_delta = {a: _pr_by_arm[a] - _off_by_arm[a] for a in _pr_by_arm}
check("F5b 先验只作加性偏移: 指定臂 +0.5, 其余 0.0, 排名随之改变",
      abs(_delta[_dsl.ARM_INDEX["flow_activity"]] - 0.5) < 1e-12
      and all(abs(v) < 1e-12 for k, v in _delta.items()
              if k != _dsl.ARM_INDEX["flow_activity"])
      and _r_pr[0]["arm"] == _dsl.ARM_INDEX["flow_activity"]
      and _r_pr[0]["theory_prior"] == 0.5,
      f"Δ(flow_activity)={_delta[_dsl.ARM_INDEX['flow_activity']]} top={_dsl.ARMS[_r_pr[0]['arm']]['name']}")
try:
    _CT(3, 2, theory_prior=[0.1, 0.2])
    _len_guard = "no-raise"
except ValueError as e:
    _len_guard = "raised" if "长度" in str(e) else f"other:{e}"
check("F5c 先验长度不符 → fail-closed 而非静默截断", _len_guard == "raised")

# F6 选臂: bandit 排序 → 池准入过滤 → top-k
_p1b = TheoryPolicy(_rows_v, mine_budget=5, sandbox_budget=5)
_sel_m = _p1b.select_arms(_CT(_dsl.N_ARMS, n_batches=9, seed=7), 3, 1, "mine")
_sel_s = _p1b.select_arms(_CT(_dsl.N_ARMS, n_batches=9, seed=7,
                              theory_prior=_p1b.prior_vector()), 3, 1, "sandbox")
check("F6a mine 池选臂结果只含已准入臂且带理论标签",
      [a["arm_name"] for a in _sel_m["arms"]]
      == []
      and _sel_m["n_denied"] > 0
      and all(a["field_family"] == "volume" for a in _sel_m["arms"]),
      f"arms={[a['arm_name'] for a in _sel_m['arms']]} denied={_sel_m['n_denied']}")
check("F6b 沙盒池选臂可用未准入方向 (探索不消失)",
      len(_sel_s["arms"]) == 3 and _sel_s["n_allowed"] == _dsl.N_ARMS,
      f"allowed={_sel_s['n_allowed']}")

# F7 登记表读取: 缺文件 / 坏行
import tempfile as _tf  # noqa: E402
with _tf.TemporaryDirectory() as _td:
    _rows, _bad = load_registry(os.path.join(_td, "nope.jsonl"))
    check("F7a 登记表不存在 → ([], 0) 而非异常",
          _rows == [] and _bad == 0)
    _rp = os.path.join(_td, "reg.jsonl")
    Path(_rp).write_text(
        json.dumps(_rows_v[0], ensure_ascii=False) + "\n"
        + "{坏行\n" + "\n", encoding="utf-8")
    _rows2, _bad2 = load_registry(_rp)
    check("F7b 坏行计数不入行 (fail-closed 不吞不猜)", len(_rows2) == 1 and _bad2 == 1,
          f"rows={len(_rows2)} bad={_bad2}")

check("F8 summary 口径含预算/边界声明 (不含有效性结论)",
      _p1.summary()["budgets"] == {"mine": 5, "sandbox": 5}
      and "不含任何有效性结论" in _p1.summary()["boundary"]
      and _p1.summary()["evidence_by_mechanism"]
      == {"liquidity": {"VERIFIED": 0, "EXPLORATORY": 1},
          "underreaction": {"VERIFIED": 0, "EXPLORATORY": 1}})

print("== G. §七 [论文事实]/[模型推断] 标签边界的确定性复核 (零 LLM, 非 H 降级令牌) ==")
from certalpha.hypothesis_evidence_gate import (label_integrity_check,  # noqa: E402
                                                _checkable_numbers)


def _card_labels(pf="", mi="", tr=""):
    c = good_card()
    c["labels"] = {"paper_fact": pf, "model_inference": mi, "transfer_risk": tr}
    return c


_ug, _ = mk_unit()

# G1 [论文事实] 里出现原文没有的数字 = 推断伪装成论文结论 → 降级
rep_g1 = evaluate_hypothesis(
    _card_labels(pf="论文报告月度 RankIC 为 0.8731, 样本年化超额 12.4%"),
    [_ug], texts={PID: TEXT})
expect("G1 [论文事实]含原文没有的数字 → EXPLORATORY + T2 + LABEL_INTEGRITY",
       rep_g1, "EXPLORATORY_IDEA_ONLY", "T2", ["LABEL_INTEGRITY"])
check("G1b 报告带 label_check: ok=False 且违例数字原样列出",
      rep_g1.get("label_check", {}).get("ok") is False
      and rep_g1["label_check"]["status"] == "violations"
      and "0.8731" in rep_g1["label_check"]["violations"]
      and "12.4" in rep_g1["label_check"]["violations"],
      str(rep_g1.get("label_check")))

# G2 数字全部可在原文复核 → 不降级
rep_g2 = evaluate_hypothesis(
    _card_labels(pf="论文样本期 2000-2020, 美国大盘股日频"), [_ug],
    texts={PID: TEXT})
expect("G2 数字均可在原文复核 → 标签核对通过但语义待复核",
       rep_g2, "EXPLORATORY_IDEA_ONLY", "T2")
check("G2b label_check=pass 但保留语义待复核", rep_g2["label_check"]["status"]
      == "pass" and "SEMANTIC_REVIEW_PENDING" in rep_g2["failed"], str(rep_g2["failed"]))

# G3 只核 [论文事实] 分区; [模型推断] 里模型自算的数不受约束
rep_g3 = evaluate_hypothesis(
    _card_labels(pf="论文在美国大盘股样本中报告了后续收益可预测性",
                 mi="以 volume/ts_mean(volume,20) 代理, 窗口20日, 预期 IC 0.0312"),
    [_ug], texts={PID: TEXT})
expect("G3 [模型推断]的自算数字不触发降级", rep_g3,
       "EXPLORATORY_IDEA_ONLY", "T2")
check("G3b 只核 paper_fact 分区 (checked 为空)",
      rep_g3["label_check"]["status"] == "no_number"
      and rep_g3["label_check"]["checked"] == [], str(rep_g3["label_check"]))

# G4 原文不在场 → 不加罪 (H2 已 fail-closed 兜住, 不重复记账)
rep_g4 = evaluate_hypothesis(
    _card_labels(pf="论文报告 RankIC 0.8731"), [_ug], texts={})
expect("G4 无原文 → 仍 EXPLORATORY (由 H2 挡)", rep_g4,
       "EXPLORATORY_IDEA_ONLY", "T1")
check("G4b label_check=no_text, failed 含 H2 不含 LABEL_INTEGRITY",
      rep_g4["label_check"]["status"] == "no_text" and "H2" in rep_g4["failed"]
      and "LABEL_INTEGRITY" not in rep_g4["failed"], str(rep_g4["failed"]))

# G5 窗口参数级小整数 (5 日/20 日) 语义含混, 不作可核数字
rep_g5 = evaluate_hypothesis(
    _card_labels(pf="论文用 5 日 horizon 与 20 日均值成交量, 美国大盘股"),
    [_ug], texts={PID: TEXT})
expect("G5 小整数不作可核数字 (不误杀)", rep_g5,
       "EXPLORATORY_IDEA_ONLY", "T2")

# G6 NO_HYPOTHESIS 分支同样带 label_check 键 (下游 schema 一致)
rep_g6 = evaluate_hypothesis({"decision": "NO_HYPOTHESIS", "reason": "缺直接证据"},
                             [], texts={})
check("G6 NO_HYPOTHESIS 报告含 label_check=not_run 且 failed 空",
      rep_g6.get("label_check", {}).get("status") == "not_run"
      and rep_g6["failed"] == [], str(rep_g6.get("label_check")))

# G7 ef_to_card 把三段标签带进闸门卡 (paper_miner 路径)
from certalpha.paper_miner import ExtractedFactor as _EF  # noqa: E402
_c7 = ef_to_card(_EF(hypothesis="h", expression="rank(close)",
                     paper_fact="[论文事实] 样本期 2000-2020",
                     model_inference="[模型推断] 以收盘动量代理",
                     transfer_risk="[迁移风险] 未覆盖涨跌停"))
check("G7 ef_to_card 透传 labels 三段", _c7["labels"]["paper_fact"]
      .startswith("[论文事实]") and _c7["labels"]["model_inference"]
      .startswith("[模型推断]") and _c7["labels"]["transfer_risk"]
      .startswith("[迁移风险]"), str(_c7["labels"]))

# G8 可核数字抽取规则: 带小数点 / ≥3 位整数才核, 千分位归一
check("G8 可核数字规则: 0.0189✓ 18.4✓ 2020✓ 123,456✓; 5✗ 20✗",
      _checkable_numbers("RankIC 0.0189, 18.4%, 2020年, 123,456 与 5 日 20 日")
      == ["0.0189", "18.4", "2020", "123456"],
      str(_checkable_numbers("RankIC 0.0189, 18.4%, 2020年, 123,456 与 5 日 20 日")))

print("== H. §六 KB 来源分层 (用户裁定: S4/LOCAL_UNVERIFIED_RESEARCH 兜底) ==")
from certalpha.kb_rag import (source_tier_of, tier_label,  # noqa: E402
                              build_source_meta, load_backfills,
                              ST_SELF, ST_DECL, ST_WEB, ST_LOCAL, ST_VERIFIED,
                              _evidence_eligible, load_corpus as _load_corpus,
                              build_kb_digest as _build_digest)

# H1 自产笔记不入 S 表, 永不 evidence_eligible
check("H1 自产笔记 → (\"\", SELF_GENERATED) 且不可作理论证据",
      source_tier_of("learning_2026-09-02_x.md", "# [X] prescreen") == ("", ST_SELF)
      and source_tier_of("diagnosis_gf_replication.md", "# 实验诊断")[1] == ST_SELF
      and source_tier_of("experiment_notes_20260904.md", "# 实验")[1] == ST_SELF
      and source_tier_of("knowledge_cards/pc1.md", "# 卡片")[1] == ST_SELF
      and not _evidence_eligible(""))
check("H2 会话生成精读 (对话式研究助手) → SELF_GENERATED",
      source_tier_of("reading_notes_chat_1.md",
                     "> 来源: 对话式研究助手 ｜ 生成时间: 2026-08-29") == ("", ST_SELF))

# H3 声明行为网页/公众号 → S4 WEB_REPOST (仅线索)
check("H3 网页/公众号/知乎声明 → S4·WEB_REPOST 且不可作证据",
      source_tier_of("x.md", "来源: 知乎 zhuanlan.zhihu.com/p/37825515")
      == ("S4", ST_WEB)
      and source_tier_of("x.md", "来源: BigQuant知识库 doc/EZUBppBeig") == ("S4", ST_WEB)
      and source_tier_of("gf_kb/gf01.md", "**源文件**: gf_texts/gf01_腾讯云全文.md")
      == ("S4", ST_WEB))

# H4 声明行为原文来源 → 走 paper_miner 单一映射表 (S3/S4·DECLARED_SOURCE)
check("H4 papermine 来源:arxiv → S3·DECLARED(可用作证据); local_text → S4",
      source_tier_of("papermine_x.md",
                     "- **来源**: arxiv — https://arxiv.org/abs/1801.01777")
      == ("S3", ST_DECL) and _evidence_eligible("S3")
      and source_tier_of("papermine_y.md",
                         "- **来源**: local_text — /tmp/note.md") == ("S4", ST_DECL)
      and not _evidence_eligible("S4"))

# H5 用户裁定核心: 无来源元数据的研报底稿 → S4 LOCAL_UNVERIFIED_RESEARCH
#    (方案A 的"路径即出处→S3"已按裁定撤除, 不得因路径像研报而升 S3)
check("H5 无来源行的 ht_kb/gf_kb → S4·LOCAL_UNVERIFIED_RESEARCH",
      source_tier_of("ht_kb/ht01.md", "# 华泰人工智能系列1 2017-06-01")
      == ("S4", ST_LOCAL)
      and source_tier_of("ht_digests/ht01_digest.txt", "证券研究报告 林晓明")
      == ("S4", ST_LOCAL)
      and source_tier_of("gf_kb/gf02.md", "# 广发 深度学习系列") == ("S4", ST_LOCAL))
check("H5b 路径不自动升 S3: 即使头部含机构名/日期/证据级, 无来源行仍 S4",
      source_tier_of("ht_kb/ht01.md",
                     "- **发布日期**: 2017-06-01 ｜ **证据等级**: A(全文实证)")
      == ("S4", ST_LOCAL))

# H6 fail-closed: 顶层未声明 → S4 LOCAL_UNVERIFIED_RESEARCH
check("H6 顶层无来源行 → (S4, LOCAL_UNVERIFIED_RESEARCH)",
      source_tier_of("broker_notes.md", "# 券商研究笔记") == ("S4", ST_LOCAL)
      and source_tier_of("aminer_notes.md", "# AMiner 论文笔记") == ("S4", ST_LOCAL))

# H7 轴分离: 卡片"证据级"不得替来源背书
check("H7 证据级含'综述'不升 S 级 (轴分离)",
      source_tier_of("top_note.md", "- **证据等级**: A(综述)") == ("S4", ST_LOCAL)
      and source_tier_of("ht_kb/ht01.md", "- **证据等级**: A(全文实证)")[0] == "S4")

# H8 digest 行内标注 (裁定: 作灵感上下文必须显式标注)
check("H8 tier_label 四种口径",
      tier_label("S4", ST_LOCAL) == ", 来源级S4·本地未核验(不可作理论证据)"
      and tier_label("S4", ST_WEB) == ", 来源级S4·网页转载(仅线索)"
      and tier_label("S3", ST_VERIFIED) == ", 来源级S3·已回填核验"
      and tier_label("S3", ST_DECL) == ", 来源级S3"
      and tier_label("", ST_SELF) == ", 自产笔记(不入S表)")

# H9 统一元数据 (裁定字段集) 覆盖全库
_meta = build_source_meta()
_need = {"doc", "source_tier", "source_status", "source_url", "local_origin",
         "publisher", "publication_date", "document_sha256", "evidence_eligible"}
_m0 = _meta["docs"].get("ht_kb/ht01.md")
check("H9a 全库每篇都有裁定 8 字段 + evidence_eligible",
      _meta["n_docs"] > 400
      and all(_need <= set(m) for m in _meta["docs"].values())
      and all(isinstance(m["evidence_eligible"], bool) for m in _meta["docs"].values()),
      f"n={_meta['n_docs']} dist={_meta['distribution']}")
check("H9b ht_kb/ht01 = S4·LOCAL_UNVERIFIED_RESEARCH + sha256 + 回填线索(机构/日期/PDF)",
      _m0 and _m0["source_tier"] == "S4" and _m0["source_status"] == ST_LOCAL
      and _m0["evidence_eligible"] is False
      and len(_m0["document_sha256"]) == 64 and _m0["publisher"] == "华泰"
      and _m0["publication_date"] == "2017-06-01"
      and "ht01_" in _m0["backfill_hint"]["pdf_or_source_file"],
      str({k: _m0[k] for k in ("source_tier", "source_status", "publisher",
                               "publication_date")} if _m0 else None))
check("H9c evidence_eligible 只对 S1-S3 为真 (S4 恒 False)",
      all(m["evidence_eligible"] == (m["source_tier"] in ("S1", "S2", "S3"))
          for m in _meta["docs"].values())
      and _meta["n_evidence_eligible"] == sum(
          1 for m in _meta["docs"].values() if m["source_tier"] in ("S1", "S2", "S3")),
      f"eligible={_meta['n_evidence_eligible']}/{_meta['n_docs']}")

# H10 回填通道: 只有可审计回填记录才允许 S4→S3 (机构 + URL 或原件 SHA)
_bf_ok = {"source_tier": "S3", "publisher": "华泰证券",
          "url": "https://www.htsc.com.cn/xxx.pdf",
          "publication_date": "2017-06-01", "document_sha256": ""}
_bf_no_url = {"source_tier": "S3", "publisher": "华泰证券", "url": ""}
_bf_no_pub = {"source_tier": "S3", "publisher": "", "url": "https://x.cn/a.pdf"}
check("H10a 合法回填 → S4→S3·INSTITUTIONAL_RESEARCH_VERIFIED 且可作证据",
      source_tier_of("ht_kb/ht01.md", "# 无来源行", backfill=_bf_ok)
      == ("S3", ST_VERIFIED) and _evidence_eligible("S3"))
check("H10b 缺 URL/原件SHA 或 缺机构的回填一律不生效 (fail-closed)",
      source_tier_of("ht_kb/ht01.md", "# 无来源行", backfill=_bf_no_url)
      == ("S4", ST_LOCAL)
      and source_tier_of("ht_kb/ht01.md", "# 无来源行", backfill=_bf_no_pub)
      == ("S4", ST_LOCAL)
      and source_tier_of("ht_kb/ht01.md", "# 无来源行",
                         backfill={"source_tier": "S5", "publisher": "x",
                                   "url": "https://y"}) == ("S4", ST_LOCAL))

# H11 真实语料 chunk 侧分级 (全库覆盖, tier/status 合法)
_chs = _load_corpus()
_cnt = {}
for _c in _chs:
    _k = f"{_c.source_tier or '-'}|{_c.tier_status}"
    _cnt[_k] = _cnt.get(_k, 0) + 1
check("H11 全库 chunk 均有分级与 evidence_eligible, 无非法取值",
      len(_chs) > 1000
      and all(_c.tier_status in (ST_DECL, ST_WEB, ST_LOCAL, ST_VERIFIED, ST_SELF)
              for _c in _chs)
      and all(_c.source_tier in ("", "S1", "S2", "S3", "S4", "S5") for _c in _chs)
      and all(_c.evidence_eligible == _evidence_eligible(_c.source_tier)
              for _c in _chs),
      f"n={len(_chs)} dist={dict(sorted(_cnt.items(), key=lambda kv: -kv[1]))}")

# H12 真实检索: digest 每条显式标注 (含"不可作理论证据"提示)
_digest_h, _cited_h = _build_digest("低波动异象 因子失效", top_k=4)
check("H12 digest 每条带来源级标注, S4 带『不可作理论证据/仅线索』提示",
      ("来源级" in _digest_h or "自产" in _digest_h)
      and ("不可作理论证据" in _digest_h or "仅线索" in _digest_h
           or "来源级S3" in _digest_h),
      " | ".join(l for l in _digest_h.split("\n") if l.startswith("[KB")))

# H13 回填记录读取 fail-closed (缺文件→空; 坏行丢弃不猜)
import tempfile as _tf2  # noqa: E402
with _tf2.TemporaryDirectory() as _td2:
    check("H13a 无回填文件 → {} 不异常", load_backfills(_td2) == {})
    _bp = os.path.join(_td2, "kb_source_backfills.jsonl")
    Path(_bp).write_text(json.dumps(dict(_bf_ok, doc="ht_kb/ht01.md"),
                                    ensure_ascii=False) + "\n"
                         + "{坏行\n" + "\n", encoding="utf-8")
    _bfl = load_backfills(_td2)
    check("H13b 坏行丢弃、好行入册", list(_bfl) == ["ht_kb/ht01.md"], str(list(_bfl)))

print("== I. 证据卡逐字引用验证 (裁定顺序第 2 项, 零 LLM) ==")
from certalpha.evidence_units import (make_evidence_unit,  # noqa: E402
                                      verify_citation, CITATION_CHECKS,
                                      CLAIM_TYPES)

_I_TEXT = ("We find that abnormal trading volume predicts lower future returns. "
           "The effect is strongest for small firms in the US equity market. ") * 3
_I_QUOTE = "abnormal trading volume predicts lower future returns"
_I_PSHA = hashlib.sha256(b"fake-pdf-bytes").hexdigest()


def _i_unit(**over):
    """构造一条完整可验证证据单元; over 覆盖任一字段 (None = 删除该字段)。"""
    kw = dict(paper_id="arxiv:1801.01777", title="T", url="https://arxiv.org/abs/1801.01777",
              source_tier="S1", text_source="fulltext", paper_sha256=_I_PSHA,
              quote=_I_QUOTE, page=3, section="Empirical Results",
              claim_type="empirical_finding", evidence_strength="direct",
              market="US equities", frequency="daily", sample_period="2000-2020",
              population="CRSP common stocks", limitations=["仅美国市场检验"])
    for k, v in over.items():
        if v is None:
            kw.pop(k, None)
        else:
            kw[k] = v
    u, _ = make_evidence_unit(_I_TEXT, **kw)
    return u

# I1 全清单通过 → machine_verified
_u1 = _i_unit()
_r1 = verify_citation(_u1, _I_TEXT)
check("I1 完整证据单元 → machine_verified, 全 13 项通过",
      _r1["ok"] and _r1["citation_status"] == "machine_verified"
      and len(_r1["checks"]) == len(CITATION_CHECKS) == 13
      and not _r1["failed"],
      str(_r1))

# I2 正文不在场 → 不默认通过
_r2 = verify_citation(_i_unit(), None)
check("I2 正文不在场 fail-closed → needs_human_review(quote_verified 未过)",
      not _r2["ok"] and _r2["citation_status"] == "needs_human_review"
      and "quote_verified" in _r2["failed"], str(_r2["failed"]))

# I3 裁定清单硬断言: 市场/样本期/频率/股票池/主张类型/局限
_need_set = {"market", "sample_period", "frequency", "population",
             "claim_type", "limitations", "source_sha", "source_url", "locator"}
check("I3 CITATION_CHECKS 覆盖令文清单", _need_set <= set(CITATION_CHECKS),
      str(sorted(CITATION_CHECKS)))

# I4 缺股票池 population → needs_human_review (只可作探索性上下文)
_r4 = verify_citation(_i_unit(population=None), _I_TEXT)
check("I4 缺 population(股票池) → needs_human_review",
      _r4["citation_status"] == "needs_human_review" and "population" in _r4["failed"],
      str(_r4["failed"]))

# I5 缺样本期 / 局限条件
_r5 = verify_citation(_i_unit(sample_period=None, limitations=None), _I_TEXT)
check("I5 缺 sample_period + limitations → needs_human_review",
      _r5["citation_status"] == "needs_human_review"
      and {"sample_period", "limitations"} <= set(_r5["failed"]),
      str(_r5["failed"]))

# I6 缺 原文SHA / URL
_r6 = verify_citation(_i_unit(paper_sha256=None, url=None), _I_TEXT)
check("I6 缺 paper_sha256 + url → needs_human_review",
      _r6["citation_status"] == "needs_human_review"
      and {"source_sha", "source_url"} <= set(_r6["failed"]), str(_r6["failed"]))

# I7 主张类型: 空 → 复核; 非法枚举 → failed (结构已破)
_r7a = verify_citation(_i_unit(claim_type=""), _I_TEXT)   # 空串=缺项(软)
_r7b = verify_citation(_i_unit(claim_type="totally_made_up"), _I_TEXT)
check("I7 claim_type 空→REVIEW, 非法枚举→failed",
      _r7a["citation_status"] == "needs_human_review"
      and _r7b["citation_status"] == "failed" and not _r7b["ok"],
      f"{_r7a['citation_status']}/{_r7b['citation_status']}")

# I8 quote 被改字 (未落原文) → failed
_bad = _i_unit(quote="abnormal trading volume predicts HIGHER future returns")
_r8 = verify_citation(_bad, _I_TEXT)
check("I8 quote 非原文连续子串 → failed",
      _r8["citation_status"] == "failed" and "quote_located" in _r8["failed"],
      str(_r8["failed"]))

# I9 S5 出处不明 → failed
_r9 = verify_citation(_i_unit(source_tier="S5"), _I_TEXT)
check("I9 S5 → failed", _r9["citation_status"] == "failed"
      and "tier_eligible" in _r9["failed"], str(_r9["failed"]))

# I10 文本被更换 (sha 锚) → quote_verified 拦下
_r10 = verify_citation(_i_unit(), _I_TEXT + " EXTRA CONTENT ADDED LATER")
check("I10 被验证文本被更换 → needs_human_review(text_sha256 锚)",
      _r10["citation_status"] == "needs_human_review"
      and "quote_verified" in _r10["failed"], str(_r10["failed"]))

# I11 摘要冒充全文 → needs_human_review
_r11 = verify_citation(_i_unit(text_source="abstract"), _I_TEXT)
check("I11 text_source=abstract → needs_human_review",
      _r11["citation_status"] == "needs_human_review"
      and "text_source" in _r11["failed"], str(_r11["failed"]))

# I12 prompt v2 契约带 population(股票池) + 卡片字段在场
_pm_src = (REPO / "certalpha" / "paper_miner.py").read_text(encoding="utf-8")
check("I12 prompt v2 evidence_scope 含 population, ExtractedFactor 含字段并解析",
      '"population": "股票池' in _pm_src
      and "population: str = \"\"" in _pm_src
      and "population=ef.population" in _pm_src
      and "population=str(es.get" in _pm_src)

# I14 无 PDF 原件时的两级锚: 全文哈希+URL 可兜底, 两者皆缺则不认
_u14, _ = make_evidence_unit(_I_TEXT, paper_id="w:1", quote=_I_QUOTE,
                             url="https://example.com/post",
                             source_tier="S3", page=1, market="US equities",
                             frequency="daily", sample_period="2000-2020",
                             population="US", limitations=["网页原文"],
                             claim_type="empirical_finding")
_r14 = verify_citation(_u14, _I_TEXT)
check("I14 无 paper_sha 但有 全文哈希+URL+fulltext → source_sha 过 (内容锚兜底)",
      _r14["ok"] and _r14["citation_status"] == "machine_verified"
      and not [c for c in _r14["checks"] if c["id"] == "source_sha" and not c["ok"]],
      str(_r14["failed"]))
_u14b, _ = make_evidence_unit(_I_TEXT, paper_id="w:2", quote=_I_QUOTE, url="",
                              source_tier="S3", page=1, market="US equities",
                              frequency="daily", sample_period="2000-2020",
                              population="US", limitations=["网页原文"],
                              claim_type="empirical_finding")
_r14b = verify_citation(_u14b, _I_TEXT)
check("I14b 无 paper_sha 且无 URL → source_sha 不认",
      "source_sha" in _r14b["failed"], str(_r14b["failed"]))

# I13 审计 CLI: 全过 exit 0 / 有缺项 exit 2 (fail-closed)
import subprocess, sys as _sys  # noqa: E402
with _tf.TemporaryDirectory() as _td3:
    _ok_p = Path(_td3) / "u_ok.jsonl"
    _ok_p.write_text(json.dumps(_i_unit().__dict__, ensure_ascii=False) + "\n",
                     encoding="utf-8")
    _bad_p = Path(_td3) / "u_bad.jsonl"
    _bad_p.write_text(json.dumps(_i_unit(population=None).__dict__,
                                 ensure_ascii=False) + "\n", encoding="utf-8")
    _ts = Path(_td3) / "texts.json"
    _ts.write_text(json.dumps({"arxiv:1801.01777": _I_TEXT},
                              ensure_ascii=False), encoding="utf-8")
    _env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    _env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})  # 子进程输出钉utf-8(审计P1)
    _base = [_sys.executable, str(REPO / "scripts" / "evidence_card_audit.py")]
    _p1 = subprocess.run(_base + ["--evidence", str(_ok_p),
                                  "--text-store", str(_ts)],
                         capture_output=True, text=True, env=_env, timeout=120,
                         encoding="utf-8", errors="replace")
    _p2 = subprocess.run(_base + ["--evidence", str(_bad_p),
                                  "--text-store", str(_ts)],
                         capture_output=True, text=True, env=_env, timeout=120,
                         encoding="utf-8", errors="replace")
    check("I13 审计 CLI: 全过 exit0 / 缺 population exit2",
          _p1.returncode == 0 and _p2.returncode == 2
          and "machine_verified=1" in (_p1.stdout or "")
          and "needs_human_review=1" in (_p2.stdout or ""),
          f"rc={_p1.returncode}/{_p2.returncode} out={(_p2.stdout or '')[-160:]}")

print("== J. 闸门接线: 引用清单 + 不以 S4/S5 作唯一证据 (裁定第 3 项) ==")

# J1 引用清单全过 → 仍 VERIFIED + machine_verified
rep = evaluate_hypothesis(good_card(), [mk_unit()[0]], texts={PID: TEXT})
check("J1 引文通过仍保留 EXPLORATORY, 引文状态独立展示",
      rep["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
      and rep["citation_status"] == "machine_verified"
      and rep["citation_check"]["ok"] is True
      and rep["citation_check"]["n_units"] == 1,
      str({k: rep[k] for k in ("evidence_status", "citation_status")}))

# J2 缺 股票池 population → 显式降 EXPLORATORY + CITATION_METADATA (非 H 令牌)
_u2, _ = make_evidence_unit(TEXT, paper_id=PID, quote=QUOTE, title="AV paper",
                            url=PID, source_tier="S3", page=3,
                            market="US equities", frequency="daily",
                            sample_period="2000-2020", limitations=["仅美国"],
                            paper_sha256=hashlib.sha256(b"f").hexdigest(),
                            claim_type="empirical_finding",
                            evidence_strength="direct")
rep2 = evaluate_hypothesis(good_card(), [_u2], texts={PID: TEXT})
check("J2 缺 population → EXPLORATORY + CITATION_METADATA + 报告明示",
      rep2["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
      and "CITATION_METADATA" in rep2["failed"]
      and rep2["citation_status"] == "needs_human_review"
      and rep2["citation_check"]["ok"] is False
      and bool(rep2["citation_check"]["violations"]),
      f"status={rep2['evidence_status']} failed={rep2['failed']}")

# J3 不以 S4 作唯一证据: 单条 S4 → 不得 VERIFIED
def _s4_unit(pid, sha_seed):
    u, _ = make_evidence_unit(TEXT, paper_id=pid, quote=QUOTE, title="AV note",
                              url=f"http://blog.example.com/{pid}",
                              source_tier="S4", page=3, market="US equities",
                              frequency="daily", sample_period="2000-2020",
                              population="US", limitations=["二手解读"],
                              paper_sha256=hashlib.sha256(sha_seed).hexdigest(),
                              claim_type="author_conjecture",
                              evidence_strength="indirect")
    return u

_u3 = _s4_unit(PID, b"f3")
_u3b = _s4_unit("blog:second-note", b"f3b")   # 不同 paper_id, 使 H4 过
rep3 = evaluate_hypothesis(good_card(), [_u3, _u3b],
                           texts={PID: TEXT, "blog:second-note": TEXT})
check("J3 唯一证据为 S4 → 不得 VERIFIED (SOLE_S4_EVIDENCE)",
      rep3["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
      and "SOLE_S4_EVIDENCE" in rep3["failed"]
      and rep3["citation_status"] == "machine_verified",
      f"failed={rep3['failed']} cite={rep3['citation_status']}")

# J4 S4 + S1 混合 → 不因此降级
rep4 = evaluate_hypothesis(good_card(), [mk_unit()[0], _u3, _u3b],
                           texts={PID: TEXT, "blog:second-note": TEXT})
check("J4 S4+S1 混合 (有 ≥1 条 S1-S3) → 不因 SOLE 降级",
      rep4["evidence_status"] == "EXPLORATORY_IDEA_ONLY"
      and "SOLE_S4_EVIDENCE" not in rep4["failed"],
      f"failed={rep4['failed']}")

# J5 降级不许"偷偷进搜索": mine_eligible 必须 False
check("J5 引用清单未过 → mine_eligible=False",
      rep2.get("mine_eligible") is False,
      str({k: rep2.get(k) for k in ("mine_eligible", "pool_status", "theory_tier")}))

# J6 NO_HYPOTHESIS 分支不跑引文清单
rep6 = evaluate_hypothesis({"decision": "NO_HYPOTHESIS", "reason": "证据不足"}, [], {})
check("J6 NO_HYPOTHESIS → citation_status=n/a 且 citation_check 不跑",
      rep6["citation_status"] == "n/a"
      and rep6["citation_check"]["status"] == "n/a"
      and rep6["citation_check"]["n_units"] == 0,
      str(rep6.get("citation_check")))

# J7 无证据单元 → 不得宣称 machine_verified
rep7 = evaluate_hypothesis(good_card(), [], {})
check("J7 无证据 → citation_status=needs_human_review",
      rep7["citation_status"] == "needs_human_review"
      and rep7["citation_check"]["n_units"] == 0,
      str(rep7["citation_status"]))

# J8 H id 面固定 H1..H12, 新判据走非 H 令牌
_h_ids = sorted({c["id"] for c in rep7["checks"] if str(c["id"]).startswith("H")},
                key=lambda x: int(str(x)[1:]))
check("J8 H id 面固定 H1..H12, 无新 H id",
      _h_ids == [f"H{n}" for n in range(1, 13)]
      and "CITATION_METADATA" not in _h_ids
      and "SOLE_S4_EVIDENCE" not in _h_ids, str(_h_ids))

print("== K. 来源回填与升级队列 (裁定顺序第 4 项) ==")
from certalpha.kb_rag import (build_source_meta as _bsm,  # noqa: E402
                              load_backfills as _lbf,
                              ST_LOCAL as _STL, ST_VERIFIED as _STV)
import scripts.kb_backfill_queue as _bq  # noqa: E402

# 合成语料: 3 篇 S4 本地未验证 + 1 篇自产
with _tf.TemporaryDirectory() as _kd:
    _kroot = Path(_kd)
    (_kroot / "ht_kb").mkdir()
    (_kroot / "ht_kb" / "ht01.md").write_text(
        "# 华泰人工智能系列1\n- **发布日期**: 2017-06-01\n"
        "- **PDF**: ht01_ai.pdf\n正文" + "甲" * 200, encoding="utf-8")
    (_kroot / "ht_kb" / "ht02.md").write_text("# 无任何来源行\n正文" + "乙" * 200,
                                              encoding="utf-8")
    (_kroot / "gf_kb").mkdir()
    (_kroot / "gf_kb" / "gf01.md").write_text("# 广发系列\n正文" + "丙" * 200,
                                              encoding="utf-8")
    (_kroot / "diagnosis_x.md").write_text("# 实验诊断", encoding="utf-8")
    _kmeta = _bsm(_kd)
    _krows = _bq.build_queue(_kmeta, [], _kd)

    # K1 队列只收 S4/LOCAL, 名次连续, 每行带裁定信号与模板字段
    check("K1 队列=仅 S4·LOCAL 文档, 名次 1..n, 字段齐",
          len(_krows) == 3
          and all(r["source_status"] == _STL and not r["evidence_eligible"]
                  for r in _krows)
          and [r["rank"] for r in _krows] == list(range(1, len(_krows) + 1))
          and all({"retrieval_hits", "llm_citations", "candidates_generated",
                   "mine_ok", "select_ok", "priority", "document_sha256",
                   "hint_publisher"} <= set(r) for r in _krows)
          and not any(r["doc"].startswith("diagnosis_") for r in _krows),
          f"n={len(_krows)} docs={[r['doc'] for r in _krows]}")

    # K2 检索痕迹抬权: 裁定"被高频检索"排最前
    _usage = _kroot / "usage"
    _usage.mkdir()
    (_usage / "digest1.md").write_text(
        "[KB1] 出处 ht_kb/ht02.md::精读 (相关度4.5)\n"
        "[KB2] 出处 ht_kb/ht02.md::结论 (相关度4.1)\n", encoding="utf-8")
    _krows2 = _bq.build_queue(_kmeta, [_usage], _kd)
    check("K2 被检索 2 次的文档排第 1 (裁定优先级字典序)",
          _krows2[0]["doc"] == "ht_kb/ht02.md"
          and _krows2[0]["retrieval_hits"] == 2
          and _krows2[0]["priority"][:2] == [2, 0],
          f"top={_krows2[0]['doc']} pri={_krows2[0]['priority']}")

    # K3 确定性: 同输入两次构建逐行一致
    check("K3 队列构建确定性 (两次逐行相等)",
          _bq.build_queue(_kmeta, [], _kd) == _krows)

    # K4 回填: 合法记录 → S4→S3 生效; 非法记录 → 不生效且 --verify exit 2
    _bf = _kroot / "kb_source_backfills.jsonl"
    _bf.write_text(json.dumps({"doc": "ht_kb/ht01.md", "source_tier": "S3",
                               "publisher": "华泰证券",
                               "url": "https://www.htsc.com.cn/r.pdf",
                               "publication_date": "2017-06-01"},
                              ensure_ascii=False) + "\n"
                   + json.dumps({"doc": "ht_kb/ht02.md", "source_tier": "S3",
                                 "publisher": "", "url": ""},
                                ensure_ascii=False) + "\n", encoding="utf-8")
    _km2 = _bsm(_kd)
    _up, _inv = _bq.verify_upgrades(_km2)
    check("K4a 合法回填 → S4/S3 生效; 非法(缺机构/URL)不生效并被拒",
          len(_up) == 1 and _up[0]["upgrade_effective"] is True
          and _km2["docs"]["ht_kb/ht01.md"]["source_status"] == _STV
          and _km2["docs"]["ht_kb/ht01.md"]["evidence_eligible"] is True
          and len(_inv) == 1
          and _km2["docs"]["ht_kb/ht02.md"]["source_status"] == _STL,
          f"up={_up} inv={len(_inv)}")

    # K4b CLI --verify 对非法记录 exit 2 (fail-closed 可被 CI 接住)
    _env = {k: v for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME")}
    _env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})  # 子进程输出钉utf-8(审计P1)
    _pr = subprocess.run(
        [_sys.executable, str(REPO / "scripts" / "kb_backfill_queue.py"),
         "--notes-dir", _kd, "--verify"],
        capture_output=True, text=True, env=_env, timeout=180,
        encoding="utf-8", errors="replace")
    check("K4b CLI --verify: 有非法回填记录 → exit 2 + 拒绝原因可见",
          _pr.returncode == 2 and "REJECT" in ((_pr.stdout or "") + (_pr.stderr or "")),
          f"rc={_pr.returncode} out={(_pr.stdout or '')[-200:]}")

    # K5 生成队列 CLI: exit 0 且 JSON 汇总可读 (缺使用根时如实 0)
    _pq = subprocess.run(
        [_sys.executable, str(REPO / "scripts" / "kb_backfill_queue.py"),
         "--notes-dir", _kd, "--usage-root", str(_usage), "--top", "3"],
        capture_output=True, text=True, env=_env, timeout=180,
        encoding="utf-8", errors="replace")
    check("K5 生成队列 CLI exit 0 + 队列文件落盘 + 汇总 n=3",
          _pq.returncode == 0
          and (_kroot / "kb_backfill_queue.jsonl").exists()
          and '"n": 3' in (_pq.stdout or ""),
          f"rc={_pq.returncode} out={(_pq.stdout or '')[-200:]}")

# ── footer ──
total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total,
                  "status": "pass" if passed == total else "fail"},
                 ensure_ascii=False))
sys.exit(0 if passed == total else 1)
