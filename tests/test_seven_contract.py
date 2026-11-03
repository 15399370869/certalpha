"""七段结构化合同(方案 §3.2/§4.1) — 验收用例 2/3/4: 伪造引用、自产笔记、缺项。"""
from certalpha.seven_contract import (EVIDENCE_LEVELS, check_citations,
                                      repair_hint, theory_support, validate)

URL = "https://arxiv.org/abs/2403.08532"


def _full():
    return {
        "mechanism": "过度反应后反转",
        "falsifiable_hypothesis": "放量过度反应后未来 20 日反转",
        "observable_variable": "close, volume",
        "expression": "rank(-((close/delay(close,1)-1)*(volume/ts_mean(volume,20))))",
        "failure_scenarios": "强趋势市中失效",
        "validation_scope": "日频, 20 日持有, 面板 2018-2026",
        "sources": [{"title": "Overreaction", "url": URL,
                     "excerpt": "overreaction to information",
                     "evidence_level": EVIDENCE_LEVELS[1]}],
        "claims": [{"claim_id": "C1", "source_url": URL, "locator": "p3",
                    "inference_type": "direct", "support_status": "supported"}],
    }


def test_complete_contract_passes():
    v = validate(_full())
    assert v["ok"] and v["status"] == "complete"


def test_case4_missing_failure_scenarios_is_draft():
    c = _full()
    c["failure_scenarios"] = "  "
    v = validate(c)
    assert not v["ok"] and "failure_scenarios" in v["missing"]
    assert v["status"] == "draft"


def test_case4_missing_validation_scope_is_draft():
    # 缺"所需验证口径"(含预测周期) → 草稿, 不得进入完整理论通过状态
    c = _full()
    del c["validation_scope"]
    v = validate(c)
    assert not v["ok"] and "validation_scope" in v["missing"]


def test_missing_sources_is_draft():
    c = _full()
    c["sources"] = []
    v = validate(c)
    assert not v["ok"] and "sources" in v["missing"]


def test_bad_evidence_level_rejected():
    c = _full()
    c["sources"][0]["evidence_level"] = "权威定论"
    v = validate(c)
    assert not v["ok"]
    assert any("evidence_level" in e for e in v["errors"])


def test_excerpt_over_60_chars_rejected():
    c = _full()
    c["sources"][0]["excerpt"] = "长" * 61
    v = validate(c)
    assert any("excerpt_over_60" in e for e in v["errors"])


def test_claim_binding_incomplete_rejected():
    c = _full()
    c["claims"][0]["locator"] = ""
    v = validate(c)
    assert not v["ok"]
    assert any("locator" in e for e in v["errors"])


def test_case2_fabricated_citation_detected():
    # 引用不在本轮检索账本 → 疑似编造, 理论核验不通过
    ledger = [{"url": "https://other.example/paper"}]
    cites = check_citations(_full(), ledger)
    assert not cites["ok"] and URL in cites["fabricated"]
    sup = theory_support(_full(), ledger)
    assert sup["status"] == "insufficient"
    assert any("编造" in r or "未见于" in r for r in sup["reasons"])


def test_case3_local_self_note_not_original_evidence():
    # 自产笔记(kb/.md/知识库) 即使在账本内也不计原始支持
    c = _full()
    c["sources"][0]["url"] = "papermine_note_overreaction.md"
    c["claims"][0]["source_url"] = "papermine_note_overreaction.md"
    ledger = [{"url": "papermine_note_overreaction.md"}]
    sup = theory_support(c, ledger)
    assert sup["status"] == "insufficient"
    assert sup["n_original"] == 0


def test_clue_level_only_is_insufficient():
    c = _full()
    c["sources"][0]["evidence_level"] = EVIDENCE_LEVELS[2]  # 摘要检索线索
    sup = theory_support(c, [{"url": URL}])
    assert sup["status"] == "insufficient"


def test_original_level_with_ledger_is_supported():
    sup = theory_support(_full(), [{"url": URL}])
    assert sup["status"] == "supported"
    assert sup["n_original"] == 1


def test_pdf_level_requires_verified_tool_ledger():
    c = _full()
    c["sources"][0]["evidence_level"] = EVIDENCE_LEVELS[0]
    weak = theory_support(c, [{"url": URL}])
    assert weak["status"] == "insufficient"
    strong = theory_support(c, [{"url": URL, "pdf_verified": True,
                                 "pdf_sha256": "a" * 64,
                                 "pdf_text_chars": 1000}])
    assert strong["status"] == "supported"


def test_contradicted_claim_wins():
    c = _full()
    c["claims"][0]["support_status"] = "contradicted"
    sup = theory_support(c, [{"url": URL}])
    assert sup["status"] == "contradicted"


def test_repair_hint_mentions_missing():
    h = repair_hint(["mechanism"], ["sources[0].url_invalid"])
    assert "mechanism" in h and "sources[0].url_invalid" in h
    assert "仅重试 1 次" in h

if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

