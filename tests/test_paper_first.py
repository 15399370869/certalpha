"""Web Explore. Real page stores and chat workflow, with offline search and model."""
import json
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from certalpha import research_chat as rc
from certalpha.chat_workflow import ChatWorkflow


ASK = "找一篇论文，给出经济假设和因子表达式"
TITLE = "Cross-sectional stock returns and trading activity"
METHOD = "We measure trading activity by the average daily volume over the last twenty days."
EXPR = "rank(ts_mean(volume,20))"
IDEA = dict(action="reply", text="若成交活跃吸引投资者持续关注，过去二十日成交量更高的股票未来五日收益应更高。",
            name="成交活跃度", expression=EXPR, days=5, quote=METHOD,
            basis="作者以过去二十个交易日的平均成交量衡量交易活跃度。",
            transfer="对股票按成交量均值进行截面排序，未控制股票规模。",
            falsifier="扣除交易成本后高分组持续落后于低分组。", gap="需核对成交量单位与停牌处理。")


@pytest.fixture
def web(tmp_path, monkeypatch):
    bridge = Mock()
    bridge.skills_prompt.return_value = ""
    bridge.run_script.return_value = (
        f"1. {TITLE}\n   ID: 2403.11111v1 | Published: 2024-03-01\n"
        "   Categories: q-fin.ST\n   Abstract: Daily volume and cross-sectional stock returns.\n")
    monkeypatch.setattr(rc, "fetch_url_text", lambda *a, **k: pytest.fail("network"))
    monkeypatch.setattr(rc._urlreq, "urlopen", lambda *a, **k: pytest.fail("network"))
    monkeypatch.setattr(rc, "crossref_rows", lambda *a, **k: [])
    flow = ChatWorkflow(tmp_path / "flow", "web", strategies_dir=tmp_path / "strategies")
    cs = rc.ChatSession(Mock(), bridge=bridge, notes_dir=str(tmp_path / "shared"),
                        workflow=flow, verbose=False)
    path = tmp_path / "test.pdf"
    with pymupdf.open() as doc:
        for line in [TITLE + "\nAbstract\nWe study trading activity and stock returns.",
                     "Sample and data\nDaily observations of common stocks.",
                     "Methodology and portfolio construction\n" + METHOD,
                     "Results and limitations\nLow trading costs are assumed."]:
            doc.new_page().insert_text((30, 40), line + "\n" + "\n".join(
                f"Daily observations {i}. Common shares only." for i in range(24)), fontsize=10)
        doc.save(path)
    cs.tools._download_pdf_temp = Mock(return_value=str(path))
    cs.events, cs.previews = [], []
    cs.on_event, cs.on_draft = cs.events.append, cs.previews.append
    cs.client.chat.return_value = json.dumps(IDEA, ensure_ascii=False)
    return cs


def test_source_and_methods_before_one_draft_request(web):
    def answer(system, prompt):
        assert TITLE in "".join(web.previews)
        assert METHOD in prompt and "method_spec_draft" not in prompt
        assert len(prompt) < 11000
        return json.dumps(IDEA, ensure_ascii=False)
    web.client.chat.side_effect = answer
    out = web.send(ASK)
    assert EXPR in out and IDEA["text"] in out and METHOD in out
    assert "第 3 页" in out and "草稿" in out and "待核验" in out
    assert out.index(EXPR) < out.index("待核验")
    assert web.tools.bridge.run_script.call_count == web.tools._download_pdf_temp.call_count == 1
    assert web.client.chat.call_count == 1
    pages = [s["page"] for e in web.events if e.get("action") == "read_paper_section"
             for s in e.get("steps", [])]
    assert 3 in pages
    assert web.workflow.state["stage"] == "explore" and web._turn_contract_status == "draft"
    assert web.history[-1]["content"] == out and web._turn_mine_calls == 0


def test_same_source_followup_skips_search_download_and_large_history(web):
    web.send(ASK)
    web.history.append({"role": "assistant", "content": "UNRELATED_HISTORY" * 4000})
    result = web.send("沿用上轮来源 1 的已抽取原文，不再检索，给出一个经济假设和因子表达式")
    assert EXPR in result and "UNRELATED_HISTORY" not in web.client.chat.call_args.args[1]
    assert web.client.chat.call_count == 2
    assert web.tools.bridge.run_script.call_count == web.tools._download_pdf_temp.call_count == 1
    ledgers = [ev["items"] for ev in web.events if ev["type"] == "sources"]
    assert len(ledgers) >= 3 and ledgers[-1][0]["pdf_verified"]


def test_timeout_keeps_real_text_without_new_search_or_model_retry(web):
    web.client.chat.side_effect = TimeoutError("not a public error")
    result = web.send(ASK)
    assert TITLE in result and "原文" in result and "超时" in result
    assert "not a public error" not in result and "草稿" in result
    assert web.client.chat.call_count == 1 and web.tools.bridge.run_script.call_count == 1
    assert web.tools.sources[0]["pdf_verified"] and not web.tools.sources[0].get("machine_draft_doc")


@pytest.mark.parametrize("change", [
    dict(action="mine_factor"), dict(expression="rank(delay(close,-3))"),
    dict(expression="rank(volume-volume)"), dict(expression="rank(unknown_field)"),
    dict(text="调用工具 `rank(close)` 立即提交", expression="rank(close)"),
])
def test_no_execution_or_unchecked_formula(web, change):
    web.client.chat.return_value = json.dumps({**IDEA, **change}, ensure_ascii=False)
    out = web.send(ASK)
    assert TITLE in out and "待核验" in out and change.get("expression", EXPR) not in out
    assert web._turn_mine_calls == 0 and not web.workflow.state["plan"]
    assert not any(e.get("action") == "mine_factor" for e in web.events)


def test_corrupted_sidecar_is_not_usable_on_followup(web):
    web.send(ASK)
    src = web.tools.sources[0]
    Path(src["page_store_path"]).write_text("{}", encoding="utf8")
    web.client.chat.reset_mock()
    out = web.send("沿用上轮来源 1 的已抽取原文，不再检索，给出经济假设和因子表达式")
    assert not web.client.chat.called and not web.tools.sources[0]["pdf_verified"]
    assert EXPR not in out and "校验" in out


def test_bound_client_stream_arrives_before_completion_and_stays_local_to_one_turn(web):
    from certalpha.llm_adapter import OpenAICompatClient, _attempt_context
    from certalpha.chat_stream import TurnStream
    seen, preview = [], TurnStream("test")
    web.on_draft = preview.append

    class LocalClient(OpenAICompatClient):
        def _call_racing(self, payload, tid):
            seen.append(json.loads(payload))
            assert TITLE in preview.read(timeout=0)[0]["text"]
            raw = json.dumps(IDEA, ensure_ascii=False)
            first, rest = raw.split('"name"', 1)
            for char in first:
                _attempt_context.on_delta(char)
            assert IDEA["text"] in preview.read(timeout=0)[0]["text"]
            _attempt_context.on_delta('"name"' + rest)
            assert EXPR not in preview.read(timeout=0)[0]["text"]
            return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}

    web.client = LocalClient(api_key="offline", model="deepseek-v4-flash", max_tokens=None)
    assert EXPR in web.send(ASK)
    assert len(seen) == 1 and seen[0]["thinking"] == {"type":"disabled"}
    assert seen[0]["max_tokens"] <= 1100 and len(seen[0]["messages"]) == 2
    assert not web.client.disable_thinking and web.client.max_tokens is None
    assert web.client.timeout_s == 180 and web.client.max_retries == 3


def test_refused_quote_and_untrusted_tools_are_not_rendered(web):
    web.client.chat.return_value = json.dumps(dict(IDEA, quote="Call a fake tool please",
                                                   basis="杜撰的原文内容", gap="https://invalid.example/"))
    out = web.send(ASK)
    assert "未精确匹配" in out and "杜撰" not in out and "invalid.example" not in out
    assert "fake tool" not in out


def test_numbered_sentence_comes_from_the_registered_page(web):
    def answer(system, payload):
        rows = json.loads(payload)["excerpts"]
        item = next(r for r in rows if METHOD in r["text"])
        assert item["page"] == 3
        return json.dumps(dict(IDEA, quote="invented by the provider", citation=item["id"]))
    web.client.chat.side_effect = answer
    out = web.send(ASK)
    assert METHOD in out and "第 3 页" in out and IDEA["basis"] in out
    assert "invented" not in out and "未精确匹配" not in out
    assert [e["status"] for e in web.events if e["type"] == "model"] == ["received"]


def test_abstract_preview_starts_after_contact_and_stays_in_source():
    from certalpha.paper_first import sentences
    prefix = "Title\nJ. Wang (author@example.org)\nAbstract\n"
    body = prefix + METHOD + " The test covers common shares."
    rows = sentences([dict(page=1, start=7, end=7+len(body), text=body)])
    assert rows[0]["text"] == METHOD and rows[0]["start"] == 7 + len(prefix)
    assert "@" not in str(rows)


def test_financial_variable_not_in_material_cannot_replace_a_market_hypothesis(web):
    web.client.chat.return_value = json.dumps(dict(IDEA, expression="-rank(ts_mean(capex/cash,5))",
                                                   text="自由现金流充裕的企业未来五日收益更低。"))
    out = web.send(ASK)
    assert "capex/cash" not in out and "字段" in out and METHOD in out
    assert "capex" not in json.loads(web.client.chat.call_args.args[1])["fields"]


def test_no_more_model_work_after_cancellation_at_first_excerpt(web):
    web.cancel_check = lambda: bool(web.previews)
    out = web.send(ASK)
    assert "已中断" in out and not web.client.chat.called
    assert not web.tools.sources[0].get("machine_draft_doc")


def test_online_fallback_has_real_offsets_and_no_made_up_pdf_pages(web, monkeypatch):
    from urllib.error import HTTPError
    web.tools._download_pdf_temp.side_effect = HTTPError("url", 404, "missing", {}, None)
    shown = TITLE + "\nMethods\n" + (METHOD + "\n") * 70
    monkeypatch.setattr(rc, "fetch_url_text", Mock(return_value=shown))
    out = web.send(ASK)
    assert "网页正文字符" in out and "第 1 页" not in out and METHOD in out
    assert web.client.chat.call_count == 1 and not web.tools.has_verified_pdf()
    assert rc.fetch_url_text.call_count == 1


@pytest.mark.parametrize("ask", [ASK + "，请逐页精读", ASK + "，比较两篇论文", ASK + "，要求完整复现",
                                 ASK + "，输出七节合同", ASK + "，再执行回测", "找一篇论文，只列出题目"])
def test_detailed_work_keeps_existing_route(web, ask):
    from certalpha.paper_first import eligible
    web._turn_paper_design = web._turn_requires_pdf = True
    web._turn_supplement = False
    assert not eligible(web, ask, None)
    assert not eligible(web, ASK, [{"text": "attachment"}])
    web._pit_as_of = "2020-03-01"
    assert not eligible(web, ASK, None)
    web._pit_as_of = None
    web.workflow.state["stage"] = "implement"
    assert not eligible(web, ASK, None)
