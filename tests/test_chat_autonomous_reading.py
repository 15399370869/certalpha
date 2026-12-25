"""Offline research chat behavior. Do not make network or paid calls."""
from __future__ import annotations
import json
from unittest.mock import Mock
import pytest

from certalpha import research_chat as rc
from certalpha import chat_progress as progress
from certalpha import paper_online as online

AID = "2403.11111v1"
URL = "https://arxiv.org/html/" + AID
TITLE = "Daily stock returns in the Chinese A-share market"
ABSTRACT = "We examine how daily returns change among A-share firms in Shanghai over two decades."
BODY = TITLE + "\n1 Introduction\n" + "".join(
    f"Sample {i} of daily returns and market capitalization covers Shanghai companies. " for i in range(150))
SKILL = f"1. {TITLE}\n ID: {AID} | Published: 2024-03-01\n Categories: q-fin.ST\n Abstract: {ABSTRACT}\n"
SEARCH = {"action": "search_papers", "query": "China A-shares daily returns"}
ASK = "阅读一篇A股日频论文，不用下载"


@pytest.fixture
def session(tmp_path, monkeypatch):
    bridge = Mock()
    bridge.run_script.return_value = SKILL
    bridge.skills_prompt.return_value = ""
    cs = rc.ChatSession(Mock(), bridge=bridge, notes_dir=str(tmp_path), verbose=False)
    cs.events = []
    cs.on_event = cs.events.append
    cs.read = Mock(return_value=BODY)
    monkeypatch.setattr(rc, "fetch_url_text", cs.read)
    cs.tools._download_pdf_temp = Mock(side_effect=AssertionError("no PDF requested"))
    return cs


def run(cs, user, *cmds):
    cs.client.chat.side_effect = [json.dumps(c, ensure_ascii=False) for c in cmds]
    return cs.send(user)


def reply(text, **args):
    return dict(action="reply", text=text, **args)


@pytest.mark.parametrize("question", ["论文中的横截面回归是什么意思？", "写论文时怎样区分经济假设和统计假设？",
                                      "OpenAlex 和 arXiv 有什么区别？", "怎样写论文的引言？"])
def test_explanations_do_not_require_a_research_protocol(session, question):
    assert run(session, question, reply("先看问题。")) == "先看问题。"
    prompt = session.client.chat.call_args.args[0]
    assert "固定使用以下七个小节" not in prompt and "必须包含「📎 文章链接」" not in prompt
    session.tools.bridge.run_script.assert_not_called()


def test_abstract_provides_grounded_answer_when_html_unavailable(session):
    session.read.side_effect = TimeoutError("timed out")
    answer = run(session, ASK, SEARCH, reply("研究上海市场的日收益率变化，具体估计参数未知。", basis="abstract"))
    assert "上海市场" in answer and "摘要" in answer and "[1]" in answer and "未" in answer
    assert not session.tools.has_readable_paper_text()
    session.tools._download_pdf_temp.assert_not_called()


def test_unlabelled_full_text_claim_falls_back_to_real_abstract(session):
    session.read.return_value = "short"
    bad = reply("已经精读全文，论文证明收益翻倍。", basis="abstract")
    answer = run(session, ASK, SEARCH, bad, bad)
    assert "翻倍" not in answer and ABSTRACT in answer and "摘要" in answer


def test_when_full_text_explicitly_required_do_not_use_abstract(session):
    session.read.return_value = "short"
    abstract = reply("有一个上海样本。", basis="abstract")
    out = run(session, ASK + "，必须读到全文，不接受摘要", SEARCH, abstract, abstract)
    assert "有一个上海样本" not in out and "正文" in out


def test_followup_can_recover_same_paper_not_switch_to_random(session):
    session.read.side_effect = [TimeoutError(), BODY]
    run(session, ASK, SEARCH, reply("依据摘要可知研究日收益率。", basis="abstract"))
    out = run(session, "继续读来源 1，补查一下原文方法", {"action": "search_papers", "query": "bitcoin"},
              reply("本轮看到了样本。"))
    assert "本轮看到了" in out
    assert [c.args[0] for c in session.read.call_args_list] == [URL, URL]
    assert session.tools.bridge.run_script.call_count == 1
    assert len(session.tools.sources) == 1 and session.tools.sources[0]["last_read"]


def test_unsupported_read_action_can_recover_in_main_chat(session):
    text = run(session, "看看可以查到哪些项目信息", {"action":"lookup_project_index"},
               {"action":"list_skills"}, reply("已经查看了可用方法。"))
    assert "已经查看" in text and session.tools.bridge.list_skills.called


def test_search_log_preserves_skipped_rows_and_offline_failures(session):
    session.tools.bridge.run_script.return_value += (
        f"2. {TITLE}\n ID: 2403.11111v2 | Published: 2024-03-07\n Categories: q-fin.ST\n Abstract: {ABSTRACT}\n"
        "3. Cryptocurrency daily returns\n ID: 2403.11112v2 | Published: 2024-03-07\n Abstract: Bitcoin\n")
    run(session, ASK, SEARCH, reply("看到了样本。"))
    logs = [e for e in session.events if e["type"] == "tool"]
    query, page = logs[:2]
    assert query["steps"] and any(r.get("duplicates") == 1 and r.get("mismatches") == 1 and
                                  r["candidates"] == 3 and r["accepted"] == 1 for r in query["steps"])
    assert any(r.get("provider") == "arXiv" for r in query["steps"])
    assert any(r.get("source") == 1 and r.get("characters") and r.get("mode") == "web"
               for r in page["steps"])
    assert "Sample 22" not in json.dumps(logs)
    assert "WEB_TEXT_EXCERPT" not in page["preview"]


def test_returned_steps_survive_history_without_secrets_or_reasoning(session):
    session.read.side_effect = TimeoutError("token=TOP_SECRET")
    run(session, ASK, dict(SEARCH,reasoning="PRIVATE_THOUGHT"),reply("根据摘要可知研究日收益率。", basis="abstract"))
    sess = {"status":"running","messages":[{"ts":"time"}]}
    progress.begin_progress(sess)
    for item in session.events:
        progress.record_progress(sess, item)
    rec = progress.snapshot_progress(sess)[-1]
    raw = json.dumps(rec, ensure_ascii=False)
    assert "超时" in raw and "摘要" in raw and "steps" in raw
    assert "PRIVATE_THOUGHT" not in raw and "TOP_SECRET" not in raw
    assert any(e.get("steps") for e in rec["events"])
