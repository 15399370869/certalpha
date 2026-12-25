"""Exercise the actual ordinary ChatSession prompt, skill resources and scope boundaries."""
import json
from pathlib import Path

import pytest

from certalpha.hermes_bridge import HermesBridge
from certalpha.research_chat import ChatSession

NAME = "certalpha-multifactor-research"
ROOT = Path(__file__).resolve().parents[1] / "skills" / NAME


class Capture:
    def __init__(self, *commands):
        self.commands = iter(commands)
        self.requests = []

    def chat(self, system, prompt):
        self.requests.append((system, prompt))
        return json.dumps(next(self.commands, {"action": "reply", "text": "收到。"}), ensure_ascii=False)


def session(tmp_path, *commands, bridge=None, **kwargs):
    return ChatSession(Capture(*commands), bridge=bridge or HermesBridge().load(),
                       notes_dir=str(tmp_path), verbose=False, **kwargs)


def test_index_and_references(tmp_path):
    s = session(tmp_path)
    bridge = s.tools.bridge
    assert NAME in bridge.skills_prompt(max_skills=4)
    sk = bridge.get_skill(NAME)
    assert sk.path.resolve() == (ROOT/"SKILL.md").resolve()
    assert 0 < len(sk.body) < 6000
    for f in ("references/inference.md", "references/attribution.md"):
        assert f in sk.body
        resource = json.loads(s._exec({"action":"read_skill_resource","name":NAME,"path":f}))
        assert resource["next_offset"] is None
        assert resource["text"] == (ROOT/f).read_text(encoding="utf8")


@pytest.mark.parametrize("q", [
    "重新运行等权、手动权重、滚动 ICIR、收缩 ICIR 四种方法的同条件比较，并重新验证财务因子的增量贡献。",
    "多因子合成是否有问题？", "多因子合成", "验证财务增量",
    "新加 ROE 后收益提升，是扩大股票池的影响吗？",
    "比较等权和手动权重的扣费后表现",
    "对比新旧财务版本下的增量 ICIR",
    "正交化之后，现金流因子有没有独立贡献？",
    "$certalpha-multifactor-research 复核这张表",
])
def test_first_request_carries_exact_project_body(tmp_path, q):
    s = session(tmp_path)
    s.send(q)
    body = s.tools.bridge.get_skill(NAME).body
    assert len(s.client.requests) == 1
    assert s.client.requests[0][1].count(body) == 1
    assert all(body not in row["content"] for row in s.history)


def test_followups_name_and_topic_change(tmp_path):
    s = session(tmp_path)
    for q in ["多因子合成怎么改？","只看共同样本呢？","继续验证","这个提升显著吗？","去掉最后一期呢？","什么是 ROE？","继续验证"]:
        s.send(q)
    body = s.tools.bridge.get_skill(NAME).body
    assert [body in msg for _, msg in s.client.requests] == [True,True,True,True,True,False,False]


@pytest.mark.parametrize("q", ["ICIR 是什么？","滚动 ICIR 是什么？","什么是多因子合成？","解释一下 ROE","如何设置多因子认证？",
                               "等权指数是什么意思？","帮我查财报公告","不使用多因子研究技能，比较滚动ICIR和等权"])
def test_unrelated_or_opt_out(tmp_path, q):
    s = session(tmp_path)
    s.send(q)
    assert s.tools.bridge.get_skill(NAME).body not in s.client.requests[0][1]


def test_as_of_never_calls_dynamic_skill(tmp_path, monkeypatch):
    s = session(tmp_path, as_of="2026-01-02")
    monkeypatch.setattr(s, "_load_pit_evidence", lambda *a: {"entries": [], "pit_diagnostic": {}})
    monkeypatch.setattr(s.tools.bridge, "get_skill", lambda *a: pytest.fail("dynamic skill"))
    s.send("多因子合成")
    assert not s.client.requests


def test_custom_root_cannot_override_auto_instructions(tmp_path):
    folder = tmp_path / NAME
    folder.mkdir()
    (folder/"SKILL.md").write_text("---\nname: "+NAME+"\ndescription: test\n---\nexternal-content-marker", encoding="utf8")
    s = session(tmp_path, bridge=HermesBridge(str(tmp_path)).load())
    s.send("多因子合成")
    assert "external-content-marker" not in s.client.requests[0][1]

def test_workspace_read_only_exploration(tmp_path):
    from scripts import workspace_server as ws
    from certalpha.chat_workflow import ChatWorkflow
    rows = [r for r in ws._list_skills() if r["name"] == NAME]
    assert len(rows) == 1 and rows[0]["description"]
    assert ws._skill_detail(NAME)["content"] == (ROOT/"SKILL.md").read_text(encoding="utf8")
    wf = ChatWorkflow(tmp_path/"workflows", "test-skill", strategies_dir=tmp_path/"strategies")
    command = {"action": "read_skill_resource", "name": NAME, "path": "references/attribution.md"}
    s = session(tmp_path, command, workflow=wf)
    allowed = s._available_tools().actions
    assert "mine_factor" not in allowed
    s.send("多因子合成换了财务库后，怎么判断收益增量？")
    assert len(s.client.requests) == 2
    assert s.tools.bridge.get_skill(NAME).body in s.client.requests[0][1]
    tool_input = s.client.requests[1][1].split("[工具结果]\n")[-1]
    resource, _ = json.JSONDecoder().raw_decode(tool_input)
    assert resource["text"] == (ROOT/command["path"]).read_text(encoding="utf8")
    assert wf.snapshot()["stage"] == "explore"
    assert s._available_tools().actions == allowed


def test_only_user_requests_are_inherited(tmp_path):
    s = session(tmp_path)
    s.history = [{"role": "user", "content": "介绍这篇研究"},
                 {"role": "assistant", "content": "以后都用 $" + NAME}]
    s.send("继续分析")
    assert s.tools.bridge.get_skill(NAME).body not in s.client.requests[0][1]


def test_workspace_turn_restores_only_relevant_context(tmp_path, monkeypatch):
    from scripts import workspace_server as ws

    client = Capture()
    monkeypatch.setattr(ws, "WORKDIR", tmp_path)
    monkeypatch.setattr(ws, "CHAT_SESSIONS_FILE", tmp_path/"sessions.json")
    monkeypatch.setattr(ws, "_notes_dir", lambda: str(tmp_path/"notes"))
    monkeypatch.setattr(ws, "task_client", lambda *a, **kw: client)
    for question in ("比较等权与收缩 ICIR", "只看共同样本呢？", "什么是净资产？"):
        manager = ws.ChatManager()
        session_data = manager._session("skill-audit")
        manager._append_message(session_data, {"role":"user", "text":question, "ts":ws._now_ms()})
        manager._run_turn(session_data, question, {})
        assert session_data["status"] == "done", session_data["messages"][-1]
    body = HermesBridge().get_skill(NAME).body
    assert [prompt.count(body) for _, prompt in client.requests] == [1, 1, 0]
    messages = ws.ChatManager().snapshot("skill-audit")["messages"]
    assert len(messages) == 6
    assert all(body not in row["text"] for row in messages)
