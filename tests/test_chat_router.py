"""AutoModelClient 模型链自动切换 + ChatSession 实时事件 (Hermes 风格对话).

R1 单模型失败自动切换链内下一个   R2 全链失败抛错(含分类错误)
R3 switch_log/current_model 留痕  R4 ChatSession on_event 工具+回复事件
R5 多轮会话记忆复用
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from certalpha.llm_adapter import AutoModelClient, _classify_llm_error
from certalpha.research_chat import ChatSession

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

def factory_stub(replies_by_model: dict[str, list]):
    """按模型名回放响应/异常的 client_factory(每个模型独立队列)。"""
    def build(model: str):
        class _C:
            def __init__(self):
                self.model = model
            def chat(self, system, user):
                item = replies_by_model[model].pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
        return _C()
    return build

# ---------- R1: 单模型失败自动切换 ----------
m1err = RuntimeError("HTTP Error 429: Too Many Requests")
chain = AutoModelClient(
    api_key="sk-test", models=["deepseek-chat", "deepseek-reasoner"],
    client_factory=factory_stub({
        "deepseek-chat": [m1err],
        "deepseek-reasoner": ['{"ok":true}'],
    }))
out = chain.chat("sys", "user")
check("R1 首模型失败自动切换到链内下一个", out == '{"ok":true}'
      and chain.current_model == "deepseek-reasoner")
check("R1b switch_log 记录失败与切换",
      len(chain.switch_log) == 2 and "429" in chain.switch_log[0]
      and "自动切换" in chain.switch_log[1])

# ---------- R2: 全链失败 ----------
chain2 = AutoModelClient(
    api_key="sk-test", models=["m1", "m2"],
    client_factory=factory_stub({
        "m1": [RuntimeError("HTTP Error 401")],
        "m2": [TimeoutError("timed out")],
    }))
try:
    chain2.chat("s", "u")
    check("R2 全链失败抛错", False)
except RuntimeError as e:
    check(f"R2 全链失败抛错({str(e)[:36]}…)",
          "模型链全部失败" in str(e) and "401" in str(e) and "超时" in str(e))

# ---------- R3: 留痕与回调 ----------
switches: list[str] = []
chain3 = AutoModelClient(
    api_key="sk-test", models=["m1", "m2"],
    client_factory=factory_stub({
        "m1": [RuntimeError("HTTP Error 401")],
        "m2": ["ok1", "ok2"],
    }), on_switch=switches.append)
chain3.chat("s", "u")
chain3.chat("s", "u")
check("R3 第二次调用继续用切换后的模型(不再切)",
      chain3.current_model == "m2" and len(chain3.switch_log) == 2
      and len(switches) == 2)

# ---------- R4: ChatSession on_event ----------
events: list[dict] = []

class _Scripted:
    def __init__(self, rs):
        self.rs = list(rs)
    def chat(self, s, u):
        return self.rs.pop(0)

with __import__("tempfile").TemporaryDirectory() as td:
    session = ChatSession(client=None, notes_dir=td, verbose=False,
                          on_event=events.append)

    def _stub_search(q, m=5):
        session.tools._register_source("2402.03300",
                                       "https://arxiv.org/abs/2402.03300",
                                       "Test Paper")
        return "[2402.03300] Test Paper"

    session.tools.search_papers = _stub_search
    session.client = _Scripted([
        json.dumps({"action": "search_papers", "query": "alpha"}),
        json.dumps({"action": "reply", "text": "检索完成"}),
    ])
    reply = session.send("请检索 alpha")
    # Tool-start receipts precede observations; include them in the contract.
    starts = [e for e in events if e['type'] == 'tool_start']
    check('R4a 工具执行前发出开始记录', bool(starts) and starts[0]['action'] == 'search_papers')
    events = [e for e in events if e['type'] != 'tool_start']
    # 新契约: 爬取类工具成功后额外回显 sources 事件(文章链接, 确定性不依赖模型)
    check("R4 on_event 收到 tool+sources+reply 三类事件",
          reply == "检索完成" and len(events) == 3
          and events[0]["type"] == "tool" and events[0]["action"] == "search_papers"
          and events[0]["ok"] is True and "dur_ms" in events[0]
          and events[1]["type"] == "sources"
          and events[1]["items"][0]["n"] == 1
          and events[1]["items"][0]["title"] == "Test Paper"
          and events[1]["items"][0]["url"] == "https://arxiv.org/abs/2402.03300"
          and "evidence_level" in events[1]["items"][0]
          and events[2] == {"type": "reply", "text": "检索完成"})

    # ---------- R5: 多轮会话记忆复用 ----------
    session.client = _Scripted([
        json.dumps({"action": "reply", "text": "我们刚才聊到 alpha 检索"}),
    ])
    reply2 = session.send("继续")
    check("R5 同一 ChatSession 多轮共享记忆",
          reply2 == "我们刚才聊到 alpha 检索"
          and len(session.history) == 4)

    # ---------- R5b: 论文原文硬门禁 ----------
    guarded = ChatSession(client=_Scripted([
        json.dumps({"action": "reply", "text": "只看摘要也声称已精读"}),
        json.dumps({"action": "reply", "text": "再次绕过"}),
    ]), notes_dir=td, verbose=False)
    blocked = guarded.send("请精读论文并提出经济假设")
    check("R5b 未下载/校验 PDF 时禁止论文级结论",
          "未形成论文级结论" in blocked and "摘要替代原文" in blocked)

# ---------- R6: 错误分类 ----------
check("R6 错误分类(鉴权/限流/超时/模型不存在)",
      _classify_llm_error(RuntimeError("HTTP Error 401: Authorization")) == "鉴权失败"
      and _classify_llm_error(RuntimeError("HTTP Error 429")) == "限流"
      and _classify_llm_error(TimeoutError("connection timed out")) == "超时"
      and _classify_llm_error(RuntimeError("HTTP Error 404 Not Found")) == "模型不存在")

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
