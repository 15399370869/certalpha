"""AI 对话真实预筛回合守卫回归。

M1 当前用户未显式命名时，模型不能启动 mine_factor；
M2 即便模型排队第二次 mine_factor，首个 rejected 结果也必须强制收口；
M3 模型提交名称必须与当前用户明确名称逐字匹配。
M4 严格确认须由当前消息明确授权，不能由预筛历史自动推断。
全部为 stub，不启动真实回测、不写生产台账。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.research_chat import ChatSession  # noqa: E402


RESULTS = []


def check(name, ok, note=""):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f" | {note}" if note else ""))


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, _system, _user):
        self.calls += 1
        return self.replies.pop(0)


def rejected_result():
    from certalpha.mine_receipt import MineFactorReceipt
    return MineFactorReceipt("completed", "rejected", "chat_abcd1234", (), "独立展示文案")



# M1: LLM 自造名称 / 用户没写名称 → 不得执行。
c1 = ScriptedClient([json.dumps({"action": "mine_factor", "name": "模型自造名",
                                  "expression": "rank(close)"}, ensure_ascii=False)])
s1 = ChatSession(c1, verbose=False)
called1 = []
s1.tools.mine_factor = lambda *a, **k: called1.append((a, k)) or rejected_result()
out1 = s1.send("请测试这个候选表达式 rank(close)")
check("M1 无用户显式名称时不执行真实预筛",
      not called1 and "未启动预筛" in out1 and c1.calls == 1, out1[:100])

# M2: 第一条真实预筛被拒后，即使模型排队了第二次工具调用，也必须只运行一次并收口。
c2 = ScriptedClient([
    json.dumps({"action": "mine_factor", "name": "量价守卫",
                "expression": "rank(close)"}, ensure_ascii=False),
    json.dumps({"action": "mine_factor", "name": "量价守卫",
                "expression": "rank(volume)"}, ensure_ascii=False),
])
s2 = ChatSession(c2, verbose=False)
called2 = []
s2.tools.mine_factor = lambda *a, **k: called2.append((a, k)) or rejected_result()
out2 = s2.send("名称：量价守卫；请测试 rank(close)")
check("M2 rejected 后同轮不自动试第二个候选",
      len(called2) == 1 and "不会继续测试其他候选" in out2 and c2.calls == 1,
      f"mine={len(called2)} llm={c2.calls}")

# M3: 不能拿用户当前授权名称 A 去执行模型擅自替换成 B 的候选。
c3 = ScriptedClient([json.dumps({"action": "mine_factor", "name": "名称B",
                                  "expression": "rank(close)"}, ensure_ascii=False)])
s3 = ChatSession(c3, verbose=False)
called3 = []
s3.tools.mine_factor = lambda *a, **k: called3.append((a, k)) or rejected_result()
out3 = s3.send("命名为 名称A，请测试 rank(close)")
check("M3 模型名称与用户本轮授权不一致时拒绝执行",
      not called3 and "没有匹配" in out3 and c3.calls == 1, out3[:100])

# M4: 即便模型请求 confirm，只有名称、没有“运行严格确认”也不可执行。
c4 = ScriptedClient([json.dumps({"action": "mine_factor", "name": "量价守卫",
                                  "expression": "rank(close)", "mode": "confirm"}, ensure_ascii=False)])
s4 = ChatSession(c4, verbose=False)
called4 = []
s4.tools.mine_factor = lambda *a, **k: called4.append((a, k)) or rejected_result()
out4 = s4.send("名称：量价守卫；请继续处理这个候选")
check("M4 严格确认缺少当前明确授权时拒绝执行",
      not called4 and "未启动严格确认" in out4 and c4.calls == 1, out4[:100])

print(f"\n== 汇总: {sum(RESULTS)} / {len(RESULTS)} ==")
sys.exit(0 if all(RESULTS) else 1)
