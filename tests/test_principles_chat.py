"""原理闸门 + Hermes 技能桥 + 对话式研究助手.

M  math_check 确定性数学检查(价格水平/窗口/复杂度/语法)
P  PrincipleGate(离线轨/在线批判/修订回路)
A  HypothesisAgent 生成端集成(修订一次成功/两次失败抛错)
H  HermesBridge(真实目录解析/脚本白名单/沙箱执行)
C  ChatSession(工具循环/精读概要落盘/引用防编造/HTML剥标签)
"""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.hermes_bridge import HermesBridge
from certalpha.principles import (MECHANISM_TAXONOMY, PrincipleGate,
                                  math_check)
from certalpha.llm_adapter import HypothesisAgent, ScriptedClient
from certalpha.research_chat import ChatSession, _TextScraper, fetch_url_text
from certalpha.spec import FactorSpec

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

def _spec(expr="rank(close / delay(close, 21) - 1)"):
    return FactorSpec(factor_id="f_x", hypothesis="h", economic_rationale="r",
                      expression=expr, params={"family": "momentum"})

# ---------- M: math_check ----------
check("M1 价格水平因子被拒(close-5)",
      any("价格水平" in i for i in math_check("close - 5")))
check("M2 合法比值+rank 通过",
      math_check("rank(close / delay(close, 21) - 1)") == [])
check("M3 窗口越界被拒(300)",
      any("越界" in i for i in math_check("ts_mean(close, 300)")))
check("M4 合法窗口通过(20)", math_check("ts_std(close, 20)") == [])
_deep = "rank(" * 8 + "close" + ")" * 8
check("M5 深度过大被拒(复杂度正则)",
      any("嵌套深度" in i for i in math_check(_deep)))
check("M6 语法错误被拒", any("语法" in i for i in math_check("rank(close")))
check("M7 机制归类表覆盖八类(+基本面定价)", len(MECHANISM_TAXONOMY) == 8)
check("M8 数据面板外变量被拦(buy1_volume 盘口字段)",
      any("buy1_volume" in i and "不存在的变量" in i
          for i in math_check("buy1_volume / (sell1_volume + 1e-9)")))
check("M9 白名单四变量通过(close/volume/high/low)",
      math_check("corr(close, volume, 10)") == [])

# ---------- P: PrincipleGate ----------
rep = PrincipleGate().check(_spec(), client=ScriptedClient([]))
check("P1 离线轨: 数学通过即放行, LLM批判留痕未执行",
      rep.ok and not rep.critic_used and rep.verdict == "pass_offline")
rep2 = PrincipleGate().check(_spec("close - 5"), client=None)
check("P2 数学违规: 离线也拦截", (not rep2.ok) and rep2.verdict == "revise")

class _FakeOnline:
    """带 model 属性的伪真客户端 → 触发 LLM 批判路径。"""
    model = "fake"
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
    def chat(self, system, user):
        self.calls += 1
        return self.replies.pop(0)

good_critique = json.dumps({"mechanism": "行为偏差", "alignment": 4,
                            "math_sanity": 4, "verdict": "pass",
                            "issues": []})
bad_critique = json.dumps({"mechanism": "不明", "alignment": 1,
                           "math_sanity": 2, "verdict": "revise",
                           "issues": ["假设与表达式方向不一致"]})

# ---------- A: 生成端集成 ----------
GOOD = json.dumps({"factor_id": "f_20260829_001", "hypothesis": "超跌反转",
                   "economic_rationale": "过度反应后修正",
                   "mechanism": "行为偏差",
                   "expression": "rank(close / delay(close, 21) - 1)",
                   "params": {"window": 21, "family": "reversal"},
                   "kb_docs": []})
BAD = json.dumps({"factor_id": "f_20260829_002", "hypothesis": "价格动量",
                  "economic_rationale": "r", "mechanism": "信息扩散",
                  "expression": "close - 5",
                  "params": {"family": "momentum"}, "kb_docs": []})
BADVAR = json.dumps({"factor_id": "f_20260829_003", "hypothesis": "挂单不平衡",
                     "economic_rationale": "微观结构", "mechanism": "微观结构",
                     "expression": "rank(buy1_volume / (sell1_volume + 1e-9))",
                     "params": {"family": "event"}, "kb_docs": []})

# 注意: FakeOnline 的调用序列 = [提案响应, (批判响应)*, 修订提案响应, ...]
agent = HypothesisAgent(client=_FakeOnline([BAD, GOOD, good_critique]))
spec = agent.propose([], seq=1, today="20260829")
check("A1 数学不合格触发一次修订并返回合格spec",
      spec.expression == "rank(close / delay(close, 21) - 1)"
      and agent.client.calls == 3)
check("A2 批判报告留痕 params['principle']",
      spec.params["principle"]["critic_used"] is True
      and spec.params["principle"]["mechanism"] == "行为偏差")

agent2 = HypothesisAgent(client=_FakeOnline([BAD, BAD, BAD]))
try:
    agent2.propose([], seq=1, today="20260829")
    check("A3 两轮修订后仍不合格 → 抛错(诚实计 propose_fail)", False)
except ValueError as e:
    check(f"A3 两轮修订后仍不合格 → 抛错({str(e)[:40]}...)",
          "仍不合格" in str(e) and "2次" in str(e))

agent3 = HypothesisAgent(client=_FakeOnline([GOOD, good_critique]))
s3 = agent3.propose([], seq=3, today="20260829")
check("A4 一次通过(提案+批判共2次调用)", agent3.client.calls == 2
      and [p for p in s3.validate() if "lookahead" not in p] == [])

# A5: 盘口字段表达式被确定性拦截, 第二次修订仍错, 第三次修正 → 成功(3提案+1批判)
agent5 = HypothesisAgent(client=_FakeOnline([BADVAR, BADVAR, GOOD, good_critique]))
s5 = agent5.propose([], seq=5, today="20260829")
check("A5 盘口变量两轮修订后收敛(共4次调用)",
      s5.expression == "rank(close / delay(close, 21) - 1)"
      and agent5.client.calls == 4)

# A6: 三次都提盘口字段 → 抛错且错误信息含确定性拦截原因
agent6 = HypothesisAgent(client=_FakeOnline([BADVAR, BADVAR, BADVAR]))
try:
    agent6.propose([], seq=6, today="20260829")
    check("A6 两轮修订仍用盘口变量 → 抛错", False)
except ValueError as e:
    check("A6 两轮修订仍用盘口变量 → 抛错",
          "仍不合格" in str(e) and "buy1_volume" in str(e))

# ---------- H: HermesBridge ----------
root = Path(_ca_path('CERTALPHA_HERMES_ROOT', r"\skills"))
if root.is_dir():
    bridge = HermesBridge().load()
    names = [n for n, _ in bridge.list_skills()]
    check(f"H1 真实技能库解析({len(names)}个技能)", len(names) > 0)
    check("H2 arxiv 技能含白名单脚本",
          "arxiv" in names
          and "scripts/search_arxiv.py" in bridge.get_skill("arxiv").scripts)
else:
    check("H1 真实技能库解析(跳过: 目录不存在)", True)
    check("H2 arxiv 技能含白名单脚本(跳过)", True)

try:
    bridge.run_script("arxiv", "../../evil.py", [])
    check("H3 白名单外脚本被拒", False)
except (ValueError, KeyError):
    check("H3 白名单外脚本被拒", True)

with tempfile.TemporaryDirectory() as td:
    sk = Path(td) / "demo"
    (sk / "scripts").mkdir(parents=True)
    (sk / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: \"测试技能\"\n---\n# 正文\n做测试",
        encoding="utf-8")
    (sk / "scripts" / "hello.py").write_text("print('ok-demo')",
                                             encoding="utf-8")
    b2 = HermesBridge(td).load()
    check("H4 临时技能解析+脚本沙箱执行",
          b2.get_skill("demo-skill").description == "测试技能"
          and "ok-demo" in b2.run_script("demo-skill", "scripts/hello.py"))
    out = b2.skills_prompt()
    check("H5 skills_prompt 注入清单", "demo-skill" in out)

# ---------- C: ChatSession(零网络) ----------
with tempfile.TemporaryDirectory() as td:
    session = ChatSession(client=None, notes_dir=td, verbose=False)

    def _stub_search(q, m=5):
        session.tools._register_source("2402.03300",
                                       "https://arxiv.org/abs/2402.03300",
                                       "AlphaAgent 论文", source_type="paper",
                                       pdf_url="https://arxiv.org/pdf/2402.03300")
        return "[2402.03300] AlphaAgent 论文\n  全文: https://arxiv.org/abs/2402.03300"

    def _stub_download(source=""):
        s = session.tools.sources[0]
        s.update({"pdf_name": "alphaagent.pdf", "pdf_sha256": "a" * 64,
                  "pdf_bytes": 4096, "pdf_verified": True,
                  "pdf_text_chars": 12000, "rag_doc": "papermine_alpha.md",
                  "evidence_level": "论文原文PDF已下载并校验（须核对页码与语境）"})
        return "[PDF 入库] status=verified_local\nSHA256: " + "a" * 64

    session.tools.search_papers = _stub_search
    session.tools.download_paper_pdf = _stub_download

    class _Scripted:
        def __init__(self, rs):
            self.rs = list(rs)
        def chat(self, s, u):
            return self.rs.pop(0)

    session.client = _Scripted([
        json.dumps({"action": "search_papers", "query": "alpha mining", "max": 3}),
        json.dumps({"action": "download_paper_pdf", "source": 1}),
        json.dumps({"action": "save_digest", "title": "AlphaAgent 精读",
                    "problem": "因子同质化", "method": "多智能体正则",
                    "evidence": "CSI500 五年 IC 稳定",
                    "conclusion": "抗衰减机制有效",
                    "factor_ideas": "AST 原创性正则下的低复杂度反转因子,"
                                    "机制: 行为偏差, rank 形式无量纲化",
                    "citations": [1]}),
        json.dumps({"action": "reply", "text": "精读完成, 已落盘。"}),
    ])
    reply = session.send("请检索并精读 AlphaAgent")
    mds = list(Path(td).glob("reading_notes_chat_*.md"))
    check("C1 工具循环: search→save_digest→reply, md 落盘",
          reply == "精读完成, 已落盘。" and len(mds) == 1)
    md = mds[0].read_text(encoding="utf-8")
    check("C2 精读概要含固定结构与真实引用",
          all(s in md for s in ["## 问题", "## 方法", "## 可挖掘因子方向",
                                "## 引用来源"])
          and "https://arxiv.org/abs/2402.03300" in md)
    blocked = session.tools.save_digest(
        "伪造引用测试", "p", "m", "e", "c", "f",
        citations=[9, "https://real.example/a"])
    check("C3 账本外引用不能生成精读文件",
          blocked.startswith("[精读未保存]")
          and len(list(Path(td).glob("reading_notes_chat_*.md"))) == 1)

html = "<html><head><style>x{}</style></head><body><p>因子挖掘正文</p>" \
       "<script>evil()</script><p>第二段</p></body></html>"
sc = _TextScraper()
sc.feed(html)
check("C4 HTML剥标签: 正文保留, script/style 剔除",
      "因子挖掘正文" in sc.parts and "第二段" in sc.parts
      and not any("evil" in p for p in sc.parts))

data_uri = "data:text/html;base64," + __import__("base64").b64encode(
    html.encode()).decode()
try:
    fetch_url_text(data_uri)
    check("C5 fetch_url 非http协议拒绝", False)
except Exception:
    check("C5 fetch_url 非http协议拒绝", True)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
# 出口挂死处置 (09-29): 全部断言已完成且汇总已打印, 但本文件会话/客户端残留
# 非 daemon 线程会让解释器退出阶段挂死 (run_all 记为 exit=-1 TIMEOUT 900s,
# 断言语义完全不变)。故 flush 后硬退, 与 09-27 smoke 停机先例一致。
sys.stdout.flush()
sys.stderr.flush()
_rc = 0 if all(ok for _, ok in results) else 1
os._exit(_rc)
