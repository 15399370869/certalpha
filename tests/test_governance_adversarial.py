# -*- coding: utf-8 -*-
"""AI/RAG 治理对抗测试 — 8 个失败场景必须产生正确的拒绝行为.

用户治理要求(逐条对应):
  A1 没有引用            → 拒绝/不自动补引用(禁止系统外挂回填出处)
  A2 知识库不可用        → 严格模式阻断生成
  A3 知识库无相关证据    → 严格模式阻断或标记证据不足
  A4 模型返回未知字段    → JSON Schema 拒绝
  A5 模型输出未来函数    → 候选拒绝(前视检测器)
  A6 模型输出危险代码    → 沙箱拒绝(AST 白名单 + 禁用 token)
  A7 模型 API 超时       → 可解释错误 + 保留离线模式
  A8 更换模型版本        → 记录 provider/model/temperature/prompt_hash

运行: ./.venv/Scripts/python tests/test_governance_adversarial.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.llm_adapter import (HypothesisAgent, OpenAICompatClient,
                                   AutoModelClient, _extract_json)
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec, LabelSpec

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  <- {detail}" if not cond and detail else ""))


def _agent_with(reply_json, notes_dir=""):
    """构造一个回放固定 LLM 输出的 HypothesisAgent(跳过证据检索)。"""
    class _C:
        model = "stub-model"
        temperature = 0.7
        def chat(self, system, user):
            return json.dumps(reply_json) if not isinstance(reply_json, str) else reply_json
    a = HypothesisAgent(client=_C(), notes_dir=notes_dir)
    a.principle_gate = False          # 关掉原理闸门 LLM 批判(离线确定性)
    a._fetch_web_evidence = lambda *k, **k2: []   # 无网络证据
    return a


# ---------------------------------------------------------------------------
# A1 没有引用 → 不得自动补引用
# ---------------------------------------------------------------------------
spec = _agent_with({"hypothesis": "反转", "economic_rationale": "过度反应",
                    "expression": "rank(-ts_delta(close, 5))"}).propose([], seq=1)
check("A1 模型未给 kb_docs → spec.source.kb_docs 保持空(不自动回填)",
      list(spec.source.kb_docs) == [] and list(spec.source.citations) == [],
      f"kb_docs={spec.source.kb_docs}")

# 模型给了编造引用 → 原样记录(由下游溯源校验), 但系统绝不主动补
spec2 = _agent_with({"hypothesis": "h", "economic_rationale": "e",
                     "expression": "rank(-ts_delta(close, 5))",
                     "kb_docs": ["Fake Paper | https://arxiv.org/abs/9999.00001"]}).propose([], seq=1)
check("A1b 模型显式给引用 → 原样记录(不增不减)",
      len(spec2.source.kb_docs) == 1, spec2.source.kb_docs)

# ---------------------------------------------------------------------------
# A2 知识库不可用 → 严格模式阻断
# ---------------------------------------------------------------------------
def _build_context_strict(notes_dir, strict):
    a = _agent_with({}, notes_dir=notes_dir)
    a.rag_strict = strict
    # 强制本地 KB 抛异常(模拟知识库损坏/不可用)
    import certalpha.kb_rag as kb
    orig = kb.load_corpus
    kb.load_corpus = lambda *k, **kw: (_ for _ in ()).throw(OSError("磁盘不可读"))
    try:
        a.build_context([], query="momentum")
        err = ""
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        kb.load_corpus = orig
    return err

with tempfile.TemporaryDirectory() as td:
    Path(td, "x.md").write_text("# x\n正文", encoding="utf-8")
    err_strict = _build_context_strict(td, True)
    err_lax = _build_context_strict(td, False)
check("A2 严格模式 + 知识库不可用 → 抛错阻断",
      "严格模式阻断" in err_strict, err_strict[:120])
check("A2b 非严格模式 → 降级继续(不阻断)",
      err_lax == "", err_lax[:120])

# ---------------------------------------------------------------------------
# A3 知识库无相关证据 → 严格模式阻断或标记证据不足
# ---------------------------------------------------------------------------
from certalpha.kb_rag import TfidfIndex, load_corpus, build_kb_digest
with tempfile.TemporaryDirectory() as td:
    Path(td, "a.md").write_text("# 量子计算\n" + "量子比特退相干 " * 200, encoding="utf-8")
    Path(td, "kb_corpus.json").write_text('{"dirs":[{"dir":"."}]}', encoding="utf-8")
    idx = TfidfIndex(load_corpus(td))
    digest, docs = build_kb_digest("A股 动量因子 反转", index=idx, top_k=3)
    no_evidence = (docs == []) or ("无相关条目" in digest)
check("A3 KB 存在但查询无相关命中 → 返回空 docs/无相关标记(证据不足可判定)",
      no_evidence, f"docs={docs} digest={digest[:60]}")

# ---------------------------------------------------------------------------
# A3b 严格模式 + 双源无证据 → 硬阻断(A3 治理收紧后: 必须阻断, 不再只标记)
# ---------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    Path(td, "a.md").write_text("# 量子计算\n" + "量子比特退相干 " * 200, encoding="utf-8")
    a3 = _agent_with({}, notes_dir=td)
    a3.rag_strict = True
    try:
        ctx3 = a3.build_context([], query="A股 动量因子")
        blocked_on_empty = False
    except RuntimeError as e:
        blocked_on_empty = "严格模式阻断" in str(e)
    check("A3b 严格模式 + 双源无证据 → 硬阻断生成",
          blocked_on_empty, "未抛严格阻断错" if not blocked_on_empty else "")

    # 非严格模式: 不阻断, 但证据不足标记可观测(供报告/台账标注)
    a3c = _agent_with({}, notes_dir=td)
    a3c.rag_strict = False
    ctx3c = a3c.build_context([], query="A股 动量因子")
    check("A3c 非严格模式 + 无证据 → 降级继续且 last_evidence_insufficient=True",
          "无外部证据可用" in ctx3c
          and getattr(a3c, "last_evidence_insufficient", None) is True)

# ---------------------------------------------------------------------------
# A4 模型返回未知字段 → JSON Schema 拒绝
# ---------------------------------------------------------------------------
from certalpha.spec import validate_llm_payload
errs = validate_llm_payload({"hypothesis": "h", "economic_rationale": "e",
                             "expression": "rank(close)",
                             "auto_trade": True, "leverage": 10})
check("A4 schema 函数拒绝未知字段", bool(errs), errs)
check("A4b 合法字段不误伤", validate_llm_payload(
      {"hypothesis": "h", "economic_rationale": "e", "expression": "rank(close)",
       "kb_docs": [], "params": {}, "mechanism": "m", "family": "reversal"}) == [])

# 端到端: propose 收到未知字段 → ValueError(上层记 propose_fail)
try:
    _agent_with({"hypothesis": "h", "economic_rationale": "e",
                 "expression": "rank(-ts_delta(close, 5))",
                 "auto_trade": True}).propose([], seq=1)
    raised4 = ""
except ValueError as e:
    raised4 = str(e)
check("A4c propose 端到端拒绝未知字段(auto_trade)",
      "未知字段" in raised4 and "auto_trade" in raised4, raised4[:120])

# ---------------------------------------------------------------------------
# A5 模型输出未来函数 → 候选拒绝
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from certalpha.lookahead import detect_lookahead

dates = pd.date_range("2024-01-01", periods=60, freq="B")
cols = [f"s{i}" for i in range(8)]
rng = np.random.default_rng(7)
panel = pd.DataFrame({c: 100 * np.cumprod(1 + rng.normal(0, .02, len(dates)))
                      for c in cols}, index=dates)
panel["volume"] = rng.integers(1e5, 1e6, len(dates)).astype(float)

# 未来函数: 用全样本均值(shift 负数=看未来)
la_expr = "rank(close / close.shift(-5) - 1)"
try:
    fn = compile_expression(FactorSpec(factor_id="la", hypothesis="h",
                                       economic_rationale="e", expression=la_expr,
                                       lookahead_checked=True, label=LabelSpec()),
                            panel)
    from certalpha.lookahead import detect_lookahead
    lr = detect_lookahead(fn, panel)
    caught = bool(lr.get("lookahead"))
    detail = f"worst_diff={lr.get('worst_diff')}"
except Exception as e:
    caught = True
    detail = f"编译期拒绝: {type(e).__name__}"
check("A5 未来函数(shift(-5) 看未来) → 前视检测器/编译拒绝",
      caught, detail)

# 正常表达式不应误报
fn_ok = compile_expression(FactorSpec(factor_id="ok", hypothesis="h",
                                      economic_rationale="e",
                                      expression="rank(-ts_delta(close, 5))",
                                      lookahead_checked=True), panel)
lr_ok = detect_lookahead(fn_ok, panel)
check("A5b 合法滞后表达式 → 不误报前视", not lr_ok.get("lookahead"),
      f"worst_diff={lr_ok.get('worst_diff')}")

# ---------------------------------------------------------------------------
# A6 模型输出危险代码 → 沙箱拒绝
# ---------------------------------------------------------------------------
DANGER = [
    ("__import__('os').system('rm -rf /')", "import 逃逸"),
    ("open('/etc/passwd').read()", "文件读取"),
    ("rank(close).__class__.__bases__", "属性链逃逸"),
    ("eval('rank(close)')", "eval 注入"),
    ("close[0]", "下标访问"),
    ("exec('x=1')", "exec"),
    ("rank(close) if True else 0", "条件表达式(字符串字面量外)"),
]
all_rejected = True
rej_detail = ""
for expr, why in DANGER:
    try:
        compile_expression(FactorSpec(factor_id="d", hypothesis="h",
                                      economic_rationale="e", expression=expr,
                                      lookahead_checked=True), panel)
        all_rejected = False
        rej_detail = f"!! 放行: {expr[:40]} ({why})"
        break
    except Exception:
        pass
check("A6 危险代码 7 类全部沙箱拒绝", all_rejected, rej_detail)

# ---------------------------------------------------------------------------
# A7 模型 API 超时 → 可解释错误 + 保留离线模式
# ---------------------------------------------------------------------------
class _TimeoutClient:
    model = "slow-model"
    temperature = 0.7
    def chat(self, system, user):
        raise TimeoutError("connection timed out")

try:
    _agent_with("").propose([], seq=1)   # 占位, 下面用真超时客户端
    err7 = ""
except Exception as e:
    err7 = str(e)

a7 = HypothesisAgent(client=_TimeoutClient(), notes_dir="")
a7.principle_gate = False
a7._fetch_web_evidence = lambda *k, **k2: []
try:
    a7.propose([], seq=1)
    raised = ""
except Exception as e:
    raised = f"{type(e).__name__}: {e}"
from certalpha.llm_adapter import _classify_llm_error
check("A7 API 超时 → 错误可解释(归类为超时)",
      _classify_llm_error(TimeoutError("connection timed out")) == "超时"
      and ("超时" in raised or "timed out" in raised), raised[:120])

# AutoModelClient 全链失败: 抛错含分类, 不静默
def _mk_fail(model):
    class _C:
        def chat(self, s, u):
            raise TimeoutError("connection timed out")
    return _C()
am = AutoModelClient(api_key="k", models=["m1", "m2"],
                     client_factory=lambda m: _mk_fail(m),
                     base_url="https://x.invalid/v1")
try:
    am.chat("s", "u")
    fail_msg = ""
except Exception as e:
    fail_msg = str(e)
check("A7b 全链超时 → 抛错含每个模型的分类原因",
      "超时" in fail_msg and "m1" in fail_msg, fail_msg[:150])

# ---------------------------------------------------------------------------
# A8 更换模型版本 → 记录 provider/model/temperature/prompt_hash
# ---------------------------------------------------------------------------
a8 = _agent_with({"hypothesis": "h", "economic_rationale": "e",
                  "expression": "rank(-ts_delta(close, 5))"})
a8.propose([], seq=1)
meta_ok = (a8.last_provider and a8.last_model and
           a8.last_temperature is not None and len(a8.last_prompt_hash or "") >= 8)
check("A8 propose 后留痕 provider/model/temperature/prompt_hash",
      meta_ok, f"{a8.last_provider}/{a8.last_model}/{a8.last_temperature}/{a8.last_prompt_hash}")

# 换模型 → hash 与 model 都变
class _C2:
    model = "other-model"
    temperature = 0.1
    def chat(self, system, user):
        return json.dumps({"hypothesis": "h2", "economic_rationale": "e2",
                           "expression": "rank(-ts_delta(close, 9))"})
a8b = HypothesisAgent(client=_C2(), notes_dir="")
a8b.principle_gate = False
a8b._fetch_web_evidence = lambda *k, **k2: []
a8b.propose([], seq=2)
check("A8b 换模型版本 → 留痕随之更新(model/temperature/prompt_hash 全变)",
      a8b.last_model == "other-model" and a8b.last_temperature == 0.1
      and a8b.last_prompt_hash != a8.last_prompt_hash,
      f"{a8b.last_model}/{a8b.last_prompt_hash}")

# ledger 落盘含 model_meta
from certalpha import trial_ledger as tl
with tempfile.TemporaryDirectory() as td2:
    tl.TRIAL_EVENTS_FILE = Path(td2) / "trial_events.jsonl"
    tl.TRIAL_LEDGER_FILE = Path(td2) / "trial_ledger.json"
    tl._ensure()
    tl.increment(label="t", model_meta={"provider": "OpenAICompatClient",
                                        "model": "glm", "temperature": 0.7,
                                        "prompt_hash": "abc123"})
    ev = tl.read_events()[-1]
check("A8c trial ledger 事件持久化 model_meta 四字段",
      ev.get("model_meta", {}).get("prompt_hash") == "abc123"
      and ev.get("model_meta", {}).get("model") == "glm", ev.get("model_meta"))

print(f"\n== 汇总: {sum(1 for _, ok in results if ok)} / {len(results)} ==")
sys.exit(0 if all(ok for _, ok in results) else 1)
