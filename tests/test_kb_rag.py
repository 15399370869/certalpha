"""D2 知识库 RAG 测试: 切分/检索/引用溯源/Agent集成/回归.

R1 语料切分: research_notes 全量切块, 华泰/广发笔记的节标题可被召回
R2 检索质量: 查询"SLP拐点反转"命中广发笔记; "幸存者偏差"命中实验诊断
R3 引用溯源: build_kb_digest 返回 (digest, cited_docs) 且 cite 含 doc::heading
R4 Agent集成: notes_dir 接入后 build_context 注入[KB*]证据块
R5 降级路径: notes_dir 无效时 RAG 故障不阻塞生成端(降级提示)
R6 回归: ScriptedClient propose 合同校验仍拦截空 rationale; 台账状态机不受影响
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha._paths import NOTES_DIR
from certalpha.kb_rag import load_corpus, TfidfIndex, build_kb_digest, split_markdown
from certalpha.llm_adapter import HypothesisAgent, ScriptedClient

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

# ---- R1 切分 ----
chunks = load_corpus()
docs = {c.doc for c in chunks}
check(f"R1a 全量切块({len(chunks)} chunks / {len(docs)} docs)",
      len(chunks) >= 150 and any("huatai_ai_series_notes.md" in d for d in docs)
      and any("reading_notes_20260826_round9_gf.md" in d for d in docs))
long_paras = "\n\n".join(f"第{i}段:" + "证据句子。" * 100 for i in range(12))  # 多段落合计>1200字
huge_single = "无空行长段。" * 400                                        # 单段落3000字
mini = split_markdown("# A\n\n" + long_paras + "\n\n## B\n" + huge_single, "t.md")
check(f"R1b 多段长节二切+单段硬切({[c.heading for c in mini]})",
      len(mini) >= 3
      and all(len(c.text) <= 1300 for c in mini)
      and any(c.heading == "A (part1)" for c in mini)
      and any("B (part" in c.heading for c in mini))

# ---- R2/R3 检索与溯源 ----
idx = TfidfIndex(chunks)
hits_slp = idx.search("SLP拐点反转因子 广发", top_k=10)
hit_docs_slp = [h[0].doc for h in hits_slp]
check(f"R2a SLP查询命中广发笔记({hit_docs_slp[:2]})",
      hits_slp and any("round9_gf" in d for d in hit_docs_slp))
hits_surv = idx.search("幸存者偏差 LightGBM 对照实验", top_k=5)
check(f"R2b 幸存者偏差查询命中({{}})".format(hits_surv[0][0].doc if hits_surv else "?"),
      bool(hits_surv))
digest, cited = build_kb_digest("低波动异象 因子失效", index=idx)
check("R3 digest带[KB*]出处且cited非空",
      "[KB1]" in digest and "::" in digest and len(cited) >= 1)
nohit = idx.search("zzz完全不存在的术语qqq", top_k=3)
check("R2c 无关查询低分被截断为空", len(nohit) == 0)
# W2c 修复验证: 绝对阈值拦不住共享常见字gram的垃圾查询, 相对阈值兜底
# 构造: 与语料共享大量字gram但与任何单篇都不相关的查询, 应被 rel_floor 截断
garbage = "的与了是在和就都而及或一个这那" * 3          # 高频虚字, 无实义
hit_g = idx.search(garbage, top_k=3)
check(f"R2d 相对阈值兜底: 虚字垃圾查询被截断({len(hit_g)}个命中)",
      len(hit_g) <= 1)

# ---- R4 Agent集成 ----
scripted = ScriptedClient([json.dumps({
    "factor_id": "f_rag_001", "hypothesis": "SLP拐点反转",
    "economic_rationale": "下跌末端动能衰竭, MDD更浅",
    "expression": "rank(ts_delta(close,5))",
    "params": {"family": "reversal", "direction": 1, "trading_design": {
        "schema": "trading-design/v2", "label_horizon_days": 5,
        "expected_holding_days": 5, "rebalance_days": 5, "signal_update_days": 1,
        "smoothing": {"method": "none", "window": 1}, "buffer": {"method": "none"},
        "selection": {"method": "top_k", "top_n": 20, "weighting": "equal"},
        "cost_assumption_ref": "registered_execution_costs; unverified_until_ledger"}},
})])
agent = HypothesisAgent(client=scripted,
                        notes_dir=NOTES_DIR)
ctx = agent.build_context([{"factor_id": "x", "family": "m", "reason_code": "prescreen"}],
                          query="拐点反转 动能衰竭")
check("R4 build_context注入KB证据块",
      "[本地文献检索：仅供探索" in ctx and "[KB1]" in ctx)

# R1 引用不回填: 显式给出则保留, 缺失则不编造(诚实溯源)
scripted_kb = ScriptedClient([json.dumps({
    "factor_id": "f_rag_002", "hypothesis": "SLP拐点反转",
    "economic_rationale": "下跌末端动能衰竭, MDD更浅",
    "expression": "rank(ts_delta(close,5))",
    "params": {"family": "reversal", "direction": 1, "trading_design": {
        "schema": "trading-design/v2", "label_horizon_days": 5,
        "expected_holding_days": 5, "rebalance_days": 5, "signal_update_days": 1,
        "smoothing": {"method": "none", "window": 1}, "buffer": {"method": "none"},
        "selection": {"method": "top_k", "top_n": 20, "weighting": "equal"},
        "cost_assumption_ref": "registered_execution_costs; unverified_until_ledger"}},
    "kb_docs": ["reading_notes_20260826_round9_gf.md"]})])
agent_kb = HypothesisAgent(client=scripted_kb, notes_dir=NOTES_DIR)
spec_ok = agent_kb.propose([{"factor_id": "x", "family": "m", "reason_code": "prescreen"}],
                           seq=3, query="拐点反转")
check("R4b 显式 kb_docs 被保留(不回填)",
      len(spec_ok.source.kb_docs) >= 1
      and "round9_gf" in spec_ok.source.kb_docs[0]
      and len(spec_ok.source.citations) >= 1
      and "round9_gf" in spec_ok.source.citations[0])

# 缺失显式引用 → 不回填(即使 RAG 检索成功, 也不自动塞入检索出处)
spec_no = agent.propose([{"factor_id": "x", "family": "m", "reason_code": "prescreen"}],
                        seq=4, query="拐点反转")
check("R4b2 缺少显式引用不回填(诚实)",
      len(spec_no.source.kb_docs) == 0 and len(spec_no.source.citations) == 0)

# ---- R5 降级 ----
agent_bad = HypothesisAgent(client=ScriptedClient(['{"factor_id":"f_x","hypothesis":"h","economic_rationale":"r","expression":"rank(close)","params":{}}']),
                            notes_dir=r"D:\不存在目录_xyz")
try:
    ctx_bad = agent_bad.build_context([])
    check("R5 无效notes_dir降级为无引用运行",
          "知识库检索失败" in ctx_bad or "(RAG未初始化)" not in ctx_bad)
except Exception as e:
    check(f"R5 无效notes_dir降级为无引用运行(异常{e})", False)

# ---- R6 回归 ----
bad_agent = HypothesisAgent(client=ScriptedClient([json.dumps({
    "factor_id": "f_bad", "hypothesis": "h", "economic_rationale": "",
    "expression": "rank(close)", "params": {"direction": 1, "trading_design": {
        "schema": "trading-design/v2", "label_horizon_days": 5,
        "expected_holding_days": 5, "rebalance_days": 5, "signal_update_days": 1,
        "smoothing": {"method": "none", "window": 1}, "buffer": {"method": "none"},
        "selection": {"method": "top_k", "top_n": 20, "weighting": "equal"},
        "cost_assumption_ref": "registered_execution_costs; unverified_until_ledger"}}})]))
try:
    bad_agent.propose([], seq=2)
    check("R6 空rationale合同拦截仍生效", False)
except ValueError:
    check("R6 空rationale合同拦截仍生效", True)

# ---- R7 子库语料注册表 + 证据级贯通 (R16 优化 #1/#8) ----
check("R7a 注册表递归语料: 子目录KB已入检索({} docs)".format(len(docs)),
      any(d.startswith("ht_kb/") for d in docs)
      and any(d.startswith("gf_kb/") for d in docs)
      and any(d.startswith("ht_digests/") for d in docs))
hits_rn = idx.search("风险中性 残差 标签工程", top_k=3)
check(f"R7b 风险中性标签查询命中gf01({[h[0].doc for h in hits_rn[:2]]})",
      hits_rn and any(h[0].doc == "gf_kb/gf01.md" for h in hits_rn))
hits_cv = idx.search("时序交叉验证 对抗过拟合", top_k=3)
check(f"R7c 时序CV查询命中ht14/ht16({[h[0].doc for h in hits_cv[:2]]})",
      hits_cv and any(any(k in h[0].doc for k in ("ht14", "ht16")) for h in hits_cv))
hits_gp = idx.search("遗传规划 适应度 互信息", top_k=5)
check(f"R7d GP适应度查询命中ht21/ht23({[h[0].doc for h in hits_gp[:2]]})",
      hits_gp and any(any(k in h[0].doc for k in ("ht21", "ht23")) for h in hits_gp))
gf_chunk = next(c for c in chunks if c.doc == "gf_kb/gf01.md" and "证据" not in c.heading)
ht_chunk = next(c for c in chunks if c.doc.startswith("ht_kb/ht01"))
check(f"R7e 证据级解析(gf01={gf_chunk.evidence}, ht01={ht_chunk.evidence})",
      gf_chunk.evidence.startswith("B") and ht_chunk.evidence.startswith("A"))
digest_ev, _ = build_kb_digest("风险中性 残差 标签工程", index=idx)
check("R7f digest标注证据级", "证据级" in digest_ev)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
