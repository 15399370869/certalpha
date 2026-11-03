"""R17 混合因子挖掘测试: 路线A(LLM基因库+基因级GA) / 路线B(函数空间+工具库+反馈).

H1 基因库: ScriptedClient JSON 解析, 基因去重, 随机个体表达式合法
H2 GA搜索: IS适应度可计算(合成面板埋反转信号); 收敛历史写入;
   候选带基因来源且互不重复; GA最优 >= 最强LLM种子
H3 函数审查: import/open/eval/dunder/缺factor 全拒; 正常函数放行
H4 函数评测: 反转函数 RankIC<0(信号方向正确); 失败如实记error不抛
H5 工具库: 准入落盘+manifest; 行为去重(|corr|>0.6)拒克隆; 代码指纹去重;
   tools_text/feedback_text 回灌提示词(生成端确实消费)
H6 诚实边界: 候选仅工件不自动入池
"""
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from certalpha.hybrid_miner import (
    FactorFunction, FunctionFactory, FunctionLibrary, GeneSpliceSearch,
    LLMGeneBank, evaluate_function, safe_exec_function, validate_function_code,
)
from certalpha.llm_adapter import ScriptedClient
from certalpha.prescreen import daily_rank_ic

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


def _nan0(x):
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ---------- 合成面板(埋短期反转信号, 与 hybrid_mine.make_synth_data 同思路) ----------
def make_panel(n_days=360, n_stocks=24, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    codes = [f"S{i:03d}" for i in range(n_stocks)]
    mkt = rng.normal(0, 0.01, n_days)
    noise = rng.normal(0, 0.015, (n_days, n_stocks))
    px = np.zeros((n_days, n_stocks))
    px[0] = 10 * np.exp(rng.normal(0, 0.3, n_stocks))
    r5 = rng.normal(0, 0.02, (n_days, n_stocks))
    for t in range(1, n_days):
        r_t = 0.02 * mkt[t] - 0.35 * r5[t - 1] + noise[t]
        px[t] = px[t - 1] * (1 + r_t)
        r5[t] = px[t] / px[max(0, t - 5)] - 1
    close = pd.DataFrame(px, dates, codes)
    fwd = (close.shift(-5) / close - 1).iloc[:-5]
    return close, fwd


CLOSE, FWD = make_panel()
N = len(FWD.index)
IS_END, VAL_END = FWD.index[int(N * 0.5)], FWD.index[int(N * 0.75)]

GENE_JSON = json.dumps({"seeds": [
    {"expression": "-rank(ts_delta(close,5))", "rationale": "短期反转",
     "genes": ["ts_delta(close,5)", "rank(ts_delta(close,5))"]},
    {"expression": "rank(volume/ts_mean(volume,20))", "rationale": "量比异动",
     "genes": ["volume/ts_mean(volume,20)"]},
]})

# ---------- H1 基因库 ----------
bank = LLMGeneBank.build(ScriptedClient([GENE_JSON]), "反转类因子")
check(f"H1a 基因库解析(种子{len(bank.seeds)}/基因{len(bank.genes)})",
      len(bank.seeds) == 2 and len(bank.genes) >= 3)
expr, rat = bank.random_individual(random.Random(1))
check(f"H1b 随机个体表达式含基因来源({expr[:30]})",
      isinstance(expr, str) and bool(expr) and isinstance(rat, str))
mut = bank.mutate("-rank(ts_delta(close,5))", random.Random(2))
check(f"H1c 变异改变表达式({mut[:30]})", mut != "-rank(ts_delta(close,5))")

# ---------- H2 GA 搜索 ----------
searcher = GeneSpliceSearch(bank, CLOSE, FWD, IS_END, VAL_END,
                            pop=12, n_gen=4, patience=2, seed=5)
cands = searcher.run()
check(f"H2a GA产出候选({len(cands)})且收敛历史记录({len(searcher.history)}代)",
      len(cands) >= 1 and len(searcher.history) >= 1)
check("H2b IS适应度有效(合成反转面板 top ICIR>0)",
      bool(cands) and max(c.is_icir for c in cands) > 0)
check("H2c 候选携带基因来源(rationale非空+genes_used非空)",
      all(c.rationale for c in cands) and all(c.genes_used for c in cands))
check("H2d 候选表达式互不重复",
      len({c.expression for c in cands}) == len(cands))
seed_icirs = []
for s in bank.seeds:
    probe = GeneSpliceSearch(bank, CLOSE, FWD, IS_END, VAL_END,
                             pop=2, n_gen=0, seed=5)
    seed_icirs.append(_nan0(probe._icir(s["expression"],
                                        pd.Timestamp("1970-01-01"), IS_END)))
check(f"H2e GA最优>=最强种子({max(c.is_icir for c in cands):.3f} vs {seed_icirs})",
      bool(cands) and max(c.is_icir for c in cands)
      >= max(_nan0(x) for x in seed_icirs) - 1e-9)

# ---------- H3 函数安全审查 ----------
GOOD = ("def factor(data):\n    close = data['close']\n"
        "    return -(close - close.shift(5))\n")
for tag, bad_code in [
    ("import", "import os\ndef factor(data):\n    return data['close']\n"),
    ("open", "def factor(data):\n    open('x')\n    return data['close']\n"),
    ("eval", "def factor(data):\n    eval('1')\n    return data['close']\n"),
    ("dunder", "def factor(data):\n    data['close'].__class__\n"
               "    return data['close']\n"),
    ("缺factor", "def other(data):\n    return data['close']\n"),
]:
    try:
        validate_function_code(bad_code)
        check(f"H3 拒绝{tag}", False)
    except ValueError:
        check(f"H3 拒绝{tag}", True)
try:
    safe_exec_function(GOOD)
    check("H3c 默认调用被拒 (fixture-only, 审计2026-10-11 P1)", False, "竟放行")
except RuntimeError:
    check("H3c 默认调用被拒 (fixture-only, 审计2026-10-11 P1)", True)
fn_ok = safe_exec_function(GOOD, _fixture=True)  # 封存测试 fixture 显式放行
check("H3b 正常函数放行且可调用", callable(fn_ok))

# ---------- H4 函数评测(方向性) ----------
metrics = evaluate_function(fn_ok, {"close": CLOSE, "volume": CLOSE * 0 + 1}, FWD)
check(f"H4a 反转函数RankIC>0且指标齐全(RankIC={metrics.get('rankic_mean')})",
      metrics.get("rankic_mean", 0) > 0.1 and "icir" in metrics
      and "coverage" in metrics and "error" not in metrics)


def broken(data):
    raise RuntimeError("boom")


m_err = evaluate_function(broken, {"close": CLOSE}, FWD)
check(f"H4b 失败如实记error不抛({m_err.get('error', '')[:20]})", "error" in m_err)

# ---------- H5 工具库 ----------
tmp = tempfile.mkdtemp(prefix="hybrid_lib_")
lib = FunctionLibrary(tmp)
ic = daily_rank_ic(fn_ok({"close": CLOSE}).reindex(FWD.index), FWD).dropna()
ok1, why1 = lib.admit(FactorFunction("f_rev", "短期反转", "反转逻辑", GOOD),
                      ic, metrics)
check(f"H5a 首个函数准入落盘({why1})",
      ok1 and len(lib.manifest["entries"]) == 1
      and os.path.exists(os.path.join(tmp, "f_rev.py")))
ok2, why2 = lib.admit(
    FactorFunction("f_rev_clone", "克隆", "行为克隆",
                   "def factor(data):\n"
                   "    c = data['close']\n"
                   "    return c.shift(5) - c\n"),   # 写法不同, 信号完全相同
    ic, metrics)
check(f"H5b 行为去重拒克隆({why2})", not ok2 and "相关" in why2)
ok3, why3 = lib.admit(
    FactorFunction("f_rev_copy", "指纹克隆", "同码不同id", GOOD), ic, metrics)
check(f"H5c 代码指纹去重({why3})", not ok3 and "指纹" in why3)
# H5c2 质量门槛: 无信号函数(weak_signal)不入库——修复: admit 只查重不查质量
weak_metrics = {"rankic_mean": -0.0015, "rankic_std": 0.18, "icir": -0.008,
                "coverage": 0.9, "n_days": 200}
ok_w, why_w = lib.admit(
    FactorFunction("f_weak", "弱信号", "无信号", GOOD), ic, weak_metrics)
check(f"H5c2 弱信号不入库({why_w})", not ok_w and "信号过弱" in why_w
      and len(lib.manifest["entries"]) == 1)
# H5c3 门槛放行: 达标信号入库(用不同代码避免指纹去重)
strong_metrics = {"rankic_mean": 0.03, "rankic_std": 0.05, "icir": 0.6,
                  "coverage": 0.9, "n_days": 200}
GOOD2 = ("def factor(data):\n"
         "    v = data['volume']\n"
         "    return (-v.rolling(10).mean()).rank(axis=1)\n")
ok_s, why_s = lib.admit(
    FactorFunction("f_strong", "强信号", "达标", GOOD2),
    pd.Series(np.sin(np.arange(len(ic)) / 5.0), index=ic.index), strong_metrics)
check(f"H5c3 达标信号入库({why_s})", ok_s and len(lib.manifest["entries"]) == 2)
tools = lib.tools_text()
fb = lib.feedback_text([{"factor_id": "f_rev", "metrics": metrics,
                         "admitted": True}])
check("H5d tools_text回灌代码", "def factor" in tools and "f_rev" in tools)
check("H5e feedback_text含指标与结论", "RankIC均值" in fb and "已入库" in fb)
scripted = ScriptedClient([json.dumps({
    "factor_id": "f_new", "hypothesis": "h", "rationale": "r", "code": GOOD})])
FunctionFactory.generate(scripted, "反转因子", feedback=fb, tools=tools)
check("H5f 提示词包含反馈与工具库",
      "RankIC均值" in scripted.prompts_seen[0]
      and "def factor" in scripted.prompts_seen[0])

# ---------- H6 诚实边界 ----------
d0 = cands[0].to_dict()
check("H6 候选仅工件不入池(GACandidate无admit, 字段完整)",
      not hasattr(cands[0], "admit")
      and {"expression", "rationale", "genes_used", "is_icir", "val_icir"}
      <= set(d0))

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
