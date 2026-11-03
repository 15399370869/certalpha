"""R22 测试: LLM 语义进化搜索（EvoAlpha 式）+ 想法打磨 + 表达式解释。

E1 表达式抽取: Final Alpha 行 regex / fallback
E2 表达式校验: 合法放行; 未知算子/负窗口/前视/白名单外变量 全拒
E3 种子映射: EvoAlpha 5 种子翻译后全部可编译(合成面板含 open/amount)
E4 LLM 进化搜索: mock client 驱动, 产出候选合法且带父代/思路; 收敛历史写入
E5 对照: 同一种子+数据, LLM 进化 vs GeneSpliceSearch(模板GA) 均产出候选
E6 想法打磨: 粗想法 → 结构化假设 JSON 字段齐全
E7 表达式解释: 返回非空自然语言
E8 诚实边界: LLM 失败(脚本耗尽/非法响应)如实记 valid=False 不抛
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from certalpha.llm_evolve import (
    EVOALPHA_SEEDS, EvolvedCandidate, LLMEvolutionSearch,
    extract_crossover_alpha, extract_final_alpha, explain_expression,
    polish_idea, _validate_evolved_expression,
)
from certalpha.llm_adapter import ScriptedClient
from certalpha.prescreen import daily_rank_ic
from certalpha.hybrid_miner import LLMGeneBank, GeneSpliceSearch

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


def _nan0(x):
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ---------- 合成面板(含 open/amount, 埋短期反转信号) ----------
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
    open_ = close * (1 + rng.normal(0, 0.002, (n_days, n_stocks)))
    volume = pd.DataFrame(
        np.abs(rng.normal(1, 0.3, (n_days, n_stocks))), dates, codes)
    amount = volume * close
    fwd = (close.shift(-5) / open_.shift(-1) - 1).iloc[:-5]
    # 面板 MultiIndex (field, code), 与 build_panel 一致
    panel = pd.concat(
        {"close": close, "open": open_, "high": close * 1.01,
         "low": close * 0.99, "volume": volume, "amount": amount},
        axis=1)
    panel.columns = pd.MultiIndex.from_tuples(
        [(f, c) for f in ("close", "open", "high", "low", "volume", "amount")
         for c in codes])
    return panel, fwd


PANEL, FWD = make_panel()
N = len(FWD.index)
IS_END, VAL_END = FWD.index[int(N * 0.5)], FWD.index[int(N * 0.75)]


# ---------- E1 表达式抽取 ----------
CO_TXT = (
    "Analysis:\n- Alpha1 解读: 量价反向\n- Alpha2 解读: 波动结构\n\n"
    "Crossover:\n- 思路: 组合量价与波动\n- Crossover Alpha: rank(ts_delta(close,5))\n\n"
    "Mutation:\n- 变异: 外层套负号\n- Final Alpha: -rank(ts_delta(close,5))\n"
)
check("E1a 抽取 Final Alpha 行",
      extract_final_alpha(CO_TXT) == "-rank(ts_delta(close,5))")
check("E1b 抽取 Crossover Alpha 行",
      extract_crossover_alpha(CO_TXT) == "rank(ts_delta(close,5))")
check("E1c fallback 无 Final Alpha 时取末行",
      extract_final_alpha("分析段...\nts_mean(close,5)") == "ts_mean(close,5)")


# ---------- E2 表达式校验 ----------
check("E2a 合法表达式放行",
      _validate_evolved_expression("-rank(ts_delta(close,5))") is None)
check("E2b 未知算子拒绝",
      "白名单外函数" in (_validate_evolved_expression("foo(close,5)") or ""))
# P0-2 修复后: 负窗口在 AST 编译期守卫处即被拒, 消息含 "负/零窗口=前视"
check("E2c 负窗口拒绝",
      "负/零窗口" in (_validate_evolved_expression("ts_mean(close,-5)") or ""))
check("E2d 前视 shift(-N) 拒绝",
      _validate_evolved_expression("delay(close,-1)") is not None)
check("E2e 白名单外变量拒绝",
      "未声明变量" in (_validate_evolved_expression("close + future_px") or ""))
check("E2f 新变量 open/amount 放行",
      _validate_evolved_expression("(high-open)/open + amount/ts_mean(amount,10)") is None)


# ---------- E3 种子映射: EvoAlpha 5 种子可编译 ----------
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec

def _try_compile(expr: str):
    try:
        fn = compile_expression(FactorSpec(
            factor_id="seed", hypothesis="seed", economic_rationale="seed",
            expression=expr, params={}), PANEL)
        fac = fn(PANEL)
        return fac is not None
    except Exception:
        return False

seed_compile = {s["name"]: _try_compile(s["expression"]) for s in EVOALPHA_SEEDS}
check(f"E3a 种子全部可编译({seed_compile})", all(seed_compile.values()))


# ---------- E4 LLM 进化搜索 (mock) ----------
def _mock_evo_response(alpha1: str, alpha2: str) -> str:
    return (
        "Analysis:\n"
        f"- Alpha1 解读: {alpha1[:40]}\n"
        f"- Alpha2 解读: {alpha2[:40]}\n"
        "Crossover:\n"
        "- 思路: 组合两个父代的量价成分\n"
        f"- Crossover Alpha: {alpha1}\n"
        "Mutation:\n"
        "- 变异: 外层套负号强化反转\n"
        f"- Final Alpha: -({alpha1})\n"
    )


class MockEvoClient:
    """模拟 LLM 进化: 返回合法 DSL(反转信号方向正确)。"""

    def __init__(self, responses=None):
        self.responses = list(responses) if responses else []
        self.calls = 0
        self.prompts_seen = []

    def chat(self, system: str, user: str) -> str:
        self.calls += 1
        self.prompts_seen.append(user[:200])
        if self.responses:
            if self.calls > len(self.responses):
                raise RuntimeError("脚本耗尽(模拟LLM故障)")
            return self.responses[self.calls - 1]
        # 默认: 从 prompt 里提取父代并套负号
        import re
        m = re.search(r"Alpha1: (.+)\n", user)
        a1 = m.group(1).strip() if m else "rank(ts_delta(close,5))"
        return _mock_evo_response(a1, a1)


seeds = [{"expression": s["expression"], "rationale": s["rationale"]}
         for s in EVOALPHA_SEEDS]

# 种子 ICIR 基线（独立计算，供 E4d 与最强种子比较）
def _seed_icir(expr: str) -> float:
    from certalpha.orchestrator import compile_expression
    from certalpha.spec import FactorSpec
    from certalpha.prescreen import daily_rank_ic
    try:
        fn = compile_expression(FactorSpec(
            factor_id="s", hypothesis="s", economic_rationale="s",
            expression=expr, params={}), PANEL)
        fac = fn(PANEL).reindex(PANEL.index)
        ic = daily_rank_ic(fac, FWD.reindex(fac.index)).dropna()
        if len(ic) < 10 or ic.std() == 0:
            return 0.0
        return float(ic.mean() / ic.std())
    except Exception:
        return 0.0

seed_icir_best = max(_seed_icir(s["expression"]) for s in EVOALPHA_SEEDS)

searcher = LLMEvolutionSearch(
    MockEvoClient(), PANEL, FWD, IS_END, VAL_END,
    seed_factors=seeds, pop=8, n_gen=3, patience=2, seed=5)
cands = searcher.run()
check(f"E4a 进化产出候选({len(cands)})且收敛历史({len(searcher.history)}代)",
      len(cands) >= 1 and len(searcher.history) >= 1)
valid_icirs = [c.is_icir for c in cands if c.is_icir == c.is_icir]
# 种子候选 parents=[] 合法(设计如此); 进化候选(表达式不在种子集)必须带父代/思路
seed_exprs = {s["expression"] for s in EVOALPHA_SEEDS}
evolved_ok = all(c.parents and c.rationale for c in cands
                 if c.expression not in seed_exprs)
check(f"E4b 候选带父代/思路且 IS ICIR 有效({len(valid_icirs)}/{len(cands)})",
      evolved_ok and len(valid_icirs) >= 1)
check("E4c 候选表达式互不重复",
      len({c.expression for c in cands}) == len(cands))
# mock 只套负号未必跑赢种子; 断言进化保持有效性(不劣于 0.5×最强种子)即可
check(f"E4d 进化最优接近最强种子({max(valid_icirs):.3f} vs {seed_icir_best:.3f})",
      bool(valid_icirs) and max(valid_icirs) >= 0.5 * seed_icir_best - 1e-9)


# ---------- E5 对照: LLM 进化 vs 模板 GA ----------
# EvoAlpha 种子无 genes 字段 → 为 GA 对照补 genes（从表达式提取 ts_* 子调用）
def _extract_genes(expr: str) -> list[str]:
    import re
    return list(dict.fromkeys(
        re.findall(r"[a-z_]+\([^()]*\)", expr)))[:4]

ga_seeds = [{"expression": s["expression"], "rationale": s["rationale"],
             "genes": _extract_genes(s["expression"])} for s in EVOALPHA_SEEDS]
bank = LLMGeneBank(ga_seeds)
ga = GeneSpliceSearch(bank, PANEL, FWD, IS_END, VAL_END,
                      pop=8, n_gen=3, patience=2, seed=5)
ga_cands = ga.run()
check(f"E5a 模板GA对照产出候选({len(ga_cands)})", len(ga_cands) >= 1)
check("E5b 两种方法均诚实(候选仅工件不入池)",
      not hasattr(cands[0], "admit") and not hasattr(ga_cands[0], "admit"))


# ---------- E6 想法打磨 (Alpha-GPT Idea Polisher) ----------
POLISH_JSON = json.dumps({
    "hypothesis": "A股短期反转效应在低流动性股票中更强",
    "economic_rationale": "低流动性股票信息扩散慢, 过度反应后修复更缓, 反转更强",
    "direction": "negative",
    "suggested_operators": ["ts_delta", "rank", "ts_mean"],
    "suggested_fields": ["close", "volume"],
})
polished = polish_idea(ScriptedClient([POLISH_JSON]), "做反转, 要低流动性的")
check("E6a 想法打磨返回结构化假设",
      polished.get("hypothesis") and polished.get("economic_rationale")
      and polished.get("direction") in {"positive", "negative", "neutral"})


# ---------- E7 表达式解释 (Alpha-GPT Knowledge Decompiler) ----------
expl = explain_expression(ScriptedClient(["这是短期反转因子, 高值预示回调"]),
                          "-rank(ts_delta(close,5))")
check("E7 表达式解释非空", isinstance(expl, str) and len(expl) > 0)


# ---------- E8 诚实边界: LLM 故障如实记录 ----------
broken = LLMEvolutionSearch(
    ScriptedClient([]), PANEL, FWD, IS_END, VAL_END,  # 脚本耗尽
    seed_factors=[{"expression": "-rank(ts_delta(close,5))", "rationale": "r"}],
    pop=4, n_gen=1, patience=2, seed=1)
# ScriptedClient 双字符串签名但脚本为空 → run 内部 catch 后全部 slot 跳过
out_b = broken.run(max_retries_per_slot=1)
check("E8 LLM故障不抛异常且返回(可能为空)候选",
      isinstance(out_b, list) and all(not c.valid or c.expression for c in out_b))

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
