"""仅运行 LLM 语义组合段，复用已有池因子 + 面板。"""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 加载机械运行结果
with open(os.path.join(os.path.dirname(os.path.dirname(__file__)),
    "certalpha_runs", "four_step_20260902_103036", "summary.json"), encoding="utf-8") as f:
    s = json.load(f)

pool = s["pool"]  # 4 因子
print(f"池因子 ({len(pool)} 个):")
for e in pool:
    print(f"  {e}")

from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec
import numpy as np

bundle = build_panel(_ca_path('CERTALPHA_WS_ROOT', "/data/exp_data/akshare_cache/zz500"))
close = bundle.close[bundle.codes]
fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes], timing="next_open")

# 为每个池因子计算 evals
all_evals = {}
pool_factors = {}
for e in pool:
    spec = FactorSpec(factor_id="pool", hypothesis="h", economic_rationale="r", expression=e)
    fn = compile_expression(spec, close)
    val = fn(close)
    pool_factors[e] = val
    # prescreen
    th = PrescreenThresholds()
    pr = prescreen(fn, close, fwd, thresholds=th)
    all_evals[e] = {
        "mean_rankic": pr.mean_rankic, "icir": pr.icir,
        "coverage": pr.coverage, "spread": 0.0, "spread_t": 0.0,
        "monotonic": 0.0, "passed": pr.passed,
    }

pool_summary = [{
    "expression": e, "mean_rankic": all_evals[e]["mean_rankic"],
    "icir": all_evals[e]["icir"], "spread_t": 0.0,
    "coverage": all_evals[e]["coverage"], "rationale": "池内合格因子"
} for e in pool]

# LLM 合成
from certalpha.combination import LLMCombinationSearch, NegativeCaseLibrary
from certalpha.llm_adapter import OpenAICompatClient

client = OpenAICompatClient()
fail_lib_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
    "certalpha_runs", "negative_cases.jsonl")
failure_lib = NegativeCaseLibrary(path=fail_lib_path)

searcher = LLMCombinationSearch(
    client, close, fwd, pool_summary,
    n_gen=1, n_per_gen=2,  # 减半 → 2 次调用，预计 ~5 分钟
    factor_panels=pool_factors,
    failure_lib=failure_lib,
    run_stability=True,
    run_extreme=True,
)
print(f"\n--- LLM 语义组合开始 ({time.strftime('%H:%M:%S')}) ---")
t0 = time.time()
combos = searcher.run()
print(f"--- LLM 语义组合完成 ({time.time()-t0:.0f}s) ---")
best = [c for c in combos if c.valid][:3]
if best:
    for ci, c in enumerate(best):
        print(f"\n  LLM 组合 {ci+1}: {c.expression}")
        print(f"  IC={c.mean_rankic:.4f} ICIR={c.icir:.3f} spread_t={c.spread_t:.2f}")
        print(f"  rationale: {c.rationale}")
else:
    print("  无有效 LLM 组合")
    for c in combos:
        print(f"  (无效) {c.expression} ICIR={c.icir:.3f} errors={c.errors}")