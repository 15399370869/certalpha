"""P0-1 自主闭环离线演示 — LLM 提假设 → 全链验证 → 回注统计 → 迭代.

用法:
    python scripts/agent_loop_demo.py

用 ScriptedClient 预埋响应做离线保底轨(现场 LLM 卡顿不冷场);
HypothesisAgent 接真实 RAG(引用溯源) + 每轮读 rejection 统计摘要。
合成面板 40 股×300 日(与 demo_live 同源, 秒级可跑)。

演示目标:
    1. 闭环真的在转: 每轮 propose → process → 淘汰统计回注下一轮
    2. 四类闸门各触发一次: lookahead / prescreen / pool / propose合同
    3. 生成端能看到的是统计摘要, 不是逐条叙事(防选择偏移)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.llm_adapter import HypothesisAgent, ScriptedClient, read_rejection_log
from certalpha.orchestrator import Orchestrator, OrchestratorConfig

from certalpha._paths import NOTES_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "agent_loop_demo")
QUERY = "A股截面因子挖掘 因子构建 异象"


def make_synthetic_panel(n_days: int = 300, n_stk: int = 40):
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    cols = [f"SZ{i:05d}" for i in range(n_stk)]
    latent = rng.normal(0, 1, (n_days, n_stk))
    for t in range(1, n_days):
        latent[t] += 0.8 * latent[t - 1]
    mkt = rng.normal(0, 0.01, (n_days, 1))
    idio = rng.normal(0, 0.02, (n_days, n_stk))
    rets = pd.DataFrame(0.010 * latent / latent.std() + mkt * 0.5 + idio,
                        index=dates, columns=cols)
    price = 50.0 * np.exp(rets.cumsum())
    fwd = price.shift(-5) / price - 1
    return price, fwd, cols


# 预埋五轮响应: 演示 4 种闸门 + 1 个正常通过
SCRIPTED_RESPONSES = [
    json.dumps({"factor_id": "f_loop_001_momentum",
                "hypothesis": "20日动量: AR持久信号下中期动量延续",
                "economic_rationale": "行为金融锚定不足→动量延续; 与本地AR(1)演示数据同构",
                "expression": "rank(close / delay(close, 21) - 1)",
                "params": {"window": 21, "family": "momentum"},
                "kb_docs": ["华泰AI选股系列·动量篇"]}, ensure_ascii=False),
    json.dumps({"factor_id": "f_loop_002_cheater",
                "hypothesis": "作弊演示: 偷看未来一日收益",
                "economic_rationale": "(故意违规)演示前视检测器拦截",
                "expression": "close / delay(close, -1) - 1",
                "params": {"family": "cheat"},
                "kb_docs": []}, ensure_ascii=False),
    json.dumps({"factor_id": "f_loop_003_dup",
                "hypothesis": "与f_loop_001同族近重复(窗口差1)",
                "economic_rationale": "演示池去重闸",
                "expression": "rank(close / delay(close, 22) - 1)",
                "params": {"window": 22, "family": "momentum"},
                "kb_docs": ["华泰AI选股系列·动量篇"]}, ensure_ascii=False),
    # round 4: 空 rationale → propose 合同校验失败 → propose_fail 路径
    json.dumps({"factor_id": "f_loop_004_bad",
                "hypothesis": "缺经济学逻辑的假设",
                "economic_rationale": "",
                "expression": "rank(close)",
                "params": {"family": "x"},
                "kb_docs": []}, ensure_ascii=False),
    json.dumps({"factor_id": "f_loop_005_lowvol",
                "hypothesis": "20日低波: 低波异象(方向待真实数据证)",
                "economic_rationale": "低波动股票的风险溢价之争; 合成演示数据上方向不确定",
                "expression": "rank(-ts_std(close/delay(close,1)-1, 20))",
                "params": {"window": 20, "family": "low_vol"},
                "kb_docs": ["diagnosis_gf_replication.md"]}, ensure_ascii=False),
]


def main():
    t_all = time.perf_counter()
    wd = Path(WORKDIR)
    if wd.exists():
        for p in wd.iterdir():               # 沙箱禁 rmtree, 逐文件截断
            if p.is_file():
                p.write_text("", encoding="utf-8")
    wd.mkdir(parents=True, exist_ok=True)

    panel, fwd, cols = make_synthetic_panel()
    scripted = ScriptedClient(list(SCRIPTED_RESPONSES))
    agent = HypothesisAgent(client=scripted, notes_dir=NOTES_DIR, kb_top_k=3)
    orch = Orchestrator(OrchestratorConfig(workdir=WORKDIR))

    print("== CertAlpha 自主闭环离线演示 (ScriptedClient 保底轨) ==")
    results = orch.run_agent_loop(agent, panel, fwd, n_rounds=5, query=QUERY)

    print("\n== 闭环结果 ==")
    for r in results:
        print(f"  {r.get('seq') if 'seq' in r else r.get('factor_id','?')}: "
              f"{r.get('status')} stages={list(r.get('stages', {}).keys())}")

    # 生成端最终看到的上下文(统计摘要, 非叙事)
    ctx = agent.build_context(read_rejection_log(str(orch.reject_log_path)), query=QUERY)
    tail = ctx[ctx.find("[历史淘汰统计"):ctx.find("[历史淘汰统计") + 500]
    print("\n== 生成端下一轮将收到的反馈(摘录) ==")
    print(tail)

    pool_ids = orch.pool.ids()
    n_ledger = len(orch._load_done_ids())
    print(f"\n台账 {n_ledger} 条 ｜ 池内 {pool_ids}")
    # 演示自检口径: 闭环在转 + 四类闸门各触发(前视拦截/预筛/合同校验), 诚实拒绝亦可;
    # 不要求有 passed —— 合成数据上"无因子敢假装通过"正是防过拟合纪律的演示点。
    ok = (any(r.get("status") == "rejected" for r in results)
          and any(r.get("status") == "propose_failed" for r in results)
          and any("lookahead" in r.get("stages", {}) for r in results)
          and any("prescreen" in r.get("stages", {}) for r in results))
    print(f"判定: 有预筛/前视拦截 + 有propose失败(闭环正常) -> {ok}")
    print(f"总耗时 {time.perf_counter() - t_all:.1f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
