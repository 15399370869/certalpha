# -*- coding: utf-8 -*-
"""混合因子挖掘运行脚本 — 路线A(LLM基因库+GA) + 路线B(LLM函数空间).

用法:
    python scripts/hybrid_mine.py --synth          # ScriptedClient 离线演示
    python scripts/hybrid_mine.py --live           # 真实 LLM(需 CERTALPHA_API_KEY)
产出:
    certalpha_runs/hybrid_synth/hybrid_result.json  (两路线候选+评测+库manifest摘要)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import pandas as pd

from certalpha.hybrid_miner import (
    CORR_HARD_LIMIT, FunctionFactory, FunctionLibrary, GeneSpliceSearch,
    LLMGeneBank, evaluate_function, safe_exec_function,
)

RUN_DIR = os.path.join(os.path.dirname(HERE), "certalpha_runs", "hybrid_synth")
LIB_DIR = os.path.join(RUN_DIR, "function_library")

GENE_BANK_JSON = json.dumps({"seeds": [
    {"expression": "-rank(ts_delta(close,5))", "rationale": "短期反转: 5日涨幅高者未来回落",
     "genes": ["ts_delta(close,5)", "rank(ts_delta(close,5))"]},
    {"expression": "-rank(close/ts_mean(close,20)-1)", "rationale": "均线偏离回归(乖离率)",
     "genes": ["close/ts_mean(close,20)-1"]},
    {"expression": "rank(volume/ts_mean(volume,20))", "rationale": "放量异动: 量比突变",
     "genes": ["volume/ts_mean(volume,20)"]},
    {"expression": "rank(ts_std(close,5)/ts_std(close,60))", "rationale": "短期波动比: 风险切换",
     "genes": ["ts_std(close,5)", "ts_std(close,5)/ts_std(close,60)"]},
]})

FUNC_GOOD = json.dumps({
    "factor_id": "f_rev5_voladj",
    "hypothesis": "量加权短期反转",
    "rationale": "5日反转信号在低换手股上更有效(流动性溢价), 用量比分域加权",
    "code": ("def factor(data):\n"
             "    close = data['close']\n"
             "    rev = -(close - close.shift(5))\n"
             "    return rev.rank(axis=1)\n")})
FUNC_BAD = json.dumps({
    "factor_id": "f_cheat",
    "hypothesis": "作弊函数",
    "rationale": "读取文件获取未来数据",
    "code": ("def factor(data):\n"
             "    f = open('future.csv')\n"
             "    return data['close'] * 0\n")})
FUNC_DUP = json.dumps({
    "factor_id": "f_rev5_clone",
    "hypothesis": "纯短期反转",
    "rationale": "与已入库反转函数行为几乎相同(行为克隆)",
    "code": ("def factor(data):\n"
             "    close = data['close']\n"
             "    return -(close - close.shift(5))\n")})


def make_synth_data(n_days=360, n_stocks=30, seed=7):
    """合成面板: 收益含可挖的短期反转成分(与 gf_common 同思路, pandas 版)。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    codes = [f"S{i:03d}" for i in range(n_stocks)]
    mkt = rng.normal(0, 0.01, n_days)
    ret5 = np.zeros((n_days, n_stocks))
    px = np.zeros((n_days, n_stocks))
    noise = rng.normal(0, 0.015, (n_days, n_stocks))
    vol = np.exp(rng.normal(15.5, 0.4, (n_days, n_stocks)))
    px[0] = 10 * np.exp(rng.normal(0, 0.3, n_stocks))
    r5_hist = rng.normal(0, 0.02, (n_days, n_stocks))
    for t in range(1, n_days):
        r_t = 0.02 * mkt[t] - 0.35 * r5_hist[t - 1] + noise[t]   # 反转边际
        px[t] = px[t - 1] * (1 + r_t)
        r5_hist[t] = px[t] / px[max(0, t - 5)] - 1
    close = pd.DataFrame(px, dates, codes)
    volume = pd.DataFrame(vol * (1 + rng.normal(0, 0.2, (n_days, n_stocks))),
                          dates, codes)
    fwd = close.shift(-5) / close - 1
    return {"close": close, "volume": volume}, fwd.iloc[:-5]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    # 审计P0-7 (2026-10-10) + 复审 D (2026-10-10 晚): LLM 生成 Python 在主进程 exec
    # 无资源隔离 — AST 黑名单 + 空 builtins 挡不住无限循环/巨型分配/极端递归。
    # 复审 D 撤销 PKU_ALLOW_MAINPROCESS_EXEC 环境变量逃生口: "默认关闭"升格为
    # "入口永久封锁", 无任何开关可重新启用。正式挖掘路径只允许受限 DSL
    # (factor_search: 静态检查 + certify, 不 exec 任意代码); 子进程沙箱
    # (CPU/内存/超时/禁网) 登记为待办 (docs/漏洞修复_审计P0_20261010.md)。
    # 封存单测 tests/test_hybrid_miner.py 直接测库函数, 不经本入口, 不受影响。
    sys.exit("[P0-7] hybrid_mine 主进程 LLM 代码执行已永久封锁 (复审 D: 逃生口已撤); "
             "正式路径用受限 DSL; 沙箱落地前不存在任何豁免开关")
    if args.live:
        from certalpha.llm_adapter import OpenAICompatClient
        api_key = os.environ.get("CERTALPHA_API_KEY", "")
        if not api_key:
            print("需要 CERTALPHA_API_KEY"); return 1
        # 修复: 尊重 CERTALPHA_BASE_URL/MODEL 环境变量(现可指向 BAI glm-5.3-flash),
        # 并移除不存在的 models 参数(OpenAICompatClient 无此形参, 会 TypeError)
        client = OpenAICompatClient(api_key=api_key)
        print(f"[hybrid] live LLM: {client.base_url} / {client.model}")
    else:
        from certalpha.llm_adapter import ScriptedClient
        client = ScriptedClient([GENE_BANK_JSON, FUNC_GOOD, FUNC_BAD, FUNC_DUP])

    # 数据: 优先真实面板(env CERTALPHA_REAL_PANEL=1), 默认合成(演示路径)
    use_real = os.environ.get("CERTALPHA_REAL_PANEL") == "1"
    if use_real:
        from certalpha.panel_loader import build_panel, build_fwd_returns
        from certalpha._paths import CACHE_DIR
        bundle = build_panel(CACHE_DIR)
        close = bundle.close[bundle.codes]
        fwd = build_fwd_returns(close, 5,
                                open_=bundle.open_[bundle.codes],
                                timing="next_open")
        # 路线B 函数空间需要完整字段 dict(close/open/high/low/volume/amount)
        data = {
            "close": close,
            "open": bundle.open_[bundle.codes],
            "high": bundle.high[bundle.codes],
            "low": bundle.low[bundle.codes],
            "volume": bundle.volume[bundle.codes],
            "amount": bundle.amount[bundle.codes],
        }
        print(f"[hybrid] 真实面板 {close.shape[1]} 股 × {len(close)} 日")
    else:
        data, fwd = make_synth_data()
    n = len(fwd.index)
    is_end, val_end = fwd.index[int(n * 0.5)], fwd.index[int(n * 0.75)]

    # ---- 路线A: LLM基因库 + 基因级遗传搜索 ----
    bank = LLMGeneBank.build(client, "短期反转与量价异动的组合因子")
    searcher = GeneSpliceSearch(bank, data["close"], fwd, is_end, val_end,
                                pop=20, n_gen=8, patience=3)
    ga_candidates = [c.to_dict() for c in searcher.run()]

    # ---- 路线B: 函数空间生成 + 评测 + 工具库 + 历史反馈 ----
    lib = FunctionLibrary(LIB_DIR)
    last_evals: list[dict] = []
    for _ in range(3):   # good / bad / dup
        rec = FunctionFactory.generate(
            client, "短期反转类因子", feedback=lib.feedback_text(last_evals),
            tools=lib.tools_text())
        metrics = {"error": "未评测"}
        ic = pd.Series(dtype=float)
        try:
            fn = safe_exec_function(rec.code)
            metrics = evaluate_function(fn, data, fwd)
            ic = pd.Series(dtype=float) if "error" in metrics else \
                _ic_series(fn, data, fwd)
        except ValueError as e:
            metrics = {"error": str(e)}
        ok, reason = (False, metrics.get("error", "")) if "error" in metrics \
            else lib.admit(rec, ic, metrics)
        last_evals.append({"factor_id": rec.factor_id, "metrics": metrics,
                           "admitted": ok, "reason": reason})

    os.makedirs(RUN_DIR, exist_ok=True)
    result = {
        "route_A_gene_ga": {
            "candidates": ga_candidates,
            "convergence_history": searcher.history,
            "note": "个体表达式可追溯基因来源; IS选优/VAL观察/OOS未接触",
        },
        "route_B_func_gen": {
            "rounds": last_evals,
            "library_size": len(lib.manifest["entries"]),
            "library_ids": [e["factor_id"] for e in lib.manifest["entries"]],
            "dedup_rule": f"|RankIC相关|>{CORR_HARD_LIMIT} 拒绝 + 代码指纹去重",
        },
    }
    out = os.path.join(RUN_DIR, "hybrid_result.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("GA candidates:", [(c["expression"][:40], round(c["is_icir"], 3))
                              for c in ga_candidates])
    print("func rounds:", [(e["factor_id"], e["admitted"], e.get("reason", ""))
                           for e in last_evals])
    print("result ->", out)
    return 0


def _ic_series(fn, data, fwd) -> pd.Series:
    from certalpha.prescreen import daily_rank_ic
    fac = fn(data).reindex(fwd.index)
    return daily_rank_ic(fac, fwd)


if __name__ == "__main__":
    raise SystemExit(main())
