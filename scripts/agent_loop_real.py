"""P0-2 真闭环实调验证 — 真实 DeepSeek + 真实面板 + 完整闸门链.

用法:
    CERTALPHA_API_KEY=sk-... python scripts/agent_loop_real.py [--rounds 20]

与 p02_deepseek_probe.py(单轮 propose 采样)的区别: 本脚本跑完整
run_agent_loop 闭环——LLM 提假设 → 全链验证(预筛/DSR/分段/PBO/holdout)
→ 淘汰统计回注 → 再迭代。验证的是「AI 驱动」是否真正成立, 而不只是
JSON 服从率。

统计项:
    propose 成功率 / 判定分布 / 表达式语法有效数 / RAG 引用率 /
    家族多样性 / 前半程 vs 后半程家族分布(反馈是否改变生成方向)
key 不落盘: 仅经环境变量传入, 统计摘要不含任何 key。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from certalpha.autoreport import build_report
from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
from certalpha.live_feed import LiveFeed
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds

from certalpha._paths import CACHE_DIR, NOTES_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "d3_agent_real")
QUERY = "A股截面因子挖掘 因子构建 异象"
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--synth", action="store_true",
                    help="合成数据模式: 验证 AI 自主挖出入池因子的成功路径(无 holdout, 默认预筛)")
    args = ap.parse_args()

    import os
    if not os.environ.get("CERTALPHA_API_KEY"):
        print("需设置 CERTALPHA_API_KEY 环境变量(不落盘, 仅本次运行)")
        sys.exit(2)

    t_all = time.perf_counter()
    data_payload: dict = {}
    if args.synth:
        rng = __import__("numpy").random.default_rng(2026)
        import numpy as np
        n_days, n_stk = 300, 40
        dts = pd.bdate_range("2025-01-02", periods=n_days)
        cc = [f"SZ{i:05d}" for i in range(n_stk)]
        latent = rng.normal(0, 1, (n_days, n_stk))
        for t in range(1, n_days):
            latent[t] += 0.8 * latent[t - 1]
        mkt = rng.normal(0, 0.01, (n_days, 1))
        idio = rng.normal(0, 0.02, (n_days, n_stk))
        rets = pd.DataFrame(0.010 * latent / latent.std() + mkt * 0.5 + idio,
                            index=dts, columns=cc)
        panel = 50.0 * np.exp(rets.cumsum())
        fwd = panel.shift(-5) / panel - 1
        wd = Path(str(Path(WORKDIR).parent) + "/agent_loop_synth")
        cfg = OrchestratorConfig(workdir=str(wd))   # 默认预筛(0.02/0.3), 合成 IC 强
        data_payload = {"source": "合成面板(成功路径验证)",
                        "n_stocks": n_stk, "n_days": n_days,
                        "fields": ["close"], "qc": "synthetic"}
        print(f"[0] 合成面板 {n_stk} 股 × {n_days} 日 (成功路径验证)")
    else:
        bundle = build_panel(CACHE_DIR)
        close = bundle.close[bundle.codes]
        panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
        fwd = build_fwd_returns(close, 5,
                                open_=bundle.open_[bundle.codes],
                                timing="next_open")
        data_payload = {
            "source": "本地HS300后复权快照(data/exp_data)+PIT成分(data/pit_cache)",
            "n_stocks": len(bundle.codes), "n_days": int(len(close)),
            "fields": ["close", "open", "high", "low", "volume", "amount"],
            "qc": {"passed": len(bundle.codes),
                   "excluded": len(bundle.excluded)},
        }
        print(f"[0] 面板 {close.shape[1]} 股 × {len(close)} 日")
        wd = Path(WORKDIR)
        cfg = OrchestratorConfig(workdir=WORKDIR, prescreen=PRESCREEN,
                                 holdout_start="2024-01-01")

    if wd.exists():
        for p in wd.iterdir():
            if p.is_file():
                p.write_text("", encoding="utf-8")
    wd.mkdir(parents=True, exist_ok=True)

    # ---- 实时落盘: API/数据就绪即建立数据流, 每个因子回测完成即时写本地 ----
    feed = LiveFeed(str(wd), n_rounds_expected=args.rounds)
    feed.data_ready(data_payload)

    client = OpenAICompatClient()
    agent = HypothesisAgent(client=client, notes_dir=NOTES_DIR, kb_top_k=3)
    orch = Orchestrator(cfg)
    orch.live_feed = feed

    print(f"== 真闭环实调: model={client.model} rounds={args.rounds} "
          f"synth={args.synth} ==")
    t0 = time.perf_counter()
    results = orch.run_agent_loop(agent, panel, fwd, n_rounds=args.rounds, query=QUERY)
    loop_s = time.perf_counter() - t0

    # ---- 统计(用每轮 proposed 详情, 台账 rejection 路径不存表达式) ----
    n = len(results)
    n_propose_ok = sum(1 for r in results if r["status"] != "propose_failed")
    from collections import Counter
    verdict_c = Counter(r["status"] for r in results)
    expr_ok = 0
    fams: list[str] = []
    kb_hits = 0
    with_cite = 0
    for r in results:
        p = r.get("proposed") or {}
        e = str(p.get("expression", ""))
        try:
            compile(e, "<f>", "eval")
            expr_ok += 1
        except (SyntaxError, TypeError):
            pass
        fams.append(str(p.get("params", {}).get("family", "?")))
        if p.get("kb_docs"):
            with_cite += 1
            kb_hits += len(p["kb_docs"])
    fam_first = Counter(fams[:n // 2])
    fam_second = Counter(fams[n // 2:])

    summary = {
        "rounds": n,
        "propose_success": n_propose_ok,
        "propose_success_rate": round(n_propose_ok / n, 3) if n else 0,
        "verdict_distribution": dict(verdict_c),
        "expression_syntax_ok": expr_ok,
        "factors_with_citation": with_cite,
        "family_first_half": dict(fam_first.most_common(5)),
        "family_second_half": dict(fam_second.most_common(5)),
        "avg_s_per_round": round(loop_s / n, 1) if n else 0,
        "total_s": round(loop_s, 1),
        "mode": "synth" if args.synth else "real",
        "holdout_start": None if args.synth else "2024-01-01",
        "pool_factors": orch.pool.ids(),
        "rounds_detail": [
            {
                "seq": i + 1,
                "factor_id": r.get("factor_id", "?"),
                "status": r.get("status", "?"),
                "stages": list(r.get("stages", {}).keys()),
                "expression": (r.get("proposed") or {}).get("expression", ""),
                "family": (r.get("proposed") or {}).get("params", {}).get("family", "?"),
                "kb_docs": (r.get("proposed") or {}).get("kb_docs", []),
            }
            for i, r in enumerate(results)
        ],
    }
    (wd / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== 验证统计 ==")
    print(f"  轮次 {n} ｜ propose 成功率 {n_propose_ok}/{n}"
          f" ({summary['propose_success_rate']:.0%}) ｜ 平均 {summary['avg_s_per_round']}s/轮")
    print(f"  判定分布: {dict(verdict_c)}")
    print(f"  表达式语法有效: {expr_ok}/{n} ｜ 带引用: {with_cite}/{n}")
    print(f"  前半程家族: {dict(fam_first.most_common(4))}")
    print(f"  后半程家族: {dict(fam_second.most_common(4))}")
    print(f"  摘要: {wd / 'validation_summary.json'}")

    # ---- 收尾: 实时流封口 + 自动图文报告(markdown + PNG) ----
    feed.finish({"rounds": n, "propose_success": n_propose_ok,
                 "verdict_distribution": dict(verdict_c),
                 "pool_factors": orch.pool.ids()})
    rep = build_report(str(wd))
    print(f"  实时流: {feed.results_path} ｜ 进度快照: {feed.status_path}")
    print(f"  图文报告: {rep['report_md']} ｜ 图表 {len(rep['charts'])} 张: "
          f"{[Path(c).name for c in rep['charts']]}")
    sys.exit(0 if n_propose_ok / max(n, 1) >= 0.8 else 1)


if __name__ == "__main__":
    main()
