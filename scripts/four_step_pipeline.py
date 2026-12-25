"""四步流水线主脚本: 批量生成 → 评估筛选(分层回测+三档分类) → 多因子合成 → 迭代进化(低冗余).

用法:
    .venv/Scripts/python scripts/four_step_pipeline.py --cache "D:/.../akshare_cache/hs300"
    .venv/Scripts/python scripts/four_step_pipeline.py --rounds 3 --n-seeds 12

产出: certalpha_runs/four_step_<ts>/  (grades.json / synth_evals.json / summary.json)
"""
from __future__ import annotations
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import json, os, sys, time, random, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec, LabelSpec, Source
from certalpha.pipeline import (
    layer_backtest, classify_factors, low_redundancy_select,
    ic_weighted_combine, ridge_combine, batch_generate,
)

CACHE_DEFAULT = _ca_path('CERTALPHA_WS_ROOT', r"\data\exp_data\akshare_cache\hs300")
RUNS_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "certalpha_runs")

# 种子因子 (2026-09: 从已验证的绿通道候选族 + 知识库经典族)
SEEDS = [
    "rank(-close/delay(close,5)+1)",                    # 5日反转 (过预筛, holdout 最近)
    "rank(-close/delay(close,15)+1)",                   # 15日反转
    "rank(-close/delay(close,21)+1)",                   # 21日反转
    "rank(-close/delay(close,30)+1)",                   # 30日反转
    "rank(-(close-open)/open*rank(volume/ts_mean(volume,5)))",  # 开盘量价
    "rank(-(close/delay(close,5)-1)-(close/delay(close,21)-1))", # 多周期反转
    "rank(-(close/delay(close,5)-1)/ts_std(close/delay(close,5)-1,5))",  # 波动率调整反转
    "rank(ts_delta(close,5))",                          # 价格变化
    "rank(volume/ts_mean(volume,5))",                   # 放量
    "rank(-volume/ts_mean(volume,20))",                 # 缩量
    "rank(close-ema(close,10))",                        # 价格偏离均线
    "rank((close-ts_min(close,20))/(ts_max(close,20)-ts_min(close,20)+0.01))",  # 价格位置
]

def build_environment(cache_dir: str):
    bundle = build_panel(cache_dir)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes], timing="next_open")
    return bundle, panel, fwd

def evaluate_expression(expr: str, panel, fwd, thresh) -> dict | None:
    """编译 + 预筛 + 分层回测, 返回评估 dict (None = 编译失败)."""
    try:
        spec = FactorSpec(factor_id="", hypothesis="", economic_rationale="",
                          expression=expr, params={}, label=LabelSpec(horizon=5),
                          source=Source(kb_docs=["four_step"]))
        fn = compile_expression(spec, panel)
        factor = fn(panel)
    except Exception:
        return None
    try:
        pr = prescreen(fn, panel, fwd, thresh)
    except Exception:
        return None
    lr = layer_backtest(factor, fwd, n_groups=5)
    return {
        "factor_id": "",
        "expression": expr,
        "passed": pr.passed,
        "mean_rankic": pr.mean_rankic,
        "icir": pr.icir,
        "coverage": pr.coverage,
        "monthly_pos_share": pr.monthly_ic_pos_share,
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
        "monotonic": lr.monotonic,
        "factor": factor,
        "failures": pr.failures,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE_DEFAULT)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--n-per-route", type=int, default=15)
    ap.add_argument("--corr-threshold", type=float, default=0.6)
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    workdir = Path(RUNS_ROOT) / f"four_step_{ts}"
    workdir.mkdir(parents=True, exist_ok=True)

    thresh = PrescreenThresholds(0.01, 0.05, 0.80)
    bundle, panel, fwd = build_environment(args.cache)
    seeds = SEEDS[: args.n_seeds]
    print(f"== 四步流水线 == 缓存 {args.cache}")
    print(f"== 面板 {len(bundle.codes)} 股 × {len(panel)} 日 ({panel.index[0].date()}~{panel.index[-1].date()})")
    print(f"== 种子 {len(seeds)} | 迭代 {args.rounds} 轮 | 冗余阈 {args.corr_threshold}")

    all_evals: dict[str, dict] = {}      # expr -> eval dict (含 factor)
    pool: list[str] = []                 # 合格+精英表达式 (低冗余选择后)
    pool_factors: dict[str, pd.DataFrame] = {}
    pool_scores: dict[str, float] = {}
    round_log = []

    # ---- Step1 + Step2 + Step4 迭代 ----
    for rnd in range(1, args.rounds + 1):
        print(f"\n─── 第 {rnd} 轮 ───")
        rng = random.Random(100 + rnd)
        # Step1: 批生成 (种子 + 变异/交叉)
        candidates = set(seeds)
        # 从当前池派生新候选 (进化)
        base = pool if pool else seeds
        for _ in range(args.n_per_route):
            e1, e2 = rng.choice(base), rng.choice(base)
            # 简单变异: 换窗口
            import re
            def _mutate(expr: str) -> str:
                wins = [5, 10, 15, 21, 30, 60]
                m = re.search(r"delay\(close,(\d+)\)", expr)
                if m:
                    return expr.replace(m.group(0), f"delay(close,{rng.choice(wins)})")
                return expr
            # 简单交叉: 拆括号重组 (保守, 保证语法安全)
            def _cross(ea: str, eb: str) -> str:
                return ea  # 变异为主, 交叉由 GeneSplice 路线提供
            candidates.add(_mutate(e1))
            candidates.add(_mutate(e2))
            candidates.add(_cross(e1, e2))

        # Step2: 评估
        new_evals = []
        for expr in sorted(candidates):
            if expr in all_evals:
                ev = all_evals[expr]
            else:
                ev = evaluate_expression(expr, panel, fwd, thresh)
                if ev is not None:
                    all_evals[expr] = ev
            if ev is not None and ev["passed"]:
                new_evals.append(ev)

        print(f"候选 {len(candidates)} → 预筛通过 {len(new_evals)}")

        # 三档分类
        if new_evals:
            grades = classify_factors(new_evals)
            elites = [g for g in grades if g.grade == "精英"]
            quals = [g for g in grades if g.grade == "合格"]
            print(f"  精英 {len(elites)} | 合格 {len(quals)} | 无效 {len(grades)-len(elites)-len(quals)}")
            for g in elites + quals[:3]:
                print(f"    [{g.grade}] {g.factor_id or g.expression[:60]} IC={g.mean_rankic:.4f} "
                      f"ICIR={g.icir:.3f} spread_t={g.spread_t:+.2f} score={g.composite:.0f}")

            # 更新池: 精英 + 合格 进池
            admit = [g for g in grades if g.grade in ("精英", "合格")]
            for g in admit:
                expr = g.expression
                if expr not in pool:
                    pool.append(expr)
                    pool_factors[expr] = all_evals[expr]["factor"]
                    pool_scores[expr] = g.composite
        else:
            grades = []
            print("  无候选过预筛")

        # Step4: 低冗余门槛 (对池内做相关矩阵贪心)
        if len(pool) > 1:
            kept = low_redundancy_select(pool_factors, pool_scores,
                                         corr_threshold=args.corr_threshold, keep_ratio=1.0)
            removed = [e for e in pool if e not in kept]
            print(f"  池 {len(pool)} → 低冗余保留 {len(kept)} (剔 {len(removed)} 冗余)")
            pool = kept
            pool_factors = {e: pool_factors[e] for e in pool}
            pool_scores = {e: pool_scores[e] for e in pool}

        round_log.append({
            "round": rnd,
            "candidates": len(candidates),
            "prescreen_passed": len(new_evals),
            "elite": len([g for g in grades if g.grade == "精英"]),
            "qualified": len([g for g in grades if g.grade == "合格"]),
            "pool_size": len(pool),
        })

    # ---- Step3: 多因子合成 (在最终池上) ----
    print(f"\n─── 多因子合成 (池 {len(pool)} 因子) ───")
    synth_results = {}
    if pool:
        # 1) 线性 IC 加权
        ic_vals = {e: all_evals[e]["mean_rankic"] for e in pool}
        lin = ic_weighted_combine(pool_factors, ic_vals, list(pool))
        lin_ev = evaluate_expression_combine(lin, fwd, panel)
        synth_results["ic_weighted"] = {"method": "linear_ic_weight", **lin_ev}

        # 2) 岭回归 (机器学习兜底) — R22 优化五: VIF 筛查剔除共线因子
        ridge, meta = ridge_combine(pool_factors, fwd, list(pool), alpha=1.0,
                                    vif_threshold=10.0)
        ridge_ev = evaluate_expression_combine(ridge, fwd, panel)
        if meta.get("vif", {}).get("removed"):
            print(f"  (VIF 筛查剔除共线: {meta['vif']['removed']})")
        synth_results["ridge"] = {"method": "ridge_regression_vif", "meta": meta, **ridge_ev}

        # 3) 等权 (基线)
        eq = ic_weighted_combine(pool_factors, {e: 1.0 for e in pool}, list(pool))
        eq_ev = evaluate_expression_combine(eq, fwd, panel)
        synth_results["equal_weight"] = {"method": "equal_weight", **eq_ev}

        # 3.5) R22 优化二: 分层模板搜索 (模板+低相关填充+GP变异) — 无 LLM 确定性路线
        try:
            from certalpha.combination import layered_template_search
            layered = layered_template_search(
                [{"expression": e} for e in pool], pool_factors, fwd,
                panel=panel, max_candidates=4)
            for li, c in enumerate(layered[:2]):
                synth_results[f"layered_{li + 1}"] = {
                    "method": "layered_template_gp",
                    "expression": c.expression,
                    "parents": c.parents,
                    "rationale": c.rationale,
                    "mean_rankic": c.mean_rankic,
                    "icir": c.icir,
                    "spread": c.spread,
                    "spread_t": c.spread_t,
                }
        except Exception as e:
            print(f"  (分层模板搜索不可用: {e})")

        # 4) LLM 语义组合 (EvoAlpha 交叉 + Alpha-GPT 打磨/解译) — 可选, 需 CERTALPHA_API_KEY
        llm_comb = None
        if os.environ.get("CERTALPHA_API_KEY") or os.path.exists(
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "providers.json")):
            try:
                from certalpha.combination import (
                    LLMCombinationSearch, polish_combination_idea,
                    explain_combined_expression, deterministic_combinations,
                )
                from certalpha.llm_adapter import OpenAICompatClient
                from certalpha.combination import NegativeCaseLibrary
                client = OpenAICompatClient()
                # R22 优化四: 负向案例库 (失败组合 → 负面提示词 → 自进化)
                fail_lib_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "certalpha_runs", "negative_cases.jsonl")
                failure_lib = NegativeCaseLibrary(path=fail_lib_path)
                pool_summary = [
                    {"expression": e, "mean_rankic": all_evals[e]["mean_rankic"],
                     "icir": all_evals[e]["icir"],
                     "spread_t": all_evals[e]["spread_t"],
                     "coverage": all_evals[e]["coverage"],
                     "rationale": "池内合格因子"}
                    for e in pool]
                searcher = LLMCombinationSearch(
                    client, panel, fwd, pool_summary,
                    n_gen=2, n_per_gen=3,
                    factor_panels=pool_factors,      # R22 优化一: 相关性矩阵注入
                    failure_lib=failure_lib,         # R22 优化四: 负向案例库
                    run_stability=True,              # R22 优化三: 参数敏感性门槛
                    run_extreme=True,                # R22 优化六: 极端值鲁棒性
                )
                combos = searcher.run()
                best_combos = [c for c in combos if c.valid][:2]
                for ci, c in enumerate(best_combos):
                    synth_results[f"llm_combine_{ci + 1}"] = {
                        "method": "llm_semantic_combination",
                        "expression": c.expression,
                        "parents": c.parents,
                        "rationale": c.rationale,
                        "mean_rankic": c.mean_rankic,
                        "icir": c.icir,
                        "spread": c.spread,
                        "spread_t": c.spread_t,
                    }
                if best_combos:
                    try:
                        synth_results["llm_polished_idea"] = {
                            "method": "alpha_gpt_polish",
                            "text": polish_combination_idea(client, pool_summary),
                        }
                        synth_results["llm_explain"] = {
                            "method": "alpha_gpt_explain",
                            "text": explain_combined_expression(client, best_combos[0].expression),
                        }
                    except Exception as e:
                        print(f"  (AlphaGPT 打磨/解译失败: {e})")
                llm_comb = synth_results
            except Exception as e:
                print(f"  (LLM 语义组合不可用: {e})")
        if llm_comb is None:
            print("  (LLM 语义组合跳过: 无 CERTALPHA_API_KEY)")

        for name, r in synth_results.items():
            if name in ("llm_polished_idea", "llm_explain"):
                print(f"  {name:14s} {r.get('text', '')[:60]}")
            else:
                print(f"  {name:14s} IC={r['mean_rankic']:+.4f} ICIR={r['icir']:.3f} "
                      f"spread={r['spread']:+.5f} spread_t={r['spread_t']:+.2f}")

    # ---- 汇总落盘 ----
    grades_out = []
    for expr, ev in all_evals.items():
        if ev.get("passed"):
            grades_out.append({
                "expression": expr,
                "mean_rankic": ev["mean_rankic"],
                "icir": ev["icir"],
                "coverage": ev["coverage"],
                "spread": ev["spread"],
                "spread_t": ev["spread_t"],
                "monotonic": ev["monotonic"],
                "passed": True,
            })
    summary = {
        "panel": {"stocks": len(bundle.codes), "days": len(panel),
                  "start": str(panel.index[0].date()), "end": str(panel.index[-1].date())},
        "seeds": seeds,
        "rounds": round_log,
        "pool": pool,
        "synth": {k: {kk: vv for kk, vv in v.items() if kk != "meta"} for k, v in synth_results.items()},
        "total_candidates": len(all_evals),
        "prescreen_passed": len(grades_out),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (workdir / "grades.json").write_text(json.dumps(grades_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (workdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n== 完成 == 产出 {workdir}")
    print(f"总候选 {len(all_evals)} | 预筛通过 {len(grades_out)} | 池 {len(pool)} 因子")


def evaluate_expression_combine(composite: pd.DataFrame, fwd: pd.DataFrame,
                                panel: pd.DataFrame) -> dict:
    """对合成因子直接算 IC/ICIR/分层 (不走表达式编译)."""
    ics = []
    for d in fwd.index:
        x = composite.loc[d].to_numpy(dtype=float)
        y = fwd.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            from scipy.stats import spearmanr
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    if len(ics) < 20:
        return {"mean_rankic": 0.0, "icir": 0.0, "spread": 0.0, "spread_t": 0.0}
    arr = np.asarray(ics)
    mean_ic = float(arr.mean())
    std_ic = float(arr.std(ddof=1))
    lr = layer_backtest(composite, fwd, n_groups=5)
    return {
        "mean_rankic": round(mean_ic, 5),
        "icir": round(mean_ic / std_ic if std_ic > 1e-12 else 0.0, 4),
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
        "monotonic": lr.monotonic,
    }


if __name__ == "__main__":
    main()