"""三路线对照实验 (复审优先级 5): 等预算 LLM vs 随机 DSL vs 规则模板.

公平性设计:
  * 三路线各尝试 N 次(同一探索预算), 同一数据(D3 真实面板),
    同一评估协议(同 OrchestratorConfig → 同 protocol_hash)。
  * 全部候选过同一全链闸门(编译/前视/预筛/fullcheck), 统计各阶段通过率。
  * 不开 holdout(不消耗一次性封存) —— 对照实验只比较"生成路线"的候选质量。

路线定义:
  * llm        : LLM 生成假设。两种模式:
                  - 默认: 预埋研报启发假设(离线 ScriptedClient 回放, 离线可复现)
                  - --llm-real : 真实 DeepSeek 在线生成(需 CERTALPHA_API_KEY)
                  - --llm-real --llm-rag : 在线生成 + 接研报知识库 RAG +
                    多样性注入(已提出候选家族统计, 抑制同族重复) —— 完整形态
  * random_dsl : 白名单 DSL 随机组合(rank/delay/ts_mean/ts_std/ts_delta/corr/slp + 随机窗口)。
  * template   : 经典因子模板参数扰动(动量/反转/低波/缩量/量比/乖离/波动率/SLP)。

输出: certalpha_runs/route_benchmark/benchmark_summary.json + 对照表打印。
摘要只报告明细支持的计数和比较，不推断统计显著性或因果效果。
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds
from certalpha.spec import FactorSpec, LabelSpec, Source

from certalpha._paths import CACHE_DIR, RUNS_DIR
from certalpha.route_benchmark_report import ROUTES, build_summary, encode, replace

OUT_DIR = os.path.join(RUNS_DIR, "route_benchmark")
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)
SEED = 2026

# ---------------------------------------------------------------------------
# 路线 1: LLM 预埋研报启发假设(离线回放, 模拟 LLM 提假设)
# ---------------------------------------------------------------------------
LLM_SPECS = [
    ("动量延续", "rank(close / delay(close, 21) - 1)", {"window": 21},
     "历史动量强者短期延续(截面动量异象, 行为金融过度反应)"),
    ("反转超跌", "rank(-(close / delay(close, 21) - 1))", {"window": 21},
     "短期超跌反弹(反转异象, 流动性提供者补偿)"),
    ("低波溢价", "rank(-ts_std(close / delay(close, 1) - 1, 20))", {"window": 20},
     "低波动股票风险调整后收益占优(低波异象)"),
    ("缩量企稳", "rank(-(volume / ts_mean(volume, 20)))", {"window": 20},
     "缩量代表抛压衰竭, 后续企稳(成交量萎缩异象)"),
    ("量价背离", "rank(corr(close, volume, 20))", {"window": 20},
     "价量正相关强化趋势, 背离预示反转(量价关系)"),
    ("乖离回归", "rank(close / ts_mean(close, 20) - 1)", {"window": 20},
     "价格偏离均线过大将均值回归(乖离率异象)"),
    ("波动率收缩", "rank(-ts_std(close, 60))", {"window": 60},
     "长期波动率收缩后风险溢价上升(波动率集聚)"),
    ("SLP拐点", "rank(slp(close, 0.8))", {"delta_p": 0.8},
     "价格趋势拐点斜率预示反转(广发SLP)"),
    # ---- 扩充至 30 个研报启发假设(价量可构造的异象代理) ----
    ("52周高点距离", "rank(close / delay(close, 250) - 1)", {"window": 250},
     "距 52 周高点越近, 动量/锚定效应越强(52周高点异象)"),
    ("隔夜收益", "rank(open / delay(close, 1) - 1)", {},
     "隔夜跳空收益的信息含量(隔夜/日内收益分割异象)"),
    ("日内振幅", "rank((high - low) / close)", {},
     "日内波动大=分歧大, 后续反转(日内振幅异象)"),
    ("量价滞后相关", "rank(corr(delay(close, 5), volume, 20))", {"window": 20},
     "滞后量价相关性预测趋势持续性(量价领先滞后)"),
    ("60日均线乖离", "rank(close / ts_mean(close, 60) - 1)", {"window": 60},
     "长期乖离过大均值回归(60日均线乖离)"),
    ("短期加速反转", "rank(-(ts_delta(close, 5) / ts_std(close, 20)))", {"window": 20},
     "短期加速下跌后超跌反弹(加速反转)"),
    ("波动率变化", "rank(-(ts_std(close, 20) - ts_std(close, 60)))", {},
     "波动率收缩/扩张的相位变化(波动率集聚)"),
    ("量比动能", "rank(volume / delay(volume, 20))", {"window": 20},
     "成交额放大伴随价格趋势(量比动能)"),
    ("中期突破", "rank(close / delay(close, 60) - 1)", {"window": 60},
     "中期趋势突破延续(60日动量)"),
    ("低波动量合成", "rank(-ts_std(close, 20)) * rank(close / delay(close, 20) - 1)",
     {"window": 20},
     "低波动+动量双条件筛选(低波动量联合异象)"),
    ("日内反转", "rank(-(close / open - 1))", {},
     "日内冲高回落的反转信号(日内反转异象)"),
    ("双均线交叉", "rank(ts_mean(close, 5) - ts_mean(close, 20))", {"window": 20},
     "短长均线交叉的趋势信号(均线系统)"),
    ("跳空缺口", "rank(open / delay(close, 1) - 1)", {},
     "向上跳空的信息含量(缺口异象)"),
    ("长周期反转", "rank(-(close / delay(close, 60) - 1))", {"window": 60},
     "长期超涨后的反转(长期反转异象)"),
    ("量价同步", "rank(close / delay(close, 20) - 1) + rank(volume / ts_mean(volume, 20))",
     {"window": 20},
     "价量同步强化趋势(量价配合)"),
    ("波动调整突破", "rank(close / delay(close, 20) - 1) / (ts_std(close, 20) + 1e-9)",
     {"window": 20},
     "波动调整后的价格突破(波动标准化动量)"),
    ("隔夜动量", "rank(delay(open, 1) / delay(close, 2) - 1)", {},
     "隔夜收益的动量延续(隔夜动量)"),
    ("价格z-score", "rank((close - ts_mean(close, 20)) / ts_std(close, 20))", {"window": 20},
     "价格相对均线的标准化位置(布林带位置)"),
    ("量能突变", "rank(volume / ts_mean(volume, 5) - 1)", {"window": 5},
     "量能突变预示信息冲击(放量异象)"),
    ("短周期低波", "rank(-ts_std(close / delay(close, 1) - 1, 5))", {"window": 5},
     "短周期低波动溢价(短波低波异象)"),
    ("反转+缩量", "rank(-(close / delay(close, 10) - 1)) * rank(-(volume / ts_mean(volume, 10)))",
     {"window": 10},
     "超跌且缩量的底部信号(反转+缩量联合)"),
    ("高开低走", "rank(-(close / open - 1) * (high - low) / close)", {},
     "高开后回落幅度大=抛压(高开低走异象)"),
]


# ---------------------------------------------------------------------------
# 路线 2: 随机 DSL(白名单算子随机组合)
# ---------------------------------------------------------------------------
def random_dsl(rng: random.Random) -> str:
    w1 = rng.choice([5, 10, 20, 21, 22, 60])
    w2 = rng.choice([5, 10, 20, 60])
    w3 = rng.choice([5, 20, 60])
    cands = [
        f"rank(ts_mean(close, {w1}) / ts_std(close, {w2}) - 1)",
        f"rank(-(close / delay(close, {w1}) - 1))",
        f"rank(close / delay(close, {w1}) - 1)",
        f"rank(close / ts_mean(close, {w1}) - 1)",
        f"rank(-(volume / ts_mean(volume, {w1})))",
        f"rank(volume / ts_mean(volume, {w1}))",
        f"rank(corr(close, volume, {w3}))",
        f"rank(ts_delta(close, {w1}))",
        f"rank(-ts_std(close / delay(close, 1) - 1, {w2}))",
        f"rank(ts_std(close, {w2}))",
        f"rank(close) - rank(delay(close, {w1}))",
        f"rank(close) + rank(slp(close, 0.8))",
    ]
    return rng.choice(cands)


# ---------------------------------------------------------------------------
# 路线 3: 规则模板(经典因子, 参数扰动)
# ---------------------------------------------------------------------------
TEMPLATES = [
    ("momentum", "rank(close / delay(close, {w}) - 1)"),
    ("reversal", "rank(-(close / delay(close, {w}) - 1))"),
    ("lowvol", "rank(-ts_std(close / delay(close, 1) - 1, {w}))"),
    ("shrink_vol", "rank(-(volume / ts_mean(volume, {w})))"),
    ("volume_ratio", "rank(volume / ts_mean(volume, {w}))"),
    ("bias", "rank(close / ts_mean(close, {w}) - 1)"),
    ("vol_60d", "rank(-ts_std(close, {w}))"),
    ("slp", "rank(slp(close, 0.8))"),
]
TEMPLATE_WINDOWS = [5, 10, 20, 21, 22, 60]


def mk(fid: str, expr: str, params: dict, rationale: str) -> FactorSpec:
    return FactorSpec(factor_id=fid, hypothesis=fid, economic_rationale=rationale,
                      expression=expr, params=params, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["route_benchmark"]))


def run_route(route, budget, propose, evaluate):
    """One row per attempted proposal; retain repeated expressions and failed ordinals."""
    rows = []
    pending = []
    for i in range(budget):
        fid = f"{ROUTES[route]}_{i:02d}"
        row = dict(factor_id=fid, expression=None, pre_passed=None, mean_rankic=None, icir=None)
        rows.append(row)
        try:
            spec = propose(i)
            spec.factor_id = fid
            if not isinstance(spec.expression, str) or not spec.expression.strip():
                raise ValueError("empty expression")
        except Exception as exc:
            row.update(status="generation_failed", error_type=type(exc).__name__)
            continue
        row["expression"] = spec.expression
        pending.append((row, spec))
    for row, spec in pending:
        try:
            record = evaluate(spec)
        except Exception as exc:
            row.update(status="evaluation_failed", error_type=type(exc).__name__)
            continue
        screen = record["stages"].get("prescreen", {})
        row.update(status=record["status"], pre_passed=screen.get("passed", False),
                   mean_rankic=screen.get("mean_rankic"), icir=screen.get("icir"))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=30,
                    help="每路线候选数(等预算, 默认 30)")
    ap.add_argument("--llm-real", action="store_true",
                    help="LLM 路线用真实 DeepSeek 在线生成(需 CERTALPHA_API_KEY); "
                         "默认用预埋研报启发假设(离线 LLM 模拟, 可复现)")
    ap.add_argument("--llm-rag", action="store_true",
                    help="LLM 路线接研报知识库 RAG + 多样性注入(仅配合 --llm-real; "
                         "默认裸 LLM 对照, 用于量化 RAG 的边际价值)")
    args = ap.parse_args()
    if args.llm_rag and not args.llm_real:
        print("--llm-rag 需配合 --llm-real 使用")
        sys.exit(2)
    budget = args.budget

    if budget <= 0 or (not args.llm_real and budget > len(LLM_SPECS)):
        ap.error("预算必须为正，离线模式不可超过预埋候选数")
    t_all = time.perf_counter()
    bundle = build_panel(CACHE_DIR)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    fwd = build_fwd_returns(close, 5,
                            open_=bundle.open_[bundle.codes],
                            timing="next_open")

    rng = random.Random(SEED)
    cfg = OrchestratorConfig(workdir=tempfile.mkdtemp(prefix="route_bench_"),
                             prescreen=PRESCREEN,
                             use_global_trial_ledger=False)   # 对照实验不污染全局 trial
    orch = Orchestrator(cfg)

    if args.llm_real:
        if not os.environ.get("CERTALPHA_API_KEY"):
            ap.error("--llm-real 需设置 CERTALPHA_API_KEY")
        from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
        from certalpha._paths import NOTES_DIR
        agent = HypothesisAgent(client=OpenAICompatClient(), notes_dir=NOTES_DIR if args.llm_rag else "")
        prior = []

        def llm(i):
            spec = agent.propose(prior, seq=i + 1, prior_candidates=prior)
            prior.append({"expression": spec.expression, "params": spec.params})
            return spec
    else:
        def llm(i):
            _, expr, params, rationale = LLM_SPECS[i]
            return mk(f"llm_{i:02d}", expr, params, rationale)

    def template(i):
        name, tpl = TEMPLATES[i % len(TEMPLATES)]
        w = rng.choice(TEMPLATE_WINDOWS)
        return mk(f"tpl_{i:02d}", tpl.format(w=w), {"window": w, "family": name}, f"经典模板 {name}")

    generators = {"llm": llm, "random_dsl": lambda i: mk(f"rnd_{i:02d}", random_dsl(rng), {},
                                                         "随机白名单DSL组合"), "template": template}
    details = {k: run_route(k, budget, generators[k], lambda spec: orch.process(spec, panel, fwd))
               for k in ROUTES}
    raw = encode(details)
    summary = build_summary(raw, {
        "note": "同一开发期数据、评估协议与尝试预算，未开启最终封存测试。",
        "budget_per_route": budget,
        "llm_mode": "real_deepseek" if args.llm_real else "offline_scripted(预埋研报启发假设, 可复现)",
        "llm_rag": args.llm_rag,
        "profile": "legacy_reproduction(对照用, 不开严格约束/不开holdout)",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    replace(out / "benchmark_details.json", raw)
    replace(out / "benchmark_summary.json", encode(summary))
    print(summary["conclusion"])
    print(f"== 完成 {time.perf_counter()-t_all:.1f}s, 产出见 {OUT_DIR} ==")


if __name__ == "__main__":
    main()
