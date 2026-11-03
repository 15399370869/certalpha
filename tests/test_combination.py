"""多因子组合 combination.py 单元测试 (EvoAlpha 语义组合 + Alpha-GPT 打磨/解译).

运行: .venv/Scripts/python tests/test_combination.py
"""
import sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from certalpha.combination import (
    extract_combined_alpha, _validate_combined_expression, render_combination_prompt,
    evaluate_combined_expression, LLMCombinationSearch, CombinedCandidate,
    polish_combination_idea, explain_combined_expression, deterministic_combinations,
)
from certalpha.llm_adapter import MockClient, ScriptedClient

_passed = 0
_total = 0


def check(cond, msg):
    global _passed, _total
    _total += 1
    if cond:
        _passed += 1
    else:
        print(f"  [FAIL] {msg}")


def _mk_panel(n_days=200, n_stocks=80, seed=3):
    """均值回归价格面板 (AR(1) ρ=0.95, 围绕 100), 使反转因子有正 IC."""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    stocks = [f"{i:06d}" for i in range(n_stocks)]
    # AR(1) around 100: p_t = 100 + 0.95*(p_{t-1}-100) + eps, eps~N(0,5)
    p0 = 100.0 + rng.randn(n_stocks) * 10
    prices = np.zeros((n_days, n_stocks))
    prices[0] = p0
    for t in range(1, n_days):
        prices[t] = 100.0 + 0.95 * (prices[t-1] - 100.0) + rng.randn(n_stocks) * 5.0
    panel = pd.DataFrame(prices, index=dates, columns=stocks)
    return panel


def _mk_fwd(panel: pd.DataFrame, h: int = 5) -> pd.DataFrame:
    """5 日未来收益 (next_open 口径简化): r = p_{t+h}/p_t - 1, 首尾 NA."""
    fwd = panel.shift(-h) / panel - 1.0
    return fwd


# ── 提取与校验 ───────────────────────────────────────────────────

def test_extract_combined_alpha():
    text = """Analysis:
- 因子1 解读: 短期反转
- 因子2 解读: 长期趋势
Composition:
- 组合思路: 多周期反转
Combined Alpha:
rank(-close/delay(close,5)+1) + rank(-close/delay(close,30)+1)"""
    assert_ok = extract_combined_alpha(text)
    check(assert_ok == "rank(-close/delay(close,5)+1) + rank(-close/delay(close,30)+1)",
          f"提取 Combined Alpha, 得 {assert_ok}")
    # 无标记时 fallback 取最后表达式
    text2 = "分析完毕\n组合如下\nrank(volume/ts_mean(volume,5))"
    assert_ok2 = extract_combined_alpha(text2)
    check(assert_ok2 == "rank(volume/ts_mean(volume,5))", f"fallback 提取, 得 {assert_ok2}")


def test_extract_combined_alpha_none():
    check(extract_combined_alpha("完全无表达式") is None, "无表达式返回 None")


def test_validate_combined_expression():
    # 合法表达式通过
    check(_validate_combined_expression("rank(-close/delay(close,5)+1)") is None,
          "合法表达式通过")
    # 前视 shift(-N) 拒绝
    check(_validate_combined_expression("rank(close/delay(close,-1))") is not None,
          "shift(-1) 前视拒绝")
    # 负窗口拒绝
    check(_validate_combined_expression("ts_mean(close,-5)") is not None,
          "负窗口参数拒绝")


# ── Prompt 渲染 ──────────────────────────────────────────────────

def test_render_combination_prompt():
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]
    p = render_combination_prompt(pool)
    check("短期反转" in p, "prompt 含经济逻辑")
    check("rank(-close/delay(close,5)+1)" in p, "prompt 含表达式")
    check("0.016" in p or "0.084" in p, "prompt 含统计摘要")


# ── 组合评估 ─────────────────────────────────────────────────────

def test_evaluate_combined_expression_valid():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    # 复合表达式: 5日反转 + 30日反转
    expr = "rank(-close/delay(close,5)+1) + rank(-close/delay(close,30)+1)"
    ev = evaluate_combined_expression(expr, panel, fwd)
    check("error" not in ev or not ev.get("error"), f"无错误, 得 {ev.get('error')}")
    check(ev["passed"], f"过预筛, 得 {ev.get('mean_rankic')}")
    check(abs(ev.get("mean_rankic", 0)) > 0, "IC 非零")


def test_evaluate_combined_expression_invalid():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    # 非法表达式: 越权函数
    ev = evaluate_combined_expression("__import__('os')", panel, fwd)
    check(ev.get("error") or not ev["passed"], "非法表达式被拦截")


# ── LLM 语义组合搜索 ─────────────────────────────────────────────

def test_llm_combination_search_scripted():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]
    scripted = [
        """Analysis:
- 因子1 解读: 5日反转
- 因子2 解读: 30日反转
Composition:
- 组合思路: 多周期反转互补
Combined Alpha:
rank(-close/delay(close,5)+1) + rank(-close/delay(close,30)+1)""",
        """Analysis:
- 因子1 解读: 5日反转
- 因子2 解读: 30日反转
Composition:
- 组合思路: 波动率调整
Combined Alpha:
rank(-(close/delay(close,5)-1)/ts_std(close/delay(close,5)-1,5))""",
    ]
    client = ScriptedClient(scripted)
    searcher = LLMCombinationSearch(client, panel, fwd, pool, n_gen=1, n_per_gen=2)
    results = searcher.run()
    check(len(results) >= 1, f"至少 1 个有效组合, 得 {len(results)}")
    if results:
        check(results[0].valid, "候选有效")
        check(results[0].expression, "表达式非空")
        check(len(results[0].parents) >= 2, "有父代溯源")


def test_llm_combination_search_rejects_invalid():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]
    # LLM 输出非法表达式 → 应被 reject
    client = MockClient("Analysis:\nComposition:\nCombined Alpha:\n__import__('os')")
    searcher = LLMCombinationSearch(client, panel, fwd, pool, n_gen=1, n_per_gen=1)
    results = searcher.run()
    # 非法候选要么不在 results(被过滤), 要么 valid=False
    for r in results:
        check(not r.valid or "os" not in r.expression, "非法表达式被拦截")


def test_llm_combination_search_llm_error():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]

    class _ErrClient:
        def chat(self, system, user):
            raise RuntimeError("LLM 挂了")

    searcher = LLMCombinationSearch(_ErrClient(), panel, fwd, pool, n_gen=1, n_per_gen=1)
    results = searcher.run()
    check(isinstance(results, list), "LLM 错误返回空列表")


def test_llm_combination_search_too_few_pool():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    pool = [{"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
             "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "反转"}]
    client = MockClient("Analysis:\nCombined Alpha:\nrank(-close/delay(close,5)+1)")
    searcher = LLMCombinationSearch(client, panel, fwd, pool, n_gen=1, n_per_gen=1)
    check(searcher.run() == [], "池不足 2 因子返回空")


# ── Alpha-GPT 打磨/解译 ─────────────────────────────────────────

def test_polish_combination_idea():
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]
    client = MockClient("**组合逻辑**: 多周期反转互补\n**权重方案**: 5日:30日 = 1:2")
    out = polish_combination_idea(client, pool)
    check("组合逻辑" in out, f"打磨输出含组合逻辑, 得 {out[:50]}")


def test_polish_combination_idea_llm_error():
    pool = [{"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
             "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "反转"}]

    class _ErrClient:
        def chat(self, system, user):
            raise RuntimeError("挂了")

    out = polish_combination_idea(_ErrClient(), pool)
    check("LLM 不可用" in out, f"LLM 错误优雅降级, 得 {out[:50]}")


def test_explain_combined_expression():
    client = MockClient("该因子捕捉短期+长期反转信号, 逻辑为多周期反转")
    out = explain_combined_expression(client, "rank(-close/delay(close,5)+1)+rank(-close/delay(close,30)+1)")
    check(len(out) > 0, f"解译输出非空, 得 {out[:40]}")


# ── 确定性组合基线 ──────────────────────────────────────────────

def test_deterministic_combinations():
    panel = _mk_panel()
    fwd = _mk_fwd(panel)
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "短期反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月度反转"},
    ]
    # 合成因子面板: 用表达式直接构造(测试环境用 panel 近似)
    panels = {f["expression"]: panel for f in pool}
    results = deterministic_combinations(pool, panels, fwd)
    check("equal_weight" in results, "等权组合存在")
    check("ic_weighted" in results, "IC 加权存在")
    check("directional_weighted" in results, "方向加权存在")
    for name, r in results.items():
        check("mean_rankic" in r, f"{name} 有 mean_rankic")
        check("icir" in r, f"{name} 有 icir")


def main():
    print("== 多因子组合 combination 测试 ==")
    tests = [
        ("提取-CombinedAlpha", test_extract_combined_alpha),
        ("提取-无表达式", test_extract_combined_alpha_none),
        ("校验-表达式", test_validate_combined_expression),
        ("Prompt-渲染", test_render_combination_prompt),
        ("评估-合法", test_evaluate_combined_expression_valid),
        ("评估-非法", test_evaluate_combined_expression_invalid),
        ("LLM组合-Scripted", test_llm_combination_search_scripted),
        ("LLM组合-非法拒绝", test_llm_combination_search_rejects_invalid),
        ("LLM组合-LLM错误", test_llm_combination_search_llm_error),
        ("LLM组合-池不足", test_llm_combination_search_too_few_pool),
        ("AlphaGPT-打磨", test_polish_combination_idea),
        ("AlphaGPT-打磨降级", test_polish_combination_idea_llm_error),
        ("AlphaGPT-解译", test_explain_combined_expression),
        ("基线-确定性组合", test_deterministic_combinations),
    ]
    for name, fn in tests:
        print(f"  [{name}]")
        fn()
    print(f"== 汇总: {_passed} / {_total} ==")
    print('{"passed": %d, "total": %d, "status": "%s"}' % (
        _passed, _total, "pass" if _passed == _total else "fail"))
    sys.exit(0 if _passed == _total else 1)


if __name__ == "__main__":
    main()