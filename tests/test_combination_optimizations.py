# -*- coding: utf-8 -*-
"""R22 组合优化测试: 用户六条建议落地验证。

覆盖:
  1. Prompt 注入相关性矩阵 (render_combination_prompt + factor_correlation_matrix)
  2. 分层搜索 (layered_template_search + gp_mutate)
  3. 参数敏感性硬门槛 (stability_check)
  4. 负向案例库 (NegativeCaseLibrary)
  5. VIF 筛查 (vif_screen + ridge_combine vif_threshold)
  6. 极端值鲁棒性测试 (extreme_value_test)
  7. clip 算子 (orchestrator + export_jq)
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from certalpha.combination import (
    render_combination_prompt, factor_correlation_matrix,
    stability_check, extreme_value_test, NegativeCaseLibrary,
    gp_mutate, layered_template_search, CombinedCandidate,
    evaluate_combined_expression, _render_corr_matrix,
)
from certalpha.pipeline import vif_screen, ridge_combine
from certalpha.orchestrator import _validate_expression_ast, compile_expression
from certalpha.spec import FactorSpec, LabelSpec, Source
from certalpha.export_jq import translate_expression, JQ_OPS, _ARITY
from certalpha.prescreen import PrescreenThresholds

_passed = 0
_total = 0


def check(cond, msg):
    global _passed, _total
    _total += 1
    if cond:
        _passed += 1
    else:
        print(f"  [FAIL] {msg}")


def _mk_panel(n_days=120, n_stocks=60, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    stocks = [f"{i:06d}" for i in range(n_stocks)]
    p0 = 100.0 + rng.randn(n_stocks) * 10
    prices = np.zeros((n_days, n_stocks))
    prices[0] = p0
    for t in range(1, n_days):
        prices[t] = 100.0 + 0.95 * (prices[t-1] - 100.0) + rng.randn(n_stocks) * 5.0
    return pd.DataFrame(prices, index=dates, columns=stocks)


def _mk_fwd(panel, h=5):
    return panel.shift(-h) / panel - 1.0


# ── 优化一: 相关性矩阵 + 绩效快照 ────────────────────────────────

def test_correlation_matrix():
    panel = _mk_panel()
    # 构造两个面板: 相同的 (相关=1) 和 随机的 (相关≈0)
    codes = [f"S{i:03d}" for i in range(10)]
    close = pd.DataFrame(np.random.randn(50, 10), columns=codes)
    fp = {"a": close, "b": close.copy(), "c": pd.DataFrame(np.random.randn(50, 10), columns=codes)}
    cm = factor_correlation_matrix(fp, max_days=50)
    check(all(name in cm.columns for name in ["a", "b", "c"]), "3x3 矩阵")
    check(abs(cm.loc["a", "b"]) > 0.99, "相同面板 a×b 相关≈1")
    check(abs(cm.loc["a", "c"]) < 0.5, "随机面板 a×c 相关≈0")


def test_render_prompt_with_corr():
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月反转"},
    ]
    # 无 factor_panels: 兼容性不变
    p1 = render_combination_prompt(pool)
    check("相关性矩阵" not in p1, "无面板时不注入矩阵")
    check("0.016" in p1, "IC 仍在 prompt 中")
    # 有 factor_panels: 注入矩阵
    codes = [f"S{i:03d}" for i in range(10)]
    close = pd.DataFrame(np.random.randn(50, 10), columns=codes)
    fp = {pool[0]["expression"]: close, pool[1]["expression"]: close.copy()}
    p2 = render_combination_prompt(pool, factor_panels=fp)
    check("相关性矩阵" in p2, "有面板时注入矩阵")
    check("高相关" in p2 or "低相关" in p2, "矩阵含高/低相关标注")


# ── 优化三: 参数敏感性 ───────────────────────────────────────────

def test_extract_window_params():
    from certalpha.combination import _extract_window_params, _replace_arg_at
    params = _extract_window_params("ts_mean(close,20) + delay(close,5)")
    vals = [p["value"] for p in params]
    check(20 in vals, "ts_mean 窗口 20")
    check(5 in vals, "delay 窗口 5")
    params2 = _extract_window_params("corr(close,volume,20)")
    check(params2[0]["value"] == 20, "corr 窗口参数 20")
    # 无窗口参数
    check(_extract_window_params("rank(close)") == [], "rank 无窗口参数")


def test_replace_arg():
    from certalpha.combination import _replace_arg_at
    v = _replace_arg_at("ts_mean(close,20)", 1, 21, "ts_mean")
    check(v == "ts_mean(close,21)", f"替换 20→21 得 {v}")
    v2 = _replace_arg_at("corr(close,volume,30)", 2, 28, "corr")
    check(v2 == "corr(close,volume,28)", f"corr 替换 30→28 得 {v2}")
    # P1-③ 回归: 同名算子按 old_value 精确定位(不再只命中第一个匹配)
    e = "rank(ts_mean(close,5) + ts_mean(close,20))"
    v3 = _replace_arg_at(e, 1, 21, "ts_mean", 20)
    check(v3 == "rank(ts_mean(close,5) + ts_mean(close,21))",
          f"同名算子扰动第二个 20→21 得 {v3}")
    v4 = _replace_arg_at(e, 1, 6, "ts_mean", 5)
    check(v4 == "rank(ts_mean(close,6) + ts_mean(close,20))",
          f"同名算子扰动第一个 5→6 得 {v4}")


def test_stability_check():
    panel = _mk_panel(n_days=100, n_stocks=40)
    fwd = _mk_fwd(panel)
    # 反转因子: 含窗口参数 5, 稳定
    result = stability_check("rank(-close/delay(close,5)+1)", panel, fwd)
    check("stable" in result, "稳定性返回含 stable 键")
    # 无窗口参数表达式: 自动稳定
    result2 = stability_check("rank(close)", panel, fwd)
    check(result2["stable"], "无窗口参数自动稳定")


# ── 优化六: 极端值测试 ───────────────────────────────────────────

def test_extreme_value_test():
    panel = _mk_panel(n_days=50, n_stocks=20)
    # 无截断保护: 原始反转可能过(用 clip 保护)
    result = extreme_value_test("rank(-close/delay(close,5)+1)", panel)
    check("passed" in result, "极端值测试返回 passed 键")
    # 含 clip 的截断保护表达式
    result2 = extreme_value_test("clip(rank(-close/delay(close,5)+1), 0.1, 0.9)", panel)
    check(result2["passed"], f"clip 保护表达式应通过极端值测试: {result2.get('issues', [])}")


# ── 优化四: 负向案例库 ───────────────────────────────────────────

def test_negative_case_library():
    import tempfile, os
    lib = NegativeCaseLibrary()
    lib.add_case("rank(close) + ts_mean(volume,5)", "换手率过高导致回撤", {"turnover": 5.0})
    lib.add_case("rank(-close/delay(close,30)+1)", "与池内因子高度相关", {"corr": 0.85})
    check(len(lib) == 2, "入库 2 条")
    hits = lib.search("rank(-close/delay(close,5)+1)", top_k=1)
    check(len(hits) >= 1, "检索到相似案例")
    prompt = lib.render_prompt("rank(-close/delay(close,5)+1)", top_k=1)
    check("失败案例" in prompt, "负面提示词渲染含标题")
    # 持久化测试
    tmp = tempfile.mktemp(suffix=".jsonl")
    lib2 = NegativeCaseLibrary(path=tmp)
    lib2.add_case("test", "测试", persist=True)
    lib3 = NegativeCaseLibrary(path=tmp)
    check(len(lib3) == 1, "持久化后重新加载成功")
    os.unlink(tmp)


# ── 优化五: VIF 筛查 ────────────────────────────────────────────

def test_vif_screen():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    stocks = [f"{i:06d}" for i in range(40)]
    f1 = pd.DataFrame(rng.standard_normal((60, 40)), index=dates, columns=stocks)
    f2 = f1 * 1.0 + 0.001  # 共线
    f3 = pd.DataFrame(rng.standard_normal((60, 40)), index=dates, columns=stocks)
    fm = {"a": f1, "b": f2, "c": f3}
    keep, meta = vif_screen(fm, threshold=10.0)
    check(len(keep) == 2, f"VIF 剔除后剩 2 个, 得 {keep}")
    check(len(meta["removed"]) == 1, f"剔除 1 个, 得 {meta['removed']}")
    # 无共线时: 全保留
    fm2 = {"a": f1, "c": f3}
    keep2, _ = vif_screen(fm2, threshold=10.0)
    check(len(keep2) == 2, "无共线全保留")


def test_ridge_combine_with_vif():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    stocks = [f"{i:06d}" for i in range(40)]
    f1 = pd.DataFrame(rng.standard_normal((60, 40)), index=dates, columns=stocks)
    f2 = f1 * 1.0 + 0.001
    f3 = pd.DataFrame(rng.standard_normal((60, 40)), index=dates, columns=stocks)
    fwd = pd.DataFrame(rng.standard_normal((60, 40)), index=dates, columns=stocks)
    fm = {"a": f1, "b": f2, "c": f3}
    # 默认 vif_threshold=None: 不筛查 (兼容)
    out, meta = ridge_combine(fm, fwd, alpha=1.0)
    check(len(meta["fids"]) == 3, "默认不筛查 VIF 时保留 3 个")
    # vif_threshold=10: 筛查
    out2, meta2 = ridge_combine(fm, fwd, alpha=1.0, vif_threshold=10.0)
    check(len(meta2["fids"]) == 2, f"VIF 筛查后剩 2 个, 得 {meta2['fids']}")
    check("vif" in meta2, "meta 含 vif 字段")


# ── clip 算子 ────────────────────────────────────────────────────

def test_clip_operator():
    # AST 白名单通过
    _validate_expression_ast("clip(rank(close), 0.1, 0.9)")
    # 执行
    codes = [f"S{i:03d}" for i in range(8)]
    panel = pd.DataFrame(np.random.randn(50, 8),
                         columns=pd.MultiIndex.from_product([["close"], codes]))
    spec = FactorSpec(factor_id="t", hypothesis="", economic_rationale="",
                      expression="clip(rank(close), 0.1, 0.9)", params={},
                      label={"horizon": 5}, source={"kb_docs": ["t"]})
    spec.label = LabelSpec(horizon=5)
    spec.source = Source(kb_docs=["t"])
    fn = compile_expression(spec, panel)
    out = fn(panel)
    check(out.min().min() >= 0.1 - 1e-9, f"clip 下界, 得 {out.min().min():.2f}")
    check(out.max().max() <= 0.9 + 1e-9, f"clip 上界, 得 {out.max().max():.2f}")
    # export_jq 翻译
    jq = translate_expression("clip(close, 0.1, 0.9)")
    check(".clip(lower=" in jq, f"聚宽翻译含 clip: {jq}")
    check("clip" in _ARITY and _ARITY["clip"] == 3, "clip arity=3")
    check("clip" in JQ_OPS, "clip 在 JQ_OPS 中")


# ── 优化二: 分层搜索 ─────────────────────────────────────────────

def test_gp_mutate():
    variants = gp_mutate("ts_mean(close,20)")
    check(len(variants) >= 1, f"GP 变异产生变体: {len(variants)}")
    check(all(v != "ts_mean(close,20)" for v in variants), "变体与原表达式不同")
    # 无窗口参数 → 空
    check(gp_mutate("rank(close)") == [], "无窗口参数无变异")


def test_layered_template_search():
    panel = _mk_panel(n_days=80, n_stocks=30)
    fwd = _mk_fwd(panel)
    pool = [
        {"expression": "rank(-close/delay(close,5)+1)", "mean_rankic": 0.016,
         "icir": 0.084, "spread_t": 0.5, "coverage": 0.9, "rationale": "反转"},
        {"expression": "rank(-close/delay(close,30)+1)", "mean_rankic": 0.021,
         "icir": 0.097, "spread_t": 1.3, "coverage": 0.9, "rationale": "月反转"},
    ]
    # 用表达式本身作为面板 (简化: 都用 panel 近似)
    fp = {f["expression"]: panel for f in pool}
    results = layered_template_search(pool, fp, fwd, panel=panel, max_candidates=4)
    check(isinstance(results, list), "模板搜索返回列表")
    # 有候选时验证
    if results:
        r = results[0]
        check(r.valid, f"最佳候选有效: {r.expression[:50]}")
        check(isinstance(r.icir, float), "候选有 ICIR")


# ── 主入口 ───────────────────────────────────────────────────────

def main():
    print("== R22 组合优化测试 ==")
    tests = [
        ("相关性矩阵", test_correlation_matrix),
        ("Prompt 含矩阵", test_render_prompt_with_corr),
        ("窗口参数提取", test_extract_window_params),
        ("参数替换", test_replace_arg),
        ("稳定性检测", test_stability_check),
        ("极端值测试", test_extreme_value_test),
        ("负向案例库", test_negative_case_library),
        ("VIF 筛查", test_vif_screen),
        ("岭回归+VIF", test_ridge_combine_with_vif),
        ("clip 算子", test_clip_operator),
        ("GP 变异", test_gp_mutate),
        ("模板搜索", test_layered_template_search),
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