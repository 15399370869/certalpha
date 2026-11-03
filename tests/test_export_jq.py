"""P2-2 聚宽导出翻译器测试: ast 平移/不可平移拒绝/白名单/策略生成.

E1 算子翻译: rank/delay/ts_mean/ts_std/ts_delta/corr/abs/一元负号/复合
E2 拒绝: slp 显式拒(不输出坏代码)、未定义变量、白名单外算子、语法错误
E3 策略生成: 完整代码含守卫/下一bar/跳过不可导出因子
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.export_jq import translate_expression, export_strategy

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

# ---- E1 算子翻译(宽松子串: 翻译器括号可能冗余但必须有效) ----
cases = [
    ("rank(close / delay(close, 21) - 1)", ["(close).shift(21)", "rank(axis=1)"],
     "rank-复合"),
    ("rank(-ts_std(close/delay(close,1)-1, 20))", [".rolling(20).std()", "rank(axis=1)"],
     "一元负号+ts_std"),
    ("rank(ts_mean(volume, 20))", ["(volume).rolling(20).mean()", "rank(axis=1)"],
     "volume 变量"),
    ("rank(ts_delta(close, 5))", ["(close).diff(5)", "rank(axis=1)"], "ts_delta"),
    ("rank(corr(ts_delta(close,1), ts_std(close,5), 10))",
     [".rolling(10).corr(", "rank(axis=1)"], "corr 三参"),
    ("rank(abs(close / delay(close, 21) - 1))", [".abs()", "rank(axis=1)"], "abs"),
]
for expr, subs, label in cases:
    try:
        out = translate_expression(expr)
    except Exception as e:
        check(f"E1 {label}: 翻译异常 {e}", False)
        continue
    ok = all(s in out for s in subs)
    balanced = out.count("(") == out.count(")")
    try:
        compile(out, "<jq>", "eval")
        compiles = True
    except SyntaxError:
        compiles = False
    check(f"E1 {label} -> {out[:56]} | 括号平衡={balanced} 可编译={compiles}", ok and balanced and compiles)

# 精确语义: 用等价表达式检查(翻译后应等于手写聚宽代码的语义)
out = translate_expression("rank(close / delay(close, 21) - 1)")
check("E1 语义: shift(21) 且 rank 包裹整个表达式",
      "(close).shift(21)" in out and out.endswith("rank(axis=1)") and out.rfind("shift(21)") < out.rfind("rank"))

# ---- E2 拒绝 ----
def expect_fail(expr, key, label):
    try:
        translate_expression(expr)
        check(f"E2 {label}", False)
    except ValueError as e:
        check(f"E2 {label} ({str(e)[:40]})", key in str(e))

expect_fail("rank(slp(close, 0.8))", "slp", "slp 不可平移被拒")
expect_fail("rank(close / delay(close, window) - 1)", "window", "未定义变量被拒")
expect_fail("rank(evil(close))", "evil", "白名单外算子被拒")
expect_fail("rank(close", "语法错误", "语法错误被拒")
expect_fail("import os", "语法错误", "危险代码被拒")

# ---- E3 策略生成 ----
pool = [
    {"spec_json": json.dumps({
        "factor_id": "f3_rev21", "hypothesis": "20日反转",
        "economic_rationale": "过度反应", "expression": "rank(-(close/delay(close,21)-1))",
        "params": {"window": 21, "family": "rev"},
        "label": {"type": "next_5d_ret_rank", "horizon": 5}}),
     "ic_series": {}},
    {"spec_json": json.dumps({
        "factor_id": "f_slp", "hypothesis": "SLP", "economic_rationale": "r",
        "expression": "rank(slp(close, 0.8))", "params": {"delta_p": 0.8, "family": "slp"},
        "label": {"type": "next_5d_ret_rank", "horizon": 5}}),
     "ic_series": {}},
]
with tempfile.TemporaryDirectory() as td:
    pool_p = Path(td) / "pool.jsonl"
    pool_p.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in pool), encoding="utf-8")
    out_p = Path(td) / "strategy.py"
    export_strategy(str(pool_p), str(out_p), stock_list=["000001.XSHE", "600519.XSHG"], top_n=10)
    code = out_p.read_text(encoding="utf-8")
    check("E3a 生成代码含下一bar成交", 'run_daily(execute, time="open")' in code)
    check("E3b 生成代码含涨跌停守卫", "high_limit" in code and "low_limit" in code)
    check("E3c 生成代码含翻译后的表达式", "(close).shift(21)" in code)
    check("E3d slp 因子被跳过并注明", "跳过不可导出因子" in code and "f_slp" in code)
    check("E3e 合成打分(rank标准化)", "rank(axis=1)" in code)
    try:
        compile(code, "<strategy>", "exec")
        check("E3f 生成代码为合法 Python", True)
    except SyntaxError:
        check("E3f 生成代码为合法 Python", False)
    check("E3g 无坏代码(无 USub/ast 残留)", "USub" not in code and "ast." not in code)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
