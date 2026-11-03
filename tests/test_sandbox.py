"""F2/F12: 表达式沙箱 AST 白名单 —— 负向安全测试.

白名单: Name(close/volume/high/low) / 数值常量 / 四则+幂+取模 / 一元正负 /
        白名单函数(rank/delay/ts_mean/ts_std/ts_delta/corr/slp/abs, 仅位置参数)
拒绝: 属性访问 / 下标链 / comprehension / lambda / 字符串常量 / 布尔/比较 /
      未声明变量 / 白名单外函数 / 关键字参数

每一条"恶意表达式"都必须被拒绝(抛 ValueError); 合法表达式必须放行。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.orchestrator import compile_expression, _validate_expression_ast
from certalpha.spec import FactorSpec

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)


def _rejected(expr):
    """表达式应被沙箱拒绝(抛 ValueError), 返回是否拒绝。"""
    try:
        _validate_expression_ast(expr)
        return False
    except ValueError:
        return True


def _accepted(expr):
    """表达式应被沙箱放行(不抛), 返回是否放行。"""
    try:
        _validate_expression_ast(expr)
        return True
    except ValueError:
        return False


# ---- 合法表达式放行(白名单内) ----
check("S1a 合法四则/rank/delay 放行",
      _accepted("rank(close / delay(close, 21) - 1)"))
check("S1b 合法 ts_mean/ts_std/corr 放行",
      _accepted("ts_mean(volume, 20) / ts_std(close, 20) - corr(close, volume, 60)"))
check("S1c 合法幂/取模/一元正负 放行",
      _accepted("-(close ** 2) % 100"))
check("S1d 合法 slp/abs 放行",
      _accepted("slp(close, 0.8) + abs(-rank(close))"))

# ---- 恶意表达式拒绝 ----
check("S2a 属性访问 close.__class__ 拒绝", _rejected("close.__class__"))
check("S2b 属性访问 close.values 拒绝", _rejected("close.values"))
check("S2c 属性访问 close.T 拒绝", _rejected("close.T"))
check("S2d 方法调用 close.pct_change() 拒绝", _rejected("close.pct_change()"))
check("S2e 下标链 close[0] 拒绝", _rejected("close[0]"))
check("S2f 下标链 close.iloc[0] 拒绝", _rejected("close.iloc[0]"))
check("S2g 字符串常量拒绝", _rejected("'abc' + close"))
check("S2h comprehension 拒绝", _rejected("[x for x in close]"))
check("S2i lambda 拒绝", _rejected("(lambda x: x)(close)"))
check("S2j 未声明变量 foobar 拒绝", _rejected("foobar(close)"))
check("S2k 白名单外函数 close.sum() 拒绝", _rejected("close.sum()"))
check("S2l 关键字参数拒绝", _rejected("ts_mean(close, w=20)"))
check("S2m import 拒绝", _rejected("__import__('os')"))
check("S2n 布尔/比较运算拒绝", _rejected("close > 0"))
check("S2o 嵌套属性逃逸 (1).__class__ 拒绝", _rejected("(1).__class__"))

# ---- 端到端: compile_expression 同样拦截恶意表达式 ----
panel = pd.DataFrame(np.random.default_rng(1).random((60, 5)),
                     index=pd.bdate_range("2024-01-02", periods=60),
                     columns=[f"{c:06d}" for c in range(1, 6)])
try:
    compile_expression(FactorSpec(factor_id="s", hypothesis="h",
                                  economic_rationale="r",
                                  expression="close.__class__"), panel)
    check("S3a compile_expression 拦截属性访问", False)
except ValueError:
    check("S3a compile_expression 拦截属性访问", True)
# 合法表达式经 compile_expression 可编译
try:
    fn = compile_expression(FactorSpec(factor_id="s", hypothesis="h",
                                       economic_rationale="r",
                                       expression="rank(close / delay(close, 5) - 1)"),
                            panel)
    check("S3b 合法表达式经 compile_expression 可编译", fn is not None)
except Exception:
    check("S3b 合法表达式经 compile_expression 可编译", False)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
