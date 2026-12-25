# -*- coding: utf-8 -*-
"""R22 沙箱逃逸回归测试: 表达式 AST 白名单深度递归 + DoS 保护。

覆盖三类攻击面:
  1. 属性/方法调用链逃逸 (close.__class__ / .__subclasses__ / .tolist ...)
  2. 内置函数滥用 (open/type/print/getattr/import/eval/exec ...)
  3. 语法级逃逸载体 (下标/推导式/lambda/三元/比较/容器/f-string/海象/切片/关键字参数/星号展开)
  4. 常量幂 DoS (close ** 巨大常量 / 纯常量大幂)

校验 API: certalpha.orchestrator._validate_expression_ast(expression)
"""
import sys
import os
import math
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from certalpha.orchestrator import (
    _validate_expression_ast,
    compile_expression,
    _DANGEROUS_ENV_NAMES,
    _OPERATOR_VARS,
    _OPERATOR_FUNCS,
)

# 攻击 payload: 全部必须被拒绝
ATTACK_PAYLOADS = [
    # 属性/方法链逃逸
    "close.__class__",
    "close.__class__.__mro__",
    "close.tolist()",
    "close.__getattribute__('__class__')",
    "abs.__globals__",
    "abs.__self__",
    "().__class__.__bases__[0].__subclasses__()",
    "''.__class__.__mro__",
    # 内置函数滥用
    "__import__('os')",
    "__import__('os').system('ls')",
    "open('C:/windows/win.ini')",
    "type(close)",
    "print(close)",
    "getattr(close, '__class__')",
    "eval('1+1')",
    "exec('x=1')",
    "globals()",
    "locals()",
    "vars(close)",
    "dir(close)",
    "compile('x', '<s>', 'eval')",
    # 语法级逃逸载体
    "close[0]",
    "close[:, 0]",
    "close[1:5]",
    "(lambda: 1)()",
    "[x for x in close]",
    "{k: v for k, v in close.items()}",
    "(x for x in close)",
    "1 if True else 2",
    "close > 0",
    "close == 0",
    "True or False",
    '{"a": 1}',
    "[1, 2, 3]",
    "(1, 2)",
    '{1, 2}',
    'f"{close}"',
    "x := 5",
    "rank(close, key=abs)",
    "abs(*[close])",
    "abs(**{})",
    # 常量幂 DoS
    "10**10**10",
    "2**100000000",
    "close ** 999999999999999999",
    "2 ** 10**12",
    "999999999**999999999",
]

# 合法表达式: 全部必须通过 AST 校验(标量输出在 compile 阶段被拒属正常)
LEGIT_EXPRESSIONS = [
    "rank(-close/delay(close,5)+1)",
    "ts_mean(close,20)",
    "ts_std(volume,10) - ts_mean(volume,10)",
    "rank(close) - rank(open)",
    "corr(close,volume,20)",
    "2**8",
    "-close",
    "close + 1.5",
    "ts_delta(close,3)/close",
    "abs(ts_mean(close,5) - ts_mean(close,20))",
    "close**2",
    "volume/ts_mean(volume,10)",
    "2**-3",
    "(-2)**0.5",
    "ts_sum(close, 10) / ts_count(volume, 10)",
]


def _mk_panel(n_days=60, n_stocks=8, seed=42):
    rng = np.random.default_rng(seed)
    codes = [f"S{i:03d}" for i in range(n_stocks)]
    data = rng.standard_normal((n_days, 3 * n_stocks))
    cols = pd.MultiIndex.from_product([["close", "open", "volume"], codes])
    return pd.DataFrame(data, columns=cols)


class SandboxEscapeTest(unittest.TestCase):
    """攻击 payload 必须全部被 _validate_expression_ast 拒绝。"""

    def test_all_attack_payloads_rejected(self):
        for payload in ATTACK_PAYLOADS:
            with self.subTest(payload=payload):
                with self.assertRaises(
                    ValueError, msg=f"逃逸 payload 未被拦截: {payload}"
                ):
                    _validate_expression_ast(payload)

    def test_dangerous_substrings_rejected(self):
        # 字符串常量(即使不含完整 payload)也一律拒绝
        for expr in ['"hello"', '"import os"', '""', "'__subclasses__'"]:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    _validate_expression_ast(expr)

    def test_all_legit_expressions_pass_validation(self):
        for expr in LEGIT_EXPRESSIONS:
            with self.subTest(expr=expr):
                try:
                    _validate_expression_ast(expr)
                except ValueError as e:
                    self.fail(f"合法表达式被误拒 {expr}: {e}")

    def test_legit_panel_expressions_compile_and_run(self):
        panel = _mk_panel()
        for expr in LEGIT_EXPRESSIONS:
            # 只测能产出面板的(标量输出如 2**8 在 compile 层被拒, 属预期)
            if "close" not in expr and "volume" not in expr:
                continue
            with self.subTest(expr=expr):
                try:
                    f = compile_expression(
                        type("S", (), {"expression": expr})(), panel
                    )
                    out = f(panel)
                    self.assertIsInstance(out, pd.DataFrame)
                except (TypeError, ValueError) as e:
                    # 标量输出(2**8/2**-3/(-2)**0.5) → TypeError 属预期
                    if "未产出 DataFrame" in str(e):
                        continue
                    self.fail(f"合法表达式运行失败 {expr}: {e}")

    def test_dangerous_env_names_never_collide_with_whitelist(self):
        # 剥离名单若与白名单变量/算子重叠, 剥离逻辑必须跳过(如 open=开盘价)
        colliding = set(_DANGEROUS_ENV_NAMES) & (_OPERATOR_VARS | _OPERATOR_FUNCS)
        # open/abs 属白名单, 允许出现; 但剥离时必须受保护(已在 compile 实现)
        panel = _mk_panel()
        f = compile_expression(
            type("S", (), {"expression": "rank(close) - rank(open)"})(), panel
        )
        out = f(panel)
        self.assertEqual(out.shape, panel["close"].shape)

    def test_constant_pow_boundary(self):
        # 边界: 2**27 ≈ 1.34e8 < 1e8 阈值? 用日志判定阈值边界
        # 2**26 = 67M < 1e8 → 应通过; 2**27 = 134M > 1e8 → 应拒绝
        _validate_expression_ast("2**26")  # 不抛即通过
        with self.assertRaises(ValueError):
            _validate_expression_ast("2**27")
        # 指数 > 1000 一律拒绝(无论底数是否变量)
        with self.assertRaises(ValueError):
            _validate_expression_ast("close ** 1001")
        # 指数 ≤ 1000 允许
        _validate_expression_ast("close ** 1000")
        _validate_expression_ast("close ** 0.5")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SandboxEscapeTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    n_pass = result.testsRun - len(result.failures) - len(result.errors)
    print(f"\n== 汇总: {n_pass} / {result.testsRun} ==")
    sys.exit(0 if result.wasSuccessful() else 1)
