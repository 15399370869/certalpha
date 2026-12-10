# -*- coding: utf-8 -*-
"""静态安全检查 (裁定 §二): 语法白名单 / 深度 / 算子数 / 窗口字面量 / 分母保护 /
规范化查重 + 前视认证 certify_isolated 封装 (探针面板按 mine 窗构造, 确定性)。"""
import ast
from typing import Optional

import numpy as np
import pandas as pd

from certalpha.orchestrator import _validate_expression_ast
from certalpha.lookahead_v2 import certify_isolated
from certalpha.factor_search.canonicalize import canonicalize, canonical_hash

MAX_DEPTH = 7          # 算子层级(叶=0)+外层方向符号+1; v1.1 协议口径, 不含 Expression 根
MAX_OPS = 8            # n_call (算子调用数)
WINDOW_FUNCS = {"ts_mean", "ts_std", "ts_delta", "ts_sum", "ts_max", "ts_min",
                "ts_rank", "ts_quantile", "ts_count", "ema", "corr", "resi",
                "idx_max", "idx_min", "wma", "slp", "rsquare"}
WIN_MIN, WIN_MAX = 5, 120
DELAY_MIN, DELAY_MAX = 1, 120
EPS_LITERALS = (1e-9, 1e-09, 1e-8, 1e-08)


def complexity(tree: ast.AST) -> int:
    """协议 v1.1: 复杂度 = 算子调用数 n_call (doc『最大算子数 8』)。"""
    return sum(isinstance(n, ast.Call) for n in ast.walk(tree))


def depth(tree: ast.AST) -> int:
    """算子层级深度: 叶 (Name/Constant) = 0, 每算子节点 +1 (协议 v1.1 口径)。"""
    def _d(node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return 0
        kids = list(ast.iter_child_nodes(node))
        if not kids:
            return 0
        return 1 + max(_d(c) for c in kids)
    body = tree.body if isinstance(tree, ast.Expression) else tree
    return _d(body)


def _right_of_div_has_guard(node: ast.AST) -> bool:
    """分母 (Div 右子树) 保护检查: 含 ts_std/ts_delta/Sub 时必须带 1e-9。"""
    risky = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in {"ts_std", "ts_delta"} for n in ast.walk(node)) \
        or any(isinstance(n, ast.Sub) for n in ast.walk(node))
    if not risky:
        return True   # 价格/成交字段恒正 (类型检查)
    return any(isinstance(n, ast.Constant) and isinstance(n.value, float)
               and any(abs(n.value - e) <= 1e-15 for e in EPS_LITERALS)
               for n in ast.walk(node))


def static_check(expression: str) -> dict:
    """返回 {ok, reason, complexity, depth, canonical, canonical_hash}。fail-closed。"""
    try:
        _validate_expression_ast(expression)          # 既有沙箱白名单 (R22)
        tree = ast.parse(expression, mode="eval")
    except (ValueError, SyntaxError) as e:
        return {"ok": False, "reason": f"ast_whitelist: {e}"}
    cx, dp = complexity(tree), depth(tree)
    if dp > MAX_DEPTH:
        return {"ok": False, "reason": f"depth {dp}>{MAX_DEPTH}"}
    if cx > MAX_OPS:
        return {"ok": False, "reason": f"complexity {cx}>{MAX_OPS}"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fn = n.func.id
            if fn in WINDOW_FUNCS | {"delay"}:
                if not n.args:
                    return {"ok": False, "reason": f"{fn} 无参"}
                last = n.args[-1]
                if not (isinstance(last, ast.Constant)
                        and isinstance(last.value, (int, float))
                        and not isinstance(last.value, bool)):
                    return {"ok": False,
                            "reason": f"{fn} 窗口必须为数字字面量 (禁动态窗口)"}
                lo, hi = ((DELAY_MIN, DELAY_MAX) if fn == "delay"
                          else (WIN_MIN, WIN_MAX))
                v = float(last.value)
                if fn == "ts_delta" and v == 1:
                    pass        # 一阶差分特例 (协议 v1.1 delta_min=1)
                elif not (lo <= v <= hi):
                    return {"ok": False,
                            "reason": f"{fn} 窗口 {last.value} ∉ [{lo},{hi}]"}
                # ts_quantile(x, q, w): 检查中间分位数参数 q ∈ (0, 1)
                if fn == "ts_quantile" and len(n.args) >= 2:
                    q_arg = n.args[1]
                    if not (isinstance(q_arg, ast.Constant)
                            and isinstance(q_arg.value, (int, float))
                            and not isinstance(q_arg.value, bool)):
                        return {"ok": False,
                                "reason": "ts_quantile 分位数参数必须为数字字面量"}
                    qv = float(q_arg.value)
                    if not (0.0 < qv < 1.0):
                        return {"ok": False,
                                "reason": f"ts_quantile 分位数 {q_arg.value} ∉ (0,1)"}
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            if not _right_of_div_has_guard(n.right):
                return {"ok": False, "reason": "分母含可零项且无 +1e-9 保护"}
    try:
        can = canonicalize(expression)
    except ValueError as e:
        return {"ok": False, "reason": f"canonical: {e}"}
    return {"ok": True, "reason": None, "complexity": cx, "depth": dp,
            "canonical": can, "canonical_hash": canonical_hash(expression)}


# ────────────────────────── 前视认证 (探针面板) ──────────────────────────

def build_probe_context(panel: pd.DataFrame, y_index: pd.DatetimeIndex,
                        mine_end: pd.Timestamp, data_hash: str) -> dict:
    """独立 PKU CSMAR 探针构造: mine 窗内分层日期 + 60 只最全股票 (确定性)。"""
    rng = np.random.default_rng(int(str(data_hash)[:8], 16))
    mine_days = int((y_index <= mine_end).sum())
    nn = min(mine_days, len(panel))
    forced = {0, 1, int(nn * 0.6)}
    yr = np.asarray(panel.index[:nn].year)
    bnd = np.flatnonzero(yr[1:] != yr[:-1]) + 1
    for i in bnd:
        forced |= {int(i), int(i - 1), int(i + 1)}
    close_np = panel["close"].to_numpy(np.float64)[:nn]
    nans = np.isnan(close_np).sum(axis=1)
    susp = np.flatnonzero(np.abs(np.diff(nans)) > 40) + 1
    forced |= {int(x) for x in susp[:6]}
    ret = close_np[1:] / close_np[:-1] - 1
    ldays = np.flatnonzero(np.nanmax(ret, axis=1) > 0.095) + 1
    if len(ldays):
        pick = rng.choice(len(ldays), min(6, len(ldays)), replace=False)
        forced |= {int(ldays[i]) for i in pick}
    n_rand = min(64, nn)
    forced |= {int(x) for x in rng.choice(nn, n_rand, replace=False)}
    probe_real_full = sorted(p for p in forced if p < nn)
    step = max(1, nn // 120)
    rows_sel = np.arange(0, nn, step)
    rows_sel = np.union1d(rows_sel, np.asarray(probe_real_full, dtype=int))
    sub = panel.iloc[:nn].iloc[rows_sel]
    density = np.isfinite(sub["close"].to_numpy(np.float64)).sum(axis=0)
    top_codes = [sub["close"].columns[i] for i in np.argsort(-density)[:60]]
    fields = list(sub.columns.get_level_values("field").unique())
    probe_panel = sub[pd.MultiIndex.from_product([fields, top_codes],
                                                 names=["field", "code"])]
    pos = np.searchsorted(rows_sel, np.asarray(probe_real_full, dtype=int))
    probe_real = sorted({int(p) for p in pos if p < len(probe_panel)}
                        | {len(probe_panel) - 1, len(probe_panel) - 2})
    return {"probe_panel": probe_panel, "probe_real": probe_real}


def certify(expression: str, probe: dict) -> dict:
    """子进程隔离前视认证 (fail-closed)。"""
    rep = certify_isolated(expression, synth_panel=None,
                           real_panel=probe["probe_panel"],
                           real_probe_dates=probe["probe_real"])
    ok = rep.get("verdict") == "certified" and \
        rep.get("production_eligible") is True
    return {"ok": bool(ok), "verdict": rep.get("verdict"),
            "worst_diff": rep.get("worst_diff"),
            "expression_hash": rep.get("expression_hash"),
            # error 透传: fail-closed 基础设施异常 (子进程失败/记账不符) 必须与
            # 真实前视违规可区分 — 后者 violations 必非空, 前者 violations 空 + error 非空
            "error": rep.get("error"),
            "violations": [v.get("kind") for v in (rep.get("violations") or [])[:5]]}
