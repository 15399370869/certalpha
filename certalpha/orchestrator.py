"""编排壳 — standalone 状态机流水线 (评审建议#4: 不依赖 Hermes/LangGraph).

闭环: 假设注册 → 沙箱执行+前视检测 → 廉价预筛 → 昂贵全检 → 入池/淘汰
      ↘ rejection_log.json(只回注统计摘要给假设生成端)

设计:
- FactorSpec 是唯一数据合同; 台账 = ledger.jsonl(每因子一行 JSON 证书)
- 断点续跑: 按 factor_id 幂等, 重跑跳过已完成
- LLM 调用是可插拔函数(hypothesis_fn), 无 LLM 时可用内置种子假设跑通全链
- 本模块不 import 任何 hermes/langchain —— pip install 即用
"""
from __future__ import annotations

import ast as _ast
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .fullcheck import full_check
from .lookahead import detect_lookahead
from .pool import FactorPool
from .prescreen import prescreen, PrescreenThresholds, daily_rank_ic
from .spec import FactorSpec
from .state_machine import FactorState, StateTracker, InvalidTransition  # noqa: F401 (re-export)

# ---------------------------------------------------------------------------
# 沙箱: 表达式 → 可执行因子函数 (白名单算子)
# ---------------------------------------------------------------------------

def _slide_panel(x: pd.DataFrame, w: int):
    """按列滑窗生成器: 逐列产出 (列名, 窗口矩阵(n-w+1, w), 输出日期索引)。

    每列独立滑窗(避免整表 sliding_window_view 的 O(日数×股数×窗口) 内存),
    窗口沿时间轴排列(最旧在前, 最新在后)。供 R18 滑窗算子复用。
    """
    vals = x.to_numpy(dtype=float)
    n = vals.shape[0]
    if n < w:
        return
    sw = np.lib.stride_tricks.sliding_window_view
    idx = x.index[w - 1:]
    for j, name in enumerate(x.columns):
        yield name, sw(vals[:, j], w), idx


def ts_rank_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """时序百分位(Qlib Rank): 当前值在**过去 w 日窗口**内的分位(0-1]。

    NaN 感知(Qlib 口径): 窗口内停牌 NaN 被剔除后计算; 当日值 NaN → 结果 NaN。
    与截面 rank 互补 —— 截面 rank 比较不同股票, ts_rank 比较该股自身历史。
    """
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for name, win, idx in _slide_panel(x, int(w)):
        cur = win[:, -1]
        valid = ~np.isnan(win)
        n_valid = valid.sum(axis=1)
        le = (win <= cur[:, None]) & valid          # 弱序: <=当前值的有效值计数
        frac = le.sum(axis=1) / np.maximum(n_valid, 1)
        out.loc[idx, name] = np.where(valid[:, -1] & (n_valid > 0), frac, np.nan)
    return out


def _idx_extreme_panel(x: pd.DataFrame, w: int, kind: str) -> pd.DataFrame:
    """距窗口内极值的天数(Qlib IdxMax/IdxMin): 1=当日即极值。

    NaN 感知(同 ts_rank_panel); 全 NaN 窗口 → NaN。Aroon 式新近度信息,
    截面可比(单位=天, 与价格水平无关)。
    """
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for name, win, idx in _slide_panel(x, int(w)):
        valid = ~np.isnan(win)
        filled = np.where(valid, win, -np.inf if kind == "max" else np.inf)
        am = filled.argmax(axis=1) if kind == "max" else filled.argmin(axis=1)
        days = win.shape[1] - am                    # 窗口位置 p → 距今 w-p 天
        out.loc[idx, name] = np.where(valid.any(axis=1), days, np.nan)
    return out


def idx_max_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _idx_extreme_panel(x, w, "max")


def idx_min_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _idx_extreme_panel(x, w, "min")


def _trend_stats_panel(x: pd.DataFrame, w: int, kind: str) -> pd.DataFrame:
    """对时间趋势(1..w)做窗口内 OLS, 返回末端残差 resi 或拟合优度 rsquare。

    严格口径(与 pandas rolling 算术算子一致): 窗口含任何 NaN → 结果 NaN
    (回归对缺样本敏感, 不做 NaN 感知以免隐性改变回归基数)。
    resi = 偏离趋势线的距离(均值回归信号, Alpha158 RESI); rsquare = 趋势
    "直程度"(R², 单位无关)。
    """
    window = int(w)
    values = x.astype(float)
    n = len(values)
    if n < window:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    # For a window starting at zero-based row s, relative time is
    # t=g-s where global g is one-based. Therefore
    # sum(t*y)=sum(g*y)-s*sum(y). This avoids materialising an
    # n×window×stocks sliding tensor and removes the prior per-stock loop.
    global_t = pd.Series(np.arange(1, n + 1, dtype=float), index=x.index)
    sum_y = values.rolling(window, min_periods=window).sum()
    sum_y2 = values.pow(2).rolling(window, min_periods=window).sum()
    sum_gy = values.mul(global_t, axis=0).rolling(
        window, min_periods=window).sum()
    start = pd.Series(np.arange(n, dtype=float) - window + 1,
                      index=x.index).clip(lower=0)
    mean_t = (window + 1.0) / 2.0
    t_ss = window * (window ** 2 - 1.0) / 12.0
    sum_ty = sum_gy.sub(sum_y.mul(start, axis=0))
    s_xy = sum_ty - mean_t * sum_y
    slope = s_xy / t_ss
    mean_y = sum_y / window
    if kind == "resi":
        result = values - (mean_y + slope * (window - mean_t))
    else:
        s_yy = sum_y2 - sum_y.pow(2) / window
        with np.errstate(invalid="ignore", divide="ignore"):
            result = s_xy.pow(2).div(t_ss * s_yy.where(s_yy > 1e-12))
        result = result.where(s_yy > 1e-12, 0.0)
        result = result.where(sum_y.notna())
    return result.reindex(index=x.index, columns=x.columns)


def resi_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _trend_stats_panel(x, w, "resi")


def rsquare_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _trend_stats_panel(x, w, "rsquare")


def wma_panel(x: pd.DataFrame, w: int) -> pd.DataFrame:
    """线性加权均线(Qlib WMA): 权重 1..w 线性递增(最新一日权重最大)。

    严格口径: 窗口含任何 NaN → NaN(与 pandas rolling 算术算子一致)。
    """
    wts = np.arange(1, int(w) + 1, dtype=float)
    wts = wts / wts.sum()
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for name, win, idx in _slide_panel(x, int(w)):
        val = win @ wts
        out.loc[idx, name] = np.where(np.isnan(win).any(axis=1), np.nan, val)
    return out


def make_operator_env(panel: pd.DataFrame) -> dict:
    """构造表达式沙箱的白名单算子环境。

    面板约定: panel 是「单字段宽表」——行=日期升序, 列=股票代码。
    变量 ``close`` 绑定整张宽表, 算子按元素作用(DataFrame rolling/rank 天然按列/行向量化),
    因此表达式直接产出截面因子矩阵(date × stock)。
    若 panel 含名为 close/high/low/volume 的列块, 同名变量绑定对应列块。
    只暴露白名单安全算子——LLM 代码不允许 eval/exec/import。
    """
    def _col_block(name):
        if isinstance(panel.columns, pd.MultiIndex):
            return panel[name]  # MultiIndex(field, code); 字段缺失 → KeyError(变量不绑定)
        if name == "close":
            return panel
        raise KeyError(name)    # 单字段面板只绑定 close; 其他字段缺失不回退整表

    def ts_mean(x, w):
        return x.rolling(int(w)).mean()

    def ts_std(x, w):
        return x.rolling(int(w)).std()

    def delay(x, d):
        return x.shift(int(d))

    def ts_delta(x, d):
        return x.diff(int(d))

    # The panel contains the union of historical constituents. Mask *each*
    # cross section, leaving prices intact for pre-entry trailing windows.
    member = (panel["universe_member"].eq(1).fillna(False)
              if isinstance(panel.columns, pd.MultiIndex) and "universe_member" in panel
              else None)

    def rank(x):
        if isinstance(x, pd.DataFrame):
            if member is not None:
                x = x.where(member)
            return x.rank(axis=1)
        return x.rank()

    def corr(a, b, w):
        return a.rolling(int(w)).corr(b)

    # R18 算子扩展包(对标 Qlib ops.py): 均为因果算子(只用 t 及之前的数据),
    # 语义见各 _*_panel 辅助函数 docstring。
    def ts_sum(x, w):
        return x.rolling(int(w)).sum()

    def ts_max(x, w):
        return x.rolling(int(w)).max()

    def ts_min(x, w):
        return x.rolling(int(w)).min()

    def ts_quantile(x, w, q):
        return x.rolling(int(w)).quantile(float(q))

    def ts_count(x, w):
        return x.rolling(int(w), min_periods=1).count()   # 窗口内有效样本数(停牌计数)

    def ema(x, w):
        return x.ewm(span=int(w), min_periods=int(w)).mean()

    def sign(x):
        return np.sign(x)

    def clip(x, lo, hi):
        """R22 优化六: 极端值截断保护。x 为 DataFrame/Series 时逐元素 clip。"""
        return x.clip(lower=lo, upper=hi)

    env = {
        "close": _col_block("close"),
        "ts_mean": ts_mean, "ts_std": ts_std,
        "delay": delay, "rank": rank, "ts_delta": ts_delta, "corr": corr,
        "slp": slp_panel,                 # 广发㉕ SLP拐点斜率(白名单扩展, D3-F2)
        "abs": abs,
        # R18: ts_sum/ts_max/ts_min/ts_quantile/ts_count/ema/sign(原生 pandas)
        #      + ts_rank/idx_max/idx_min/resi/rsquare/wma(滑窗辅助函数)
        "ts_sum": ts_sum, "ts_max": ts_max, "ts_min": ts_min,
        "ts_quantile": ts_quantile, "ts_count": ts_count,
        "ema": ema, "sign": sign, "clip": clip,
        "ts_rank": ts_rank_panel, "idx_max": idx_max_panel, "idx_min": idx_min_panel,
        "resi": resi_panel, "rsquare": rsquare_panel, "wma": wma_panel,
        "__builtins__": {},
    }
    # 字段暴露面 = 编译白名单唯一定义(orchestrator 由 factor_contract 组合而来)
    for fld in sorted(_OPERATOR_VARS):
        try:
            env[fld] = _col_block(fld)
        except Exception:  # noqa: BLE001 — 面板未挂载该字段 → 变量不可用
            pass
    return env


BANNED_TOKENS = ("import", "eval", "exec", "__", "open(", "os.", "sys.",
                 "subprocess", "lambda", "while", "for ")

# F2: 白名单算子/变量 —— 唯一事实源 = factor_contract (消除 5 处复制漂移)。
# 全局编译白名单包括各源已注册的财务字段。
# 某数据源是否真挂载, 由 compile_expression 的字段预检按能力合同二次判定。
from .factor_contract import (  # noqa: E402
    ESTIMATE_FIELDS_DEFINED, PRICE_FIELDS, VALUE_FIELDS,
    CSMAR_DERIVED_FIELDS, CSMAR_FINANCE_FIELDS, STATIC_FINANCE_FIELDS,
)

# R18: 算子扩展包(对标 Qlib ops.py) —— 原有 8 个 + 13 个新滑窗/截面算子
_OPERATOR_FUNCS = {"rank", "delay", "ts_mean", "ts_std", "ts_delta", "corr",
                   "slp", "abs",
                   "ts_sum", "ts_max", "ts_min", "ts_quantile", "ts_count",
                   "ema", "sign", "ts_rank", "idx_max", "idx_min",
                   "resi", "rsquare", "wma", "clip"}
_OPERATOR_VARS = (set(PRICE_FIELDS) | set(VALUE_FIELDS)
                  | set(ESTIMATE_FIELDS_DEFINED)
                  | set(CSMAR_DERIVED_FIELDS) | set(CSMAR_FINANCE_FIELDS)
                  | set(STATIC_FINANCE_FIELDS))
_BIN_OPS = (_ast.Add, _ast.Sub, _ast.Mult, _ast.Div, _ast.Mod, _ast.Pow)
_UNARY_OPS = (_ast.USub, _ast.UAdd)

# ── R22 沙箱加固: 深度递归 + 字符串值检查 + 内置剥离 + DoS 保护 ──
# 全树扫描显式拒绝的 AST 节点类型 (Python 3.13, 无 Index/ExtSlice)
_FORBIDDEN_NODE_TYPES = (
    _ast.Attribute, _ast.Subscript, _ast.Lambda,
    _ast.ListComp, _ast.SetComp, _ast.DictComp, _ast.GeneratorExp,
    _ast.IfExp, _ast.Compare, _ast.BoolOp,
    _ast.JoinedStr, _ast.FormattedValue, _ast.Starred,
    _ast.List, _ast.Tuple, _ast.Dict, _ast.Set,
    _ast.Await, _ast.Yield, _ast.NamedExpr,
    _ast.keyword, _ast.Slice,
)
# 字符串常量值中的危险子串 (双保险: 即使被拒也检查内容)
_DANGEROUS_STR_FRAGMENTS = (
    "__import__", "__subclasses__", "__globals__", "__builtins__",
    "os.", "sys.", "subprocess", "open(", "eval(", "exec(", "getattr",
    "setattr", "delattr", "import", "lambda", "class ",
)
# 从 eval 环境剥离的内置可调用对象 (双保险: 即使 __builtins__ 已空)
_DANGEROUS_ENV_NAMES = (
    "print", "type", "open", "getattr", "setattr", "delattr",
    "vars", "dir", "globals", "locals", "compile", "exec", "eval",
    "__import__", "input", "breakpoint", "memoryview", "help",
)
# 常量幂 DoS 保护: 纯常量 a**b 结果 > 1e8 时拒绝
_MAX_CONST_POW_RESULT = 100_000_000


def _expression_names(expression: str) -> set[str]:
    """表达式里出现的所有裸变量名(Name 节点), 供字段挂载预检。"""
    try:
        tree = _ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in _ast.walk(tree) if isinstance(n, _ast.Name)}


DSL_WINDOW_ARGS = {
    "delay": ([1], 1), "ts_delta": ([1], 1),
    "ts_mean": ([1], 1), "ts_std": ([1], 1), "ts_sum": ([1], 1),
    "ts_max": ([1], 1), "ts_min": ([1], 1), "ts_count": ([1], 1),
    "ts_quantile": ([1], 1), "ts_rank": ([1], 1),
    "idx_max": ([1], 1), "idx_min": ([1], 1), "resi": ([1], 1),
    "rsquare": ([1], 1), "wma": ([1], 1), "ema": ([1], 1),
    "corr": ([2], 1),
}


def _validate_expression_ast(expression: str) -> None:
    """F2 修复 + R22 加固: 表达式 AST 白名单校验。

    安全防线(三层):
    1. 全树深度扫描 (ast.walk): 显式拒绝 Attribute/Subscript/Lambda/推导式/
       条件/比较/布尔运算/容器/切片/关键字参数/Starred 等危险节点
    2. 字符串常量值检查: 即使字符串被拒, 检查内容含危险名称
    3. 常量幂 DoS 保护: 纯常量 a**b 结果超界拒绝
    4. 语义白名单: Name/数值常量/四则运算/白名单函数调用
    """
    import math as _math
    try:
        tree = _ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"expression 语法错误: {e}") from e

    def _bad(node: _ast.AST, why: str) -> None:
        raise ValueError(
            f"expression 含禁用语法 {type(node).__name__}({why}); "
            f"仅允许白名单算子({sorted(_OPERATOR_FUNCS)})/变量"
            f"({sorted(_OPERATOR_VARS)})/数值常量/四则与一元运算")

    # ── 第一层: 全树深度扫描 (ast.walk 递归所有子节点) ──
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Constant) and isinstance(node.value, float) and not _math.isfinite(node.value):
            _bad(node, '非有限数值常量')
        # 1) 显式拒绝危险节点类型
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            _bad(node, f"危险节点 {type(node).__name__}")
        # 2) Call.func 必须是 Name 且在白名单 (显式检查, 防任何非 Name func)
        if isinstance(node, _ast.Call):
            if not isinstance(node.func, _ast.Name):
                _bad(node, "Call.func 必须为 Name 节点(拒绝 Attribute/Subscript 调用)")
            if node.func.id not in _OPERATOR_FUNCS:
                _bad(node, f"白名单外函数 {node.func.id!r}")
            from .formula_validation import check_call_arity
            check_call_arity(node)
        # 3) Constant 字符串值检查: 即使被拒也检查内容含危险名称
        if isinstance(node, _ast.Constant) and isinstance(node.value, str):
            for frag in _DANGEROUS_STR_FRAGMENTS:
                if frag in node.value:
                    _bad(node, f"字符串常量含危险名称 {frag!r}")
            _bad(node, "字符串常量(仅允许数值常量)")
        # 4) 常量幂 DoS 保护: 指数侧(右)巨大常量或纯常量结果过大 → 拒绝
        if isinstance(node, _ast.BinOp) and isinstance(node.op, _ast.Pow):
            left, right = node.left, node.right
            # 4a) 指数是常量且绝对值过大(无论底数是变量还是常量)
            #     `close ** 999999999999999999` / `2 ** 10**12` 都会产生天文
            #     数字 — pandas 整值幂 / Python 大整数 均会 CPU/内存 DoS
            if isinstance(right, _ast.Constant) and isinstance(right.value, (int, float)) \
                    and not isinstance(right.value, bool):
                too_large = False
                try:
                    too_large = abs(right.value) > 1000
                except (TypeError, ValueError, OverflowError):
                    _bad(node, "幂指数无法估值")
                if too_large:
                    _bad(node, "幂指数常量过大(DoS 保护)")
            # 4b) 两侧纯常量: 结果超过 1e8 拒绝 (2**27≈1.3e8 为界)
            if isinstance(left, _ast.Constant) and isinstance(right, _ast.Constant) \
                    and not isinstance(right.value, bool):
                too_big = False
                try:
                    base = abs(left.value)
                    exp = abs(right.value)
                    too_big = base > 1 and exp > 1 and exp * _math.log10(base) > 8
                except (TypeError, ValueError, OverflowError):
                    _bad(node, "常量幂无法估值")
                if too_big:
                    _bad(node, "常量幂结果过大(DoS 保护)")

    # ── 第二层: 语义白名单 (变量/数值/四则/函数参数递归) ──
    # 审计修复 P0-2 (2026-09-17): 窗口语义守卫。旧版 AST 允许一元负号,
    # delay(x, -1) → x.shift(-1) 直接读出下一行, 编译期无人拦截。
    # 规则: 窗口位参数必须是可静态求值的数值常量且满足下界 (因果性可证明);
    # 非常量 (嵌套表达式等) 无法证明 → 拒绝。slp/clip/sign/abs/rank 无窗口位。
    # 窗口参数位序: (fn 名, [窗口arg下标], 最小值)


    def _const_val(node: _ast.AST):
        """静态求值: 数值常量或 ±数值常量; 失败返回 None。"""
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, _ast.UnaryOp) and isinstance(node.operand, _ast.Constant) \
                and isinstance(node.operand.value, (int, float)) \
                and not isinstance(node.operand.value, bool):
            v = node.operand.value
            return -v if isinstance(node.op, _ast.USub) else v
        return None

    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) \
                and node.func.id in DSL_WINDOW_ARGS:
            idxs, wmin = DSL_WINDOW_ARGS[node.func.id]
            for k in idxs:
                if k >= len(node.args):
                    _bad(node, f"{node.func.id} 缺窗口参数")
                v = _const_val(node.args[k])
                if v is None:
                    _bad(node, f"{node.func.id} 窗口参数 {_ast.unparse(node.args[k])} 非常量, 无法证明因果")
                if v < wmin:
                    _bad(node, f"{node.func.id} 窗口参数 {v} < {wmin} (负/零窗口=前视)")
                if type(v) is not int:
                    _bad(node, f"{node.func.id} 窗口参数必须为整数字面量")
            if node.func.id == "ts_quantile" and len(node.args) >= 3:
                q = _const_val(node.args[2])
                if q is None or not (0.0 <= q <= 1.0):
                    _bad(node, "ts_quantile 分位参数须在 [0,1]")

    def _walk(node: _ast.AST) -> None:
        if isinstance(node, _ast.Expression):
            _walk(node.body)
        elif isinstance(node, _ast.BinOp):
            if type(node.op) not in _BIN_OPS:
                _bad(node, "不支持的二元算子")
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, _ast.UnaryOp):
            if type(node.op) not in _UNARY_OPS:
                _bad(node, "不支持的一元算子")
            _walk(node.operand)
        elif isinstance(node, _ast.Call):
            # func 已在上层扫描验证, 此处只递归参数
            if node.keywords:
                _bad(node, "不支持关键字参数")
            for a in node.args:
                _walk(a)
        elif isinstance(node, _ast.Name):
            if node.id not in _OPERATOR_VARS:
                _bad(node, f"未声明变量 {node.id!r}")
        elif isinstance(node, _ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                _bad(node, "仅允许数值常量(拒绝字符串/布尔/None)")
        else:
            _bad(node, "白名单外语法节点")

    _walk(tree)


def _slp_series(p: np.ndarray, delta_p: float) -> np.ndarray:
    """单股 SLP 拐点斜率(逐点递推, 因果): 高值=近期下跌快(超跌反转方向)。

    与 research_notes/exp_e_slp_factor.py 同源(广发系列㉕复现), 差异:
      停牌日(NaN)不再前向填充——面板 NaN 约定优先, 停牌无信号。
    仅使用 <= t 的价格, 天然通过前视检测。
    纯 Python 浮点循环(无 numpy 标量开销): 285股×2097日 ≈ 0.3s/面板。
    """
    n = len(p)
    out = np.full(n, np.nan)
    if n < 3:
        return out
    i0 = 0
    while i0 < n and p[i0] != p[i0]:        # NaN 前缀(上市前)
        i0 += 1
    if i0 >= n:
        return out
    pivot_a = i0
    pa = float(p[pivot_a])
    cand_b = None
    pb = 0.0
    for i in range(i0 + 1, n):
        pi = float(p[i])
        if pi != pi:                         # 停牌: 无信号, 不填充
            continue
        if cand_b is None:
            cand_b = i
            pb = pi
        else:
            r_ab = (pb - pa) / (abs(pa) if pa else 1e-9)
            r_bc = (pi - pb) / (abs(pb) if pb else 1e-9)
            if abs(r_bc) > abs(r_ab) * delta_p and (r_bc > 0) != (r_ab > 0):
                pivot_a = cand_b
                pa = pb
                cand_b = i
                pb = pi
        d_t = i - pivot_a
        if d_t > 0:
            out[i] = -(pi - pa) / (pa * d_t)   # 高值=超跌
    return out


def slp_panel(x, delta_p: float = 0.8) -> pd.DataFrame:
    """SLP 拐点斜率宽表算子(白名单内, 逐列应用 _slp_series)。"""
    if isinstance(x, pd.Series):
        x = x.to_frame()
    out = {c: _slp_series(x[c].to_numpy(dtype=float), float(delta_p))
           for c in x.columns}
    return pd.DataFrame(out, index=x.index, columns=x.columns)


# ---------------------------------------------------------------------------
# 尾部组合信息级阶段 (D3 真实数据联调新增, 只记录不设闸)
# ---------------------------------------------------------------------------

# P1-2: 成本口径枚举 —— 每个尾部/组合结果必须明确声明收益口径, 防重复扣/漏扣成本
COST_SCOPES = ("raw_gross", "per_stock_net", "portfolio_net")


def tail_portfolio_metrics(factor: pd.DataFrame, panel: pd.DataFrame,
                           top_n: int = 30, hold: int = 5,
                           cost: float = 0.00155,
                           net_forward: pd.DataFrame | None = None,
                           cost_scope: str = "raw_gross",
                           universe_mask: "pd.DataFrame | None" = None) -> dict:
    """TOP-30 多头尾部组合指标(信息级, 非闸门)。

    口径与 knowledge base exp_e 一致: T 日收盘信号 → T+1 开盘成交 → 持有 hold 日
    → T+hold 收盘卖出, 单边成本 0.155% 按换手率计。

    P1-2 成本口径枚举(cost_scope):
      * raw_gross      : 原始面板/未扣 per-stock 成本的 net_forward, 组合层扣换手成本
      * per_stock_net  : net_forward 已含 per-stock 成交成本, 组合层再扣换手成本(双层)
      * portfolio_net  : 净收益已含组合层换手成本 → 不再重复扣, cost 仅记录
    每个结果记录 cost_scope + 成本模型版本, 不同口径数字不可直接比较。

    E-10 修正: 传入 net_forward(已含 universe/涨跌停/流动性/成本的净收益)时,
    尾部组合与 IC 闸门消费**同一 EvaluationSlice**, 不再从原始 panel 自行造标签;
    未传入时退回旧口径(原始 close/open, 供独立诊断)。

    D3 教训(写入诊断): 幸存者快照下尾部组合 Sharpe 具有欺骗性——动量因子
    RankIC 为负而其 TOP-30 尾部 Sharpe 高达 2.29。因此本指标 **只入档不作闸**:
    尾部证据必须与 IC 系证据对照阅读, 单独看任何一个都会误导。
    面板需为 MultiIndex(field, code) 且含 close/open, 否则返回 None 语义。
    """
    from .legacy_diagnostics import asof_target, target_record, diagnostic_metadata
    if cost_scope not in COST_SCOPES:
        raise ValueError(f"未知 cost_scope: {cost_scope!r} (须 {COST_SCOPES})")
    try:
        if not isinstance(panel.columns, pd.MultiIndex):
            return {}
        close = panel["close"]
        open_ = panel["open"]
    except KeyError:
        return {}
    dates = close.index
    factor = factor.reindex(index=dates, columns=close.columns)
    if universe_mask is not None:
        factor = factor.where(universe_mask.reindex(
            index=dates, columns=close.columns, fill_value=False).fillna(False).astype(bool))
    if net_forward is not None:
        if not net_forward.index.equals(dates) or not net_forward.columns.equals(close.columns):
            raise ValueError("net_forward index/columns must match the diagnostic panel")
        fut = net_forward
        label_src = "evaluation_slice(net)"
    else:
        fut = close.shift(-hold) / open_.shift(-1) - 1.0
        label_src = "legacy_raw_panel"
    deduct_turnover = cost_scope != "portfolio_net"   # portfolio_net 已含组合成本
    nav, nav_dates, prev_pick, rets = [1.0], [], set(), []
    targets = []
    for t in dates[::hold][:-1]:
        i = dates.get_loc(t)
        if i + hold + 1 >= len(dates):
            break
        f = factor.iloc[i]
        r = fut.iloc[i]
        selected = asof_target(f, top_n)
        if not selected:
            continue
        pick = set(selected)
        target = target_record(t, selected, r)
        targets.append(target)
        to = 1 - len(pick & prev_pick) / top_n if prev_pick else 1.0
        prev_pick = pick
        if target["unavailable_return_codes"]:
            continue  # no replacement; the aggregate is withheld below
        ret = float(r.loc[selected].mean(skipna=False))
        cost_chg = cost * to if deduct_turnover else 0.0
        nav.append(nav[-1] * (1 + ret) * (1 - cost_chg))
        nav_dates.append(dates[min(i + hold + 1, len(dates) - 1)])
        rets.append(ret - cost_chg)
        prev_pick = pick
    meta = diagnostic_metadata(targets)
    meta.update(label_source=label_src, cost_scope=cost_scope)
    if meta["unresolved_periods"]:
        return {**meta, "error": "已选股票收益不可计算，整段净值及收益统计不发布", "n_periods": len(rets)}
    if len(rets) < 20:
        return {**meta, "error": "样本不足", "n_periods": len(rets)}
    s = pd.Series(rets, index=nav_dates)
    nav_s = pd.Series(nav[1:], index=nav_dates)
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)
    ann = float((1 + s).prod() ** (1 / yrs) - 1)
    # 年化因子按实际观测频率(非重叠 hold 日收益 => ~244/hold 期/年), 禁日频硬编码
    ppy = max(len(s) / yrs, 1e-9)
    sharpe = float(s.mean() / s.std(ddof=1) * np.sqrt(ppy)) if s.std() > 0 else 0.0
    mdd = float((nav_s / nav_s.cummax() - 1).min())
    # P1-2: 成本口径明确标注(枚举), 替代旧布尔 net_forward_has_cost
    from .cost import COST_MODEL_VERSION as _cost_ver
    if cost_scope == "portfolio_net":
        cost_basis = (f"portfolio_net(净收益已含组合层成本, 不重复扣, 换手成本{cost}仅记录)")
    elif cost_scope == "per_stock_net":
        cost_basis = (f"per_stock_net(已含成交成本) + 换手成本{cost}(双层, 成本模型{_cost_ver})")
    else:
        cost_basis = (f"raw_gross(未扣成交成本) + 换手成本{cost}; "
                      f"per-stock 成本未扣, 收益偏高(仅诊断)")
    return {
        **meta,
        "top_n": top_n, "hold_days": hold, "cost_one_side": cost,
        "label_source": label_src,
        "cost_scope": cost_scope,          # P1-2: 收益口径枚举
        "cost_basis": cost_basis,
        "n_periods": len(s), "ann_ret": round(ann, 4),
        "sharpe": round(sharpe, 3), "max_dd": round(mdd, 4),
        "note": "信息级指标,不作闸门: 幸存者快照下尾部组合有欺骗性(见 D3 诊断)",
    }


def platform_style_metrics(factor: pd.DataFrame, panel: pd.DataFrame,
                           top_n: int = 30,
                           buy_cost: float = 0.00025,
                           sell_cost: float = 0.00125,
                           min_cost: float = 0.0,
                           portfolio_notional: float = 1e8,
                           impact_k: float = 0.5,
                           impact_cap: float = 0.05,
                           universe_mask: "pd.DataFrame | None" = None,
                           history_panel: "pd.DataFrame | None" = None) -> dict:
    """旧平台风格的历史描述性诊断，不是实际成交或平台等价回测。

    口径(对齐 BigQuant m5 / 聚宽导出模板):
      * 每日调仓(hold=1), T 收盘信号 → T+1 开盘买入 → T+2 开盘卖出
        (open→open 收益, 与 order_price_field='open' 一致)
      * Top-30 等权, 总仓位 98%
      * 成本: 买入万2.5 + 卖出万2.5+千1印花税(=0.125%), 按单边换手扣
        (min_cost 默认 0: 组合级最低5元对回测净值影响可忽略)
    F2 升级(2026-09-07 冲击成本审计): 固定费率不反映"流动性耗尽"——
      新入股票按参与率模型加收平方根冲击: impact = k·σ_daily·√(Q/ADV),
      Q=portfolio_notional/top_n(单票目标仓位金额), ADV=该股20日日均成交额,
      σ=该股20日 open→open 波动。k=0.5 为 Almgren-Chriss 经验中值,
      单票冲击封顶 impact_cap。历史不足10个观测时按上限计，退出侧按一半计。
      该诊断沿用开盘价与10个观测的假设，独立于成交账本的收盘价模型。
    与 tail_portfolio_metrics(Top-10/hold=5/平坦0.155%)的区别: 那是本地
    诊断口径；本函数也没有实际成交账本，不保证与外部平台可比。
    信息级指标，不作闸门；已选股票标签缺失时不递补，也不发布整段收益。
    """
    from .legacy_diagnostics import asof_target, target_record, diagnostic_metadata
    try:
        if not isinstance(panel.columns, pd.MultiIndex):
            return {}
        close = panel["close"]
        open_ = panel["open"]
        amount = panel["amount"] if "amount" in panel.columns.get_level_values(0) else None
    except KeyError:
        return {}
    dates = close.index
    factor = factor.reindex(index=dates, columns=close.columns)
    # 时间轴切割(2026-09-08): 复刻组合同样只在"当日真实成分"内选股 ——
    # 池外票信号置 NaN, 不进 nlargest 候选(不可交易即不可选)。
    if universe_mask is not None:
        factor = factor.where(universe_mask.reindex(
            index=factor.index, columns=factor.columns, fill_value=False).fillna(False).astype(bool))
    # T+1 开盘买入 → T+2 开盘卖出: r_t = open[t+2]/open[t+1] - 1 (信号日 t 收盘)
    r_oo = open_.shift(-2) / open_.shift(-1) - 1.0
    # Use realized open-to-open changes through the signal date, never labels.
    prices = open_.astype(float)
    if history_panel is not None and len(history_panel):
        if (not history_panel.index.is_monotonic_increasing or history_panel.index.has_duplicates
                or history_panel.index[-1] >= dates[0]):
            raise ValueError("冲击预热数据必须严格早于信号区间并按日唯一递增")
        prior = history_panel.tail(20)
        prices = pd.concat([prior["open"].astype(float), prices])
        if amount is not None:
            amount = pd.concat([prior["amount"], amount])
    prices = prices.where(prices.gt(0) & np.isfinite(prices))
    sig20 = prices.pct_change(fill_method=None).rolling(20, min_periods=10).std().loc[dates]
    adv20 = (amount.where(amount.gt(0) & np.isfinite(amount.astype(float)))
             .rolling(20, min_periods=10).mean().loc[dates] if amount is not None else None)
    q_per_stock = portfolio_notional / top_n * 0.98
    impacts: list[float] = []
    charged_impacts: list[float] = []
    capped_legs = 0

    def _impact(i: int, codes: list, scale: float = 1.0) -> float:
        """单边建仓冲击: 各票 k·σ·√(Q/ADV) 取均值(等权组合的平均拖累).
        G7 修复: 读数按实际计费口径加权(出场×0.5)再 append,
        impact_mean_bps 不再混合单边/双边语义。"""
        nonlocal capped_legs
        if not codes or impact_k == 0:
            return 0.0
        adv = adv20.iloc[i].reindex(codes) if adv20 is not None else pd.Series(np.nan, index=codes)
        sig = sig20.iloc[i].reindex(codes)
        part = (q_per_stock / adv).clip(upper=1.0)      # 参与率≤100%
        imp = (impact_k * sig * np.sqrt(part)).clip(upper=impact_cap)
        # Keep the historical estimated-only diagnostic separately from
        # actual deductions, which also include short-history legs.
        if imp.notna().any():
            impacts.append(float(imp.mean()) * scale)
        capped_legs += int(imp.isna().sum())
        charged = float(imp.fillna(impact_cap).mean()) * scale
        charged_impacts.append(charged)
        return charged
    nav = 1.0
    navs: list[float] = []
    rets: list[float] = []
    prev_pick: set = set()
    targets = []
    for i in range(len(dates) - 2):
        f = factor.iloc[i]
        r = r_oo.iloc[i]
        selected = asof_target(f, top_n)
        if not selected:
            continue
        pick = set(selected)
        target = target_record(dates[i], selected, r)
        targets.append(target)
        if target["unavailable_return_codes"]:
            prev_pick = pick
            continue
        gross = float(r.loc[selected].mean(skipna=False))
        # 换手成本: 新入股票付买费, 退出股票付费卖费(各按单边权重)
        n_new = len(pick - prev_pick)
        n_out = len(prev_pick - pick)
        if prev_pick:
            cost_chg = (n_new / top_n) * buy_cost + (n_out / top_n) * sell_cost
        else:
            cost_chg = buy_cost          # 首日全建仓
        # F2: 冲击成本 —— 新入(含首日全部)按参与率模型, 退出对称一半费率
        if n_new or not prev_pick:
            new_codes = list(pick - prev_pick) if prev_pick else list(pick)
            w_in = (len(new_codes) / top_n) if prev_pick else 1.0
            cost_chg += w_in * _impact(i, new_codes)
        if n_out and prev_pick:
            cost_chg += _impact(i, list(prev_pick - pick), scale=0.5) * (n_out / top_n)
        net = gross * 0.98 - cost_chg    # 总仓位 98%
        nav *= (1 + net)
        rets.append(net)
        navs.append(nav)
        prev_pick = pick
    meta = diagnostic_metadata(targets)
    if meta["unresolved_periods"]:
        return {**meta, "error": "已选股票收益不可计算，整段净值及收益统计不发布", "n_periods": len(rets)}
    if len(rets) < 20:
        return {**meta, "error": "样本不足", "n_periods": len(rets)}
    s = pd.Series(rets)
    yrs = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    total = float(nav - 1)
    ann = float((1 + s).prod() ** (1 / yrs) - 1)
    ppy = max(len(s) / yrs, 1e-9)
    sharpe = float(s.mean() / s.std(ddof=1) * np.sqrt(ppy)) if s.std() > 0 else 0.0
    nav_s = pd.Series(navs)
    mdd = float((nav_s / nav_s.cummax() - 1).min())
    win = float((s > 0).mean())
    return {
        **meta,
        "style": "platform_replica",
        "top_n": top_n, "hold_days": 1,
        "cost_buy": buy_cost, "cost_sell": sell_cost,
        "execution": "T收盘信号→T+1开盘买入→T+2开盘卖出(open→open)",
        "total_ret": round(total, 4), "ann_ret": round(ann, 4),
        "sharpe": round(sharpe, 3), "max_dd": round(mdd, 4),
        "win_rate": round(win, 3), "n_periods": len(s),
        # F2 冲击成本读数: k·σ·√(Q/ADV) 逐期均值/最大(信息级, 不作闸门)
        "impact_k": impact_k,
        "impact_mean_bps": round(float(np.mean(impacts)) * 1e4, 2) if impacts else (0.0 if not impact_k else None),
        "impact_worst_bps": round(float(np.max(impacts)) * 1e4, 2) if impacts else (0.0 if not impact_k else None),
        "impact_periods": len(impacts),
        "impact_short_history_legs": capped_legs,
        "impact_cap_bps": impact_cap * 1e4,
        "impact_charged_mean_bps": round(float(np.mean(charged_impacts)) * 1e4, 2) if charged_impacts else 0.0,
        "note": meta["claim_boundary"],
    }


def compile_expression(spec: FactorSpec, panel: pd.DataFrame) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """把 spec.expression 编译为因子函数。禁止越权 token。

    F2: 先做字符串黑名单快速拒绝(廉价), 再做 AST 白名单校验(主门, 防
    属性访问/下标链/字符串注入等逃逸), 最后 eval 执行(白名单已确认安全)。
    """
    for tok in BANNED_TOKENS:
        if tok in spec.expression:
            raise ValueError(f"expression 含禁用token: {tok!r}")
    _validate_expression_ast(spec.expression)
    # 方案D(用户裁定 2026-10-06) 友好拒绝: 字段在白名单但当前数据源未挂载时,
    # 在编译期给出明确拒绝(reason 可读), 而不是 eval 期 NameError 把 run 崩成 failed。
    # 仅对真实宽面板做预检: ai_generate 的编译预检传空 DataFrame, 此时无面板可言。
    if isinstance(getattr(panel, "columns", None), pd.MultiIndex) and len(panel.columns):
        _missing = sorted(_expression_names(spec.expression)
                          - set(make_operator_env(panel).keys()))
        if _missing:
            raise ValueError(
                "字段未挂载到当前数据源: " + ", ".join(_missing)
                + " —— 该数据源不提供这些字段(估值/预期/财务字段须数据源挂载)")
    try:
        code = compile(spec.expression, "<factor_expr>", "eval")
    except SyntaxError as e:
        raise ValueError(f"expression 语法错误: {e}") from e

    def factor_fn(p: pd.DataFrame) -> pd.DataFrame:
        e = make_operator_env(p)
        # R22 加固: 剥离危险内置可调用对象(双保险, 即使 __builtins__ 已空)。
        # 注意: 白名单变量/算子(如 open=开盘价、abs) 即使与内置同名也不剥离。
        for name in _DANGEROUS_ENV_NAMES:
            if name in _OPERATOR_VARS or name in _OPERATOR_FUNCS:
                continue
            e.pop(name, None)
        try:
            out = eval(code, {"__builtins__": {}}, e)   # noqa: S307 — AST 白名单已放行
        except NameError as exc:  # 运行期才知道的未挂载字段(如子面板裁剪后缺列)
            raise ValueError(
                f"字段未挂载到当前数据源: {getattr(exc, 'name', '') or exc}"
                f" —— 该数据源不提供该字段") from exc
        if isinstance(out, pd.Series):
            out = out.to_frame()
        if not isinstance(out, pd.DataFrame):
            raise TypeError("expression 未产出 DataFrame/Series")
        if isinstance(p.columns, pd.MultiIndex) and "universe_member" in p:
            out = out.where(p["universe_member"].eq(1).fillna(False))
        return out

    return factor_fn


# ---------------------------------------------------------------------------
# 台账与日志
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorConfig:
    workdir: str = "./certalpha_runs"
    n_trials_shared: int = 1          # 全局已尝试假设数(DSR强度), 随运行递增
    dsr_pass: float = 0.95
    wf_icir_pass: float = 0.3
    worst_seg_z_pass: float = -1.96
    pbo_max: float = 0.5
    prescreen: PrescreenThresholds = field(default_factory=PrescreenThresholds)
    holdout_start: Optional[str] = None   # 如 "2024-01-01": 启用一次性封存终审(P0-3)
    seal_data_hash: Optional[str] = None  # G2(2026-09-08): 实际装载面板的数据指纹
                                          # (panel_loader.panel_data_hash(cache_dir));
                                          # 缺省 None → registry 回退 exp_data 旧口径
    holdout_min_abs_ic: float = 0.005     # 封存段 IC 地板
    neutralize_amount: bool = False       # P1-a: log(20日均成交额)流动性代理中性化
    winsorize: bool = False               # F6: 中性化前去极值(截面分位缩尾), 默认关
    winsorize_lower: float = 0.01         # F6: 缩尾下分位
    winsorize_upper: float = 0.99         # F6: 缩尾上分位
    tradability_filter: bool = False      # P1-b: 信号日涨停股标签置 NaN
    tradability_exit: bool = False        # P0 任务1: 出场日(t+h)涨跌停/停牌 mask
    cost_model: bool = False              # P0 任务1: 规模相关 per-stock 成本扣减
    cost_base_bps: float = 1.5            # P0 任务1: 大票基准单边价差(万 1.5)
    cost_spread_bps: float = 3.0          # P0 任务1: 小票额外单边价差(万 3)
    cost_commission_bps: float = 2.5      # P1-1: 单边佣金(万 2.5)
    cost_stamp_bps: float = 5.0           # P1-1: 卖出印花税(单边 0.05%)
    liquidity_filter: bool = False        # P0 任务1: 最小流动性(信号日 amount)过滤
    min_amount: float = 0.0               # P0 任务1: 最小日成交额阈值(元); 0=不限制
    use_universe_mask: bool = False       # P0 任务2: 启用按日 universe(默认关, 保持D3不变)
    universe_type: str = "snapshot_padded"  # P0 任务2: point_in_time | snapshot_padded | none
    param_family: bool = True             # P0-5: 默认构建参数族算 CSCV/PBO(自动候选不再缺 PBO)
    spec_grid: bool = True                # R21: 预筛后/全检前跑规范网格报告(方向一致率+敏感性+盈亏平衡成本)
    spec_grid_min_direction_share: float = 0.7   # R21: 方向一致率阈值(低于→downgrade 建议)
    seed: int = 42                        # P0 任务4: 全局 numpy 种子(让非 LLM 流程可复现)
    use_global_trial_ledger: bool = True  # P0 任务3: 跨 run 持久 trial 计数
    rag_strict: bool = False              # R2: 知识库不可用/无证据时阻断而非降级(接 agent.rag_strict)
    protocol_tag: str = ""                # R4: 人类可读的研究协议标签(绑定 seal + DSR 隔离)
    fwd_timing: str = "next_open"         # R6: 正式运行强制 next_open 标签口径(与 tail 组合成交一致); close_to_close 仅显式 opt-in
    require_full_pipeline_lookahead: bool = False  # 严格确认须提供完整管道 replay runner; 缺失即证据不足
    # 统一评价协议注册中心绑定。业务脚本不得自行拼装这三个值；应由
    # certalpha.evaluation_protocol.bind_protocol 生成并在执行前校验。
    evaluation_protocol_ref: str = ""
    evaluation_protocol_hash: str = ""
    evaluation_binding_hash: str = ""
    prescreen_selection_hash: str = ""  # explicit development-only threshold policy
    signal_version: str = ""
    factor_evaluation_start: str = ""  # history before this day is for features only


# R3: 研究协议 profile —— 严格确认 vs 历史复现。
# 默认 OrchestratorConfig() 等价 legacy_reproduction(仅复现历史 D3 基线用);
# 新研究/答辩证书应显式用 confirmation_*(P0-3 拆分):
#   * confirmation_pit_strict          : 仅允许完整 PIT 数据(universe_type=point_in_time),
#                                        快照降级即拒绝(硬门槛)。
#   * confirmation_snapshot_padded     : 允许单期快照降级, 但证书必须显著披露
#                                        "snapshot_padded research, not strict PIT"。
PROFILES = {
    "legacy_reproduction": {
        "neutralize_amount": False, "winsorize": False,
        "tradability_filter": False, "tradability_exit": False,
        "cost_model": False, "liquidity_filter": False,
        "use_universe_mask": False,
    },
    "confirmation_pit_strict": {
        "neutralize_amount": True, "winsorize": True,
        "tradability_filter": True, "tradability_exit": True,
        "cost_model": True, "liquidity_filter": True,
        "use_universe_mask": True,
        "universe_type": "point_in_time",
        "require_full_pipeline_lookahead": True,
    },
    "confirmation_snapshot_padded": {
        "neutralize_amount": True, "winsorize": True,
        "tradability_filter": True, "tradability_exit": True,
        "cost_model": True, "liquidity_filter": True,
        "use_universe_mask": True,
        "universe_type": "snapshot_padded",
        "require_full_pipeline_lookahead": True,
    },
}
# P0-3 向后兼容别名: 旧名 confirmation_cn_equity == snapshot_padded 版(证书仍须披露降级)
PROFILES["confirmation_cn_equity"] = PROFILES["confirmation_snapshot_padded"]


def config_from_profile(profile: str, **overrides) -> "OrchestratorConfig":
    """R3/P0-3: 按 profile 构造严格/复现配置。

    - "confirmation_pit_strict": 严格 PIT 硬门槛 —— universe_type 必须是
      point_in_time, 快照降级直接拒绝; 且强制 next_open 标签口径。
    - "confirmation_snapshot_padded" (旧名 confirmation_cn_equity): 允许单期
      快照降级, 但证书须显著披露"非严格 PIT"。
    - "legacy_reproduction": 全关(仅复现历史 D3 基线)。
    overrides 可覆盖任意字段(如 workdir / holdout_start / prescreen 阈值)。
    """
    if profile not in PROFILES:
        raise ValueError(f"未知 profile: {profile!r} (可选 {sorted(PROFILES)})")
    cfg = OrchestratorConfig(**PROFILES[profile])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    # P0-1: 正式 profile 强制 next_open 标签口径(close_to_close 仅 legacy 教学路径)
    if profile.startswith("confirmation") and cfg.fwd_timing != "next_open":
        raise RuntimeError(
            f"正式 profile {profile!r} 必须使用 next_open 标签口径, "
            f"当前 fwd_timing={cfg.fwd_timing!r} (close_to_close 仅 legacy 教学路径)")
    # P0-3: 严格 PIT 硬门槛 —— 快照降级直接拒绝, 不产生"伪严格"证书
    if profile == "confirmation_pit_strict" and cfg.universe_type != "point_in_time":
        raise RuntimeError(
            "confirmation_pit_strict 仅允许完整 PIT 数据(universe_type=point_in_time); "
            f"当前 universe_type={cfg.universe_type!r} —— 请改用 "
            "confirmation_snapshot_padded 并在证书显著披露降级")
    return cfg


def protocol_hash(cfg: "OrchestratorConfig", label=None) -> str:
    """R1/R2: 研究协议指纹 = hash(所有评价开关/阈值/标签/统计参数)。

    用于把 trial 事件、seal、DSR 横截面绑定到同一"研究协议"——不同预筛阈值/
    可交易开关/标签/种子的探索不应混用同一 DSR 横截面或同一封存。
    不含运行时状态(n_trials_shared/workdir)。
    """
    # 注册协议是新运行的权威语义指纹。保留下面的旧算法仅用于尚未迁移的
    # 历史复现入口，避免把旧台账静默平移到新口径。
    if getattr(cfg, "evaluation_protocol_hash", ""):
        selection_hash = getattr(cfg, "prescreen_selection_hash", "")
        # Separate development observations across signal semantics. Never
        # generate a fresh holdout identity or change the registered contract.
        if getattr(cfg, "signal_version", "") and not getattr(cfg, "holdout_start", None):
            from .prescreen_options import digest
            return digest([str(cfg.evaluation_protocol_hash), selection_hash, cfg.signal_version])[:16]
        if selection_hash:
            from .prescreen_options import digest
            return digest([str(cfg.evaluation_protocol_hash), selection_hash])[:16]
        return str(cfg.evaluation_protocol_hash)[:16]
    import hashlib
    import json as _json
    from dataclasses import asdict as _asdict
    proto = {
        "dsr_pass": cfg.dsr_pass,
        "wf_icir_pass": cfg.wf_icir_pass,
        "worst_seg_z_pass": cfg.worst_seg_z_pass,
        "pbo_max": cfg.pbo_max,
        "prescreen": _asdict(cfg.prescreen),
        "holdout_start": cfg.holdout_start,
        "holdout_min_abs_ic": cfg.holdout_min_abs_ic,
        "neutralize_amount": cfg.neutralize_amount,
        "winsorize": cfg.winsorize,
        "winsorize_lower": cfg.winsorize_lower,
        "winsorize_upper": cfg.winsorize_upper,
        "tradability_filter": cfg.tradability_filter,
        "tradability_exit": cfg.tradability_exit,
        "cost_model": cfg.cost_model,
        "cost_base_bps": cfg.cost_base_bps,
        "cost_spread_bps": cfg.cost_spread_bps,
        "cost_commission_bps": getattr(cfg, "cost_commission_bps", 2.5),
        "cost_stamp_bps": getattr(cfg, "cost_stamp_bps", 5.0),
        "liquidity_filter": cfg.liquidity_filter,
        "min_amount": cfg.min_amount,
        "use_universe_mask": cfg.use_universe_mask,
        "universe_type": cfg.universe_type,
        "param_family": cfg.param_family,
        "seed": cfg.seed,
        "protocol_tag": getattr(cfg, "protocol_tag", ""),
        "fwd_timing": getattr(cfg, "fwd_timing", "next_open"),  # R6: 标签口径锁进协议指纹, 换口径即新 campaign
        "require_full_pipeline_lookahead": bool(
            getattr(cfg, "require_full_pipeline_lookahead", False)),
    }
    if getattr(cfg, "signal_version", ""):
        proto["signal_version"] = cfg.signal_version
    if label is not None:
        proto["label"] = {"type": getattr(label, "type", ""),
                          "horizon": getattr(label, "horizon", None),
                          "purge": getattr(label, "purge", None),
                          "embargo": getattr(label, "embargo", None)}
    if cfg.holdout_start:
        # 不能将修复前的全样本参数族 PBO 与修复后的训练段 PBO 混入同一协议。
        # 旧 seal/账本保留；协议变化不授权重新使用已消耗的封存区间。
        proto["holdout_param_family_policy"] = "internal_train_eval_v2"
    s = _json.dumps(proto, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def canonical_ast_hash(expression: str) -> str:
    """R2: 候选的规范 AST 指纹 —— 表达式语义归一化后哈希, 用于标识"同一候选"。

    与 pool._family_hash 同源(ast.unparse 归一化), 但独立用于 trial 事件绑定,
    使 DSR 横截面可回溯到具体候选(而非仅 factor_id 字符串)。
    """
    import hashlib
    try:
        norm = _ast.unparse(_ast.parse(expression, mode="eval"))
    except Exception:  # noqa: BLE001
        norm = expression
    norm = norm.replace(" ", "").lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


class Orchestrator:
    """一条 for 循环 + 一份 rejection_log 的极简编排壳。"""

    def __init__(self, cfg: OrchestratorConfig | None = None):
        import numpy as _np
        from dataclasses import asdict as _asdict
        from . import trial_ledger as _tl
        from . import manifests as _mf
        from ._paths import CACHE_DIR as _CACHE

        self.cfg = cfg or OrchestratorConfig()
        self.workdir = Path(self.cfg.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.ledger = self.workdir / "ledger.jsonl"
        self.reject_log_path = self.workdir / "rejection_log.jsonl"
        self.pool_path = self.workdir / "pool.jsonl"
        self.pool = FactorPool.from_ledger(str(self.pool_path)) if self.pool_path.exists() else FactorPool()
        self._done_ids = self._load_done_ids()

        # P0 任务4: 固定 numpy 种子, 让非 LLM 流程(cscv/walk_forward)可复现
        _np.random.seed(int(self.cfg.seed))

        # P0 任务3: 跨 Orchestrator 跨 run 持久 trial 计数 —— 入口同步全局 ledger
        if self.cfg.use_global_trial_ledger:
            self.cfg.n_trials_shared = _tl.sync_n_trials(self.cfg.n_trials_shared)

        # P0 任务4: 配置 snapshot + code/data hash 入档
        # (code_manifest 由 scripts/make_code_manifest.py 显式生成; 启动时只读 latest)
        self._code_manifest_hash = _mf.code_manifest_hash()
        self._data_manifest_hash = _mf.data_manifest_hash(_CACHE)
        # R1/R2: 研究协议指纹 —— 绑定 trial 事件/DSR 横截面/seal campaign
        self._protocol_hash = protocol_hash(self.cfg)
        # 实时落盘器(可选): 默认 None 零开销; 挂 LiveFeed 后每个因子结果即时写盘
        self.live_feed = None
        try:
            _mf.write_config_snapshot(self.cfg, str(self.workdir))
        except Exception:  # noqa: BLE001
            pass

        # P0 任务4: 种子 ledger(每次 __init__ 也算一次"启动播种", 便于审计)
        try:
            _mf.append_seed_ledger(str(self.workdir), self.cfg.seed,
                                   factor_id="<init>", stage="orch_init")
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    def _campaign_id(self) -> str:
        """R2: campaign 标识 = 协议 + 代码 + 数据(不含切点/frozen shortlist)。

        用于 DSR 横截面的 campaign 过滤 —— 同一协议+代码+数据下的探索属同一
        campaign, 跨协议/跨版本不混用。seal 的 campaign 键(含切点+冻结候选集)
        见 holdout.seal_key_for, 与这里语义不同(seal 是"消耗锁", 这是"统计域")。
        """
        import hashlib
        s = f"{self._protocol_hash}|{self._code_manifest_hash}|{self._data_manifest_hash}"
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------
    def _load_done_ids(self) -> set[str]:
        done = set()
        if self.ledger.exists():
            with open(self.ledger, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done.add(json.loads(line)["factor_id"])
        return done

    def _append(self, record: dict):
        if record.get('configuration_trial'):
            from .trading_design import finish_trial
            finish_trial(self.workdir,record['configuration_trial'],record.get('status','unknown'),verdict=record.get('verdict'))
        # P0 任务4: 每条 ledger 自动带 config 快照 + seed + code/data manifest hash,
        # 让"什么代码/什么数据/什么配置/什么种子"产出的结果可审计/不可覆盖。
        from dataclasses import asdict as _asdict
        record.setdefault("config", _asdict(self.cfg))
        record.setdefault("seed", int(self.cfg.seed))
        record.setdefault("code_manifest_hash", self._code_manifest_hash)
        record.setdefault("data_manifest_hash", self._data_manifest_hash)
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_rejection(self, factor_id: str, family: str, reason_code: str, detail: str):
        with open(self.reject_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "factor_id": factor_id, "family": family,
                "reason_code": reason_code, "detail": detail,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, ensure_ascii=False) + "\n")

    def rejection_summary(self) -> dict:
        from .spec import summarize_rejections
        rows = []
        if self.reject_log_path.exists():
            with open(self.reject_log_path, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
        return summarize_rejections(rows)

    # ------------------------------------------------------------------
    def process(
        self,
        spec: FactorSpec,
        panel: pd.DataFrame,
        forward_returns: pd.DataFrame,
        param_family_returns: Optional[pd.DataFrame] = None,
        lookahead_probe_dates: Optional[list] = None,
        universe_mask: Optional[pd.DataFrame] = None,
        model_meta: dict | None = None,
        corporate_actions: Optional[list[dict]] = None,
        full_pipeline_runner: Optional[Callable] = None,
        full_pipeline_probe_dates: Optional[list] = None,
        statistical_campaign: dict | None = None,
    ) -> dict:
        """单因子全流程。幂等: 已完成的 factor_id 直接跳过。

        universe_mask: date×code 布尔 (P0 任务2 接口预留)。当
        OrchestratorConfig.use_universe_mask=True 且传入时, 在 ②c 评估协议前
        先按 universe_mask 剔除不可选股(默认 False 不启用, 保持 D3 数字不变)。
        """
        if self.cfg.holdout_start and param_family_returns is not None:
            # 外部矩阵即便日期看似在 train 内，也不能证明生成/筛参时未见 holdout。
            # 拒绝而非裁剪；在编译、试验计数、预筛、seal 写入之前即失败。
            raise ValueError(
                "sealed confirmation forbids external param_family_returns; "
                "pass None so the family is built internally on train_eval")
        if self.cfg.holdout_start:
            if (not isinstance(panel.index, pd.DatetimeIndex)
                    or not isinstance(forward_returns.index, pd.DatetimeIndex)
                    or not panel.index.equals(forward_returns.index)):
                raise ValueError("sealed confirmation requires identical panel/label dates")
            if (panel.index.hasnans or not panel.index.is_unique
                    or not panel.index.is_monotonic_increasing):
                raise ValueError("sealed confirmation requires valid, unique, increasing dates")
        if spec.factor_id in self._done_ids:
            return {"status": "skipped_done", "factor_id": spec.factor_id}

        from .factor_window import score_metadata, selection_sign
        sign = selection_sign(spec.params)
        if self.cfg.use_universe_mask and universe_mask is not None:
            from .factor_window import with_membership
            panel = with_membership(panel, universe_mask)
            universe_mask = panel["universe_member"].astype(bool)
        evaluation_start = getattr(self.cfg, "factor_evaluation_start", "")
        warmup = int(panel.index.get_loc(pd.Timestamp(evaluation_start))) if evaluation_start else 0

        family = spec.params.get("family", "unclassified")
        t_start = time.perf_counter()
        record: dict = {"factor_id": spec.factor_id, "stages": {}}
        trk = StateTracker(spec.factor_id)   # 显式状态机: 每步转移留痕

        # 正式 worker 启用 selection audit 时，自动把每次候选/协议选择快照落入
        # hash-chain。若 holdout 已查看，之后改公式/方向/窗口/阈值/股票池/模型/
        # 成本/组合规则会被 post_holdout_changes 判为独立性破坏。
        from .full_pipeline_lookahead import record_configuration_from_env
        record_configuration_from_env({
            "formula": spec.expression,
            "direction": spec.params.get("direction"),
            "window": spec.params.get("window"),
            "threshold": {
                "dsr_pass": self.cfg.dsr_pass,
                "prescreen": vars(self.cfg.prescreen),
                "holdout_min_abs_ic": self.cfg.holdout_min_abs_ic,
            },
            "universe": {
                "enabled": self.cfg.use_universe_mask,
                "type": self.cfg.universe_type,
            },
            "model": model_meta or {"mode": "single_factor_formula"},
            "cost": {
                "enabled": self.cfg.cost_model,
                "base_bps": self.cfg.cost_base_bps,
                "spread_bps": self.cfg.cost_spread_bps,
                "commission_bps": self.cfg.cost_commission_bps,
                "stamp_bps": self.cfg.cost_stamp_bps,
            },
            "portfolio_rule": {
                "fwd_timing": self.cfg.fwd_timing,
                "tradability_entry": self.cfg.tradability_filter,
                "tradability_exit": self.cfg.tradability_exit,
                "liquidity_filter": self.cfg.liquidity_filter,
            },
        }, reason=f"orchestrator.process factor_id={spec.factor_id}")

        # ---- 合同校验 ----
        if spec.params.get('trading_design') is not None:
            from .trading_design import identity
            try: spec.params.update(identity(spec.expression,spec.params['trading_design']))
            except (ValueError, TypeError, KeyError): pass  # spec.validate records the failure below
        problems = spec.validate()
        if problems and any("lookahead" not in p for p in problems):
            # lookahead 未检测单独处理; 其余合同问题直接拒
            hard = [p for p in problems if "lookahead" not in p]
            if hard:
                spec.verdict, spec.reject_reason = "rejected", "; ".join(hard)
                self.log_rejection(spec.factor_id, family, "spec_invalid", spec.reject_reason)
                record.update(status="rejected", verdict=spec.verdict,
                              state=trk.current.value,
                              state_history=trk.history_payload())
                self._append(record)
                return record

        # ---- ② 沙箱编译 + 执行 + 前视检测 ----
        # DSR 强度: 每个真实假设尝试都计数(编译/前视/预筛全失败均计入探索试验),
        # 防止"只统计预筛通过者"带来的多重检验修正低估(选择性报告)。
        # P0 任务3: 跨 run 持久 trial ledger(默认开启), 防止"换 Orchestrator 重跑"规避
        if self.cfg.use_global_trial_ledger:
            from . import trial_ledger as _tl
            trial_id = _tl.increment(
                label=spec.factor_id or spec.hypothesis[:40],
                event_type="process_entry",
                factor_id=spec.factor_id,
                family_id=spec.params.get("formula_family_hash") or (spec.family_id if hasattr(spec, "family_id") else ""),
                seed=self.cfg.seed,
                protocol_hash=self._protocol_hash,
                campaign_id=self._campaign_id(),
                ast_hash=(spec.params.get("configuration_hash") or canonical_ast_hash(spec.expression)),
                model_meta=model_meta,
                trial_kind="confirmatory",        # P2-5: 正式评估候选
                is_confirmatory=True,
                selection_reason="process_entry")
            record["trial_id"] = trial_id
            self.cfg.n_trials_shared = _tl.sync_n_trials(self.cfg.n_trials_shared)
            try:
                from . import manifests as _mf
                _mf.append_seed_ledger(str(self.workdir), self.cfg.seed,
                                       factor_id=spec.factor_id, stage="process")
            except Exception:  # noqa: BLE001
                pass
        else:
            self.cfg.n_trials_shared += 1
        if spec.params.get('trading_design') is not None:
            from .trading_design import register_trial
            record['configuration_trial'] = register_trial(self.workdir,spec.expression,spec.params['trading_design'],existing_trial_id=trial_id if self.cfg.use_global_trial_ledger else self.cfg.n_trials_shared)
        try:
            factor_fn = compile_expression(spec, panel)
            factor = factor_fn(panel)
        except Exception as e:
            trk.advance(FactorState.FAILED_COMPILE, str(e)[:120])
            self.log_rejection(spec.factor_id, family, "compile_fail", str(e)[:200])
            record.update(status="rejected", verdict="rejected", error=str(e)[:200],
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record

        lr = detect_lookahead(factor_fn, panel, probe_dates=lookahead_probe_dates,
                              f_full_precomputed=factor)
        spec.lookahead_checked = True
        record["stages"]["lookahead"] = {k: lr[k] for k in ("lookahead", "worst_diff", "tol", "checked_points")}
        if lr["lookahead"]:
            trk.advance(FactorState.FAILED_LOOKAHEAD, f"worst_diff={lr['worst_diff']}")
            spec.verdict, spec.reject_reason = "rejected", f"lookahead detected: {lr['violations'][:2]}"
            self.log_rejection(spec.factor_id, family, "lookahead", spec.reject_reason)
            record.update(status="rejected", verdict="rejected",
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record
        # Audit and consume the SAME postprocessed result. Do not audit the raw
        # expression and then silently apply unaudited transforms downstream.
        if self.cfg.winsorize or self.cfg.neutralize_amount:
            from .factor_postprocess import replay_postprocessed_factor
            def _rebuild_factor(explicit_panel):
                return compile_expression(spec, explicit_panel)(explicit_panel)
            final_factor, post_diag, post_audit = replay_postprocessed_factor(
                _rebuild_factor, panel, self.cfg, lookahead_probe_dates)
            record["stages"]["final_factor_lookahead"] = post_audit
            if post_audit["verdict"] != "passed":
                msg = f"final factor prefix replay {post_audit['verdict']}"
                trk.advance(FactorState.FAILED_LOOKAHEAD, msg)
                spec.verdict, spec.reject_reason = "rejected", msg
                self.log_rejection(spec.factor_id, family, "final_factor_lookahead", msg)
                record.update(status="rejected", verdict="rejected",
                              state=trk.current.value, state_history=trk.history_payload())
                self._append(record)
                return record
            factor = final_factor
            record["stages"].update(post_diag)
        trk.advance(FactorState.LOOKAHEAD_PASSED, f"checked_points={lr['checked_points']}")

        # ---- ②b 完整管道截断重算 ----
        # 公式级探针只能证明 factor_fn 本身不读未来。严格确认还必须让同一 runner
        # 重建股票池/清洗/填充/缩尾/标准化/中性化/选特征/PCA/训练/选参/信号/组合。
        # 缺 runner、缺阶段、随机性不稳定或任一阶段不一致都 fail-closed，不能把
        # “检测脚本跑完”误写成“完整链无前视”。历史复现 profile 保留旧口径。
        if getattr(self.cfg, "require_full_pipeline_lookahead", False):
            from .full_pipeline_lookahead import audit_full_pipeline
            if full_pipeline_runner is None:
                msg = ("strict confirmation requires full_pipeline_runner; formula-only "
                       "lookahead evidence is insufficient")
                trk.advance(FactorState.FAILED_LOOKAHEAD, msg)
                self.log_rejection(spec.factor_id, family,
                                   "full_pipeline_lookahead_missing", msg)
                record["stages"]["full_pipeline_lookahead"] = {
                    "verdict": "not_evaluated", "error": msg}
                record.update(status="rejected", verdict="rejected",
                              state=trk.current.value,
                              state_history=trk.history_payload())
                self._append(record)
                return record
            _fp_dates = full_pipeline_probe_dates
            if _fp_dates is None and lookahead_probe_dates is not None:
                _fp_dates = [panel.index[int(i)] if isinstance(i, (int, np.integer)) else i
                             for i in lookahead_probe_dates]
            fp = audit_full_pipeline(
                full_pipeline_runner, panel, probe_dates=_fp_dates,
                min_history=warmup + 20,
                seed=int(self.cfg.seed), require_temporal_contract=True,
                expected_factor=factor, check_future_perturbation=True)
            record["stages"]["full_pipeline_lookahead"] = fp
            if fp.get("verdict") != "passed":
                msg = (f"full pipeline lookahead audit {fp.get('verdict')}: "
                       f"violations={len(fp.get('violations', []))}, "
                       f"errors={len(fp.get('errors', []))}")
                trk.advance(FactorState.FAILED_LOOKAHEAD, msg[:120])
                self.log_rejection(spec.factor_id, family,
                                   "full_pipeline_lookahead", msg)
                record.update(status="rejected", verdict="rejected",
                              state=trk.current.value,
                              state_history=trk.history_payload())
                self._append(record)
                return record

        # Preserve history for all expression and transform replays. Only the
        # scored interval may contribute labels, gate statistics or trades.
        history_panel = panel
        if warmup:
            panel = panel.iloc[warmup:]
            forward_returns = forward_returns.loc[panel.index]
            factor = factor.loc[panel.index]
            record["stages"]["signal_window"] = {
                "warmup_days": warmup, "evaluation_start": evaluation_start}

        # ---- ②c0 P0 任务2: 按日 universe_mask (接口预留, 默认不启用) ----
        if self.cfg.use_universe_mask and universe_mask is not None:
            from .tradability import mask_forward_returns, mask_stats
            _um = universe_mask.reindex_like(forward_returns).fillna(False)
            forward_returns = mask_forward_returns(forward_returns, ~_um)
            record["stages"]["universe_mask"] = {
                "type": self.cfg.universe_type,
                "masked_frac": round(float((~_um).mean().mean()), 4),
                "note": "按日 universe(成分+上市满N日+退市)剔除不可选股; "
                        "universe_type 由数据层标注",
            }

        # ---- ②c P0 任务1 评估协议: 中性化 + 入出场日约束 + 成本 + 流动性 ----
        if (self.cfg.neutralize_amount or self.cfg.tradability_filter
                or self.cfg.tradability_exit or self.cfg.cost_model
                or self.cfg.liquidity_filter or self.cfg.winsorize):
            import pandas as _pd
            from .tradability import (limit_up_mask, mask_forward_returns,
                                       mask_stats, exit_untradable_mask)
            try:
                _codes = panel["close"].columns
            except AttributeError:
                _codes = panel.columns
            _untrad = _pd.DataFrame(False, index=panel.index, columns=_codes)
            # Winsorization and neutralization already executed and replayed
            # above. Reapplying them here would change the audited artifact.
            # 2) 入场日(mask 信号日 t 的涨跌停)
            if self.cfg.tradability_filter:
                _up = limit_up_mask(panel["close"], panel["high"])
                _untrad = _untrad | _up
                record["stages"]["tradability_signal"] = mask_stats(_up, forward_returns)
            # 3) 出场日(mask t+h 不可成交的票 —— 多头卖出侧用跌停封板)
            if self.cfg.tradability_exit:
                _h = int(spec.label.horizon)
                _low = panel.get("low")
                _ex = exit_untradable_mask(panel["close"], panel.get("high"),
                                           low=_low, horizon=_h) if _low is not None \
                    else exit_untradable_mask(panel["close"], panel.get("high"),
                                             horizon=_h)
                _untrad = _untrad | _ex
                record["stages"]["tradability_exit"] = {
                    "horizon": _h,
                    "exit_basis": "limit_down" if _low is not None else "legacy_limit_up",
                    "exit_masked_frac": float(_ex.values.mean()),
                }
            # 5) 流动性过滤(信号日 amount < min 视为不可建仓)
            if self.cfg.liquidity_filter:
                from .liquidity import min_amount_mask, liquidity_stats
                try:
                    _amt = panel["amount"]
                except KeyError as e:
                    raise ValueError(
                        "liquidity_filter=True 但面板无 amount 字段") from e
                _liq = min_amount_mask(_amt, min_amount=self.cfg.min_amount)
                _untrad = _untrad | _liq
                record["stages"]["liquidity"] = liquidity_stats(_liq)
            # 4) 统一 mask forward_returns(取所有并集)
            if _untrad.any().any():
                forward_returns = mask_forward_returns(forward_returns, _untrad)
            # 6) 成本扣减(per-stock 规模相关)
            _gross_fwd_full = None      # R21: 成本扣减前毛收益快照(供 spec_grid breakeven)
            if self.cfg.cost_model:
                from .cost import (build_size_dependent_cost, apply_costs,
                                   cost_summary)
                try:
                    _amt_c = panel["amount"]
                except KeyError as e:
                    raise ValueError(
                        "cost_model=True 但面板无 amount 字段") from e
                _cost = build_size_dependent_cost(
                    _amt_c, base_bps=self.cfg.cost_base_bps,
                    spread_bps=self.cfg.cost_spread_bps,
                    commission_bps=self.cfg.cost_commission_bps,
                    stamp_bps=self.cfg.cost_stamp_bps)
                _gross_fwd_full = forward_returns.copy()   # 扣成本前快照
                forward_returns = apply_costs(forward_returns, _cost)
                record["stages"]["cost"] = cost_summary(_cost)
                # 读数升级 #9: 成本侵蚀读数 —— gross/net IC 差 + Grinold 口径
                # 盈亏平衡持有期(在因子算出后的 ④b 尾部指标处填充 per-horizon 曲线)。
                # 此处仅记 median round-trip 供报告展示。
                record["stages"]["cost"]["median_round_trip_decimal"] = round(
                    float(np.nanmedian(_cost.to_numpy(dtype=float))), 6)

        # ---- ②b 一次性封存分割(P0-3): 全链闸门只在 train 段标定 ----
        # 注意: seal/frozen_shortlist 在预筛通过后才冻结(见 ③ 之后),
        # 因为候选集=预筛通过候选, 在预筛前冻结会得到空集(时序 bug)。
        split = None
        if self.cfg.holdout_start:
            from .holdout import split_dates
            # 边界隔离: 去掉 train 段末尾 horizon+purge 天(标签跨入 holdout)
            embargo = spec.label.horizon + spec.label.purge
            split = split_dates(panel.index, holdout_start=self.cfg.holdout_start,
                                embargo=embargo)
            panel_eval = panel.loc[split.train_eval_dates(panel.index)]
            fwd_eval = forward_returns.loc[split.train_eval_dates(forward_returns.index)]
            factor_train = factor.loc[split.train_eval_dates(factor.index)]
            record["stages"]["holdout_split"] = {
                "holdout_start": split.holdout_start,
                "n_train": split.n_train, "n_holdout": split.n_holdout,
                "n_train_eval": split.n_train_eval, "embargo": embargo,
                "note": "闸门在train_eval标定(已隔离边界embargo天防标签泄漏), "
                        "holdout只做一次终审(seal已锁切点)"}
        else:
            panel_eval, fwd_eval, factor_train = panel, forward_returns, factor

        # ---- ③ 廉价预筛 (train 段) ----
        # 修复(P0-7): 预筛必须对【已中性化的 factor】评估, 而非重新 factor_fn 生成
        # 原始因子——否则预筛看到的是未去规模暴露的原始信号, 与后续全检/入池
        # 看到的中性化信号不一致(中性化"未贯穿预筛")。
        # 用 factor_train(已是 train_eval 子集, 与 fwd_eval 同日期轴)避免轴错位。
        # Full-check, holdout and HAC accept raw factors plus the declared sign.
        # Ranking, turnover and descriptive portfolios consume selection scores.
        train_scores = factor_train * sign
        pr = prescreen(lambda p: train_scores, panel_eval, fwd_eval,
                       thresholds=self.cfg.prescreen,
                       # 时间轴切割(2026-09-08): 启用按日 universe 时,
                       # 覆盖度按"池内口径"折算 —— 与工作台预筛路径一致,
                       # 防止 PIT 早期成分少(2015 年 66 只)被全表面板分母误杀
                       universe_mask=(universe_mask if (
                           self.cfg.use_universe_mask and universe_mask is not None)
                           else None))
        spec.ic.mean_rankic, spec.ic.icir, spec.ic.coverage = pr.mean_rankic, pr.icir, pr.coverage
        # R18: AlphaAgent 式信息指标(仅信息不设闸); getattr 兼容旧替身/自定义结果对象
        record["stages"]["prescreen"] = {"passed": pr.passed, "mean_rankic": pr.mean_rankic,
                                         **score_metadata(spec.params, pr),
                                         "turnover": getattr(pr, "turnover", None),
                                         "icir": pr.icir, "coverage": pr.coverage,
                                         "cs_autocorr": getattr(pr, "cs_autocorr", 0.0),
                                         "monthly_ic_pos_share": getattr(pr, "monthly_ic_pos_share", 0.0),
                                         "n_months": getattr(pr, "n_months", 0),
                                         # 区分度/实操性(仅信息; getattr 兼容旧结果对象)
                                         "monotonicity": getattr(pr, "monotonicity", 0.0),
                                         "strict_monotonic": getattr(pr, "strict_monotonic", False),
                                         "group_means": getattr(pr, "group_means", []),
                                         "top_bottom_spread": getattr(pr, "top_bottom_spread", 0.0),
                                         "annual_turnover": getattr(pr, "annual_turnover", 0.0),
                                         # 读数升级 #4/#5: 置换检验 p 值 + 信号半衰期
                                         "monotonicity_pvalue": getattr(pr, "monotonicity_pvalue", None),
                                         "signal_halflife_days": getattr(pr, "signal_halflife_days", None),
                                         "autocorr_lags": getattr(pr, "autocorr_lags", {})}
        # P0-① 修复: ICIR 观测写入移到预筛判定之后(无论通过与否), 使 DSR 的
        # trials_sr_std 横截面口径与批量链(mine_r24/ledger_backfill)一致 ——
        # 都是"所有尝试的 ICIR 分布"(噪声尝试分布), 而非幸存者分布。
        # 仅当 icir 真实计算过(非"有效截面日不足"早退占位)才记录。
        # F1/R2 语义不变: 不计入新 trial; 绑定 protocol_hash/campaign_id/ast_hash。
        if self.cfg.use_global_trial_ledger and getattr(pr, "icir_valid", False):
            from . import trial_ledger as _tl
            _tl.append_observation(spec.factor_id, pr.icir, trial_id=trial_id,
                                   family_id=family, seed=self.cfg.seed,
                                   protocol_hash=self._protocol_hash,
                                   campaign_id=self._campaign_id(),
                                   ast_hash=(spec.params.get("configuration_hash") or canonical_ast_hash(spec.expression)),
                                   model_meta=model_meta)

        if not pr.passed:
            trk.advance(FactorState.FAILED_PRESCREEN, "; ".join(pr.failures)[:120])
            spec.verdict, spec.reject_reason = "rejected", "; ".join(pr.failures)
            self.log_rejection(spec.factor_id, family, "prescreen", spec.reject_reason)
            record.update(status="rejected", verdict="rejected",
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record
        trk.advance(FactorState.SCREENED,
                    f"rankic={pr.mean_rankic} icir={pr.icir}")

        # R1: frozen_shortlist 冻结 + campaign seal 写入/校验。
        # 移到预筛通过后: 候选集=预筛通过候选(ast_hash), 在预筛前冻结会得空集。
        if self.cfg.holdout_start:
            from .holdout import (ensure_seal, seal_path_for, seal_key_for,
                                   read_seal, read_frozen_shortlist_hash,
                                   write_frozen_shortlist)
            from ._paths import CACHE_DIR
            from .manifests import code_manifest_hash, data_manifest_hash
            _code_h = code_manifest_hash()
            _data_h = data_manifest_hash(CACHE_DIR)
            _froz = read_frozen_shortlist_hash(self._protocol_hash)
            if not _froz:
                # 未冻结(或空集冻结无效): 冻结当前预筛通过候选集(ast_hash)
                from . import trial_ledger as _tl
                _cands = [e.get("ast_hash", "") for e in _tl.read_events()
                          if e.get("event_type") == "icir_observed"
                          and e.get("protocol_hash") == self._protocol_hash]
                _froz = write_frozen_shortlist(self._protocol_hash, _cands)
            _ck = seal_key_for(self.cfg.holdout_start, _code_h, _data_h,
                               self._protocol_hash, _froz)
            _seal_path = seal_path_for(str(self.workdir), campaign_key=_ck)
            # G2: registry 的 data_hash 用实际装载面板指纹(cfg.seal_data_hash),
            # 缺省回退 exp_data 旧口径; G1: 段尾=面板末日, 供重叠度判定。
            _reg_data_h = self.cfg.seal_data_hash or _data_h
            _panel_end = (str(panel.index[-1])[:10]
                          if len(panel.index) else "")
            ensure_seal(_seal_path, self.cfg.holdout_start, str(self.workdir),
                        protocol_tag=self.cfg.protocol_tag,
                        protocol_hash=self._protocol_hash,
                        holdout_end=_panel_end,
                        data_hash=_reg_data_h)
            # 诚实标注: 当前候选是否在冻结候选集内(R1: 新候选需新 campaign)
            _cur_ast = canonical_ast_hash(spec.expression)
            try:
                _frozen_file = Path(_seal_path).parent / f"frozen_{self._protocol_hash}.json"
                if _frozen_file.exists():
                    import json as _json
                    _frozen_cands = set(_json.loads(_frozen_file.read_text(encoding="utf-8"))
                                        .get("candidates", []))
                    # 读数升级 #8: 封存纪律压力 —— 冻结时/当前候选集规模与冻结集外占比。
                    # out_of_set_share 高 = 候选集持续膨胀, 大量候选从未经过冻结纪律。
                    _all_ast = {e.get("ast_hash", "") for e in _tl.read_events()
                                if e.get("event_type") == "icir_observed"
                                and e.get("protocol_hash") == self._protocol_hash
                                and e.get("ast_hash")}
                    _out_of_set = len(_all_ast - _frozen_cands)
                    record["stages"]["frozen_shortlist"] = {
                        "candidate_in_frozen_set": _cur_ast in _frozen_cands,
                        "n_frozen": len(_frozen_cands),
                        "hash": _froz,
                        "n_candidates_now": len(_all_ast),
                        "n_out_of_frozen_set": _out_of_set,
                        "out_of_set_share": round(_out_of_set / max(len(_all_ast), 1), 4),
                    }
            except Exception:  # noqa: BLE001
                pass

        # ---- ④ 昂贵全检 (DSR 主闸 / PBO 条件闸; train 段) ----
        # 注意: n_trials_shared 已在 ② 处对每个真实假设尝试递增(含探索失败),
        # 此处不再重复计数, 避免 DSR 多重检验修正被低估。
        # P0-5: 若开启了 param_family 且调用方未提供参数族, 则用 train 段数据
        # 默认构建参数族(扰动主数值参数)→ 自动 LLM/种子候选也能算 PBO。
        feature_history = history_panel.loc[:panel_eval.index[-1]] if warmup else panel_eval
        if self.cfg.param_family and param_family_returns is None:
            from .param_family import build_param_family_returns
            param_family_returns = build_param_family_returns(
                spec, feature_history, fwd_eval)
            if param_family_returns is not None:
                from .param_family import validate_param_family_dates
                validate_param_family_dates(param_family_returns, panel_eval.index)
                record.setdefault("stages", {})["param_family"] = {
                    "n_configs": param_family_returns.shape[1],
                    "configs": list(param_family_returns.columns),
                    "scope": "train_eval" if split is not None else "unsealed_input",
                    "n_dates": len(param_family_returns),
                    "first_date": str(param_family_returns.index.min()),
                    "last_date": str(param_family_returns.index.max()),
                    "holdout_start": self.cfg.holdout_start,
                    "embargo": (spec.label.horizon + spec.label.purge
                                if split is not None else 0),
                }
        # F1 修复: 从全局 trial ledger 读 ICIR 横截面, 喂入 DSR 做实测 trials_sr_std。
        # 样本不足(如首个因子)时 full_check 会标 dsr_ok=inconclusive, 三态不放过。
        # R2: 按 protocol_hash 过滤, 只取同一研究协议内候选的 ICIR(防跨 campaign 混用)。
        trials_icir_series = None
        dsr_n_trials = max(self.cfg.n_trials_shared, 2)
        if self.cfg.use_global_trial_ledger:
            try:
                from . import trial_ledger as _tl
                # P1-4: DSR 横截面按 code/data/protocol/campaign 四字段隔离,
                # 防不同代码/数据/协议版本的候选混入同一多重检验总体
                _code_h, _data_h = _tl.current_manifest_hashes()
                trials_icir_series = _tl.read_icir_series(
                    protocol_hash=self._protocol_hash,
                    code_manifest_hash=_code_h or None,
                    data_manifest_hash=_data_h or None)
                # V9 修复: 协议域含动态 holdout 切点, 每次切点漂移都会把
                # 回填观测隔离在旧域外(横截面<5 → DSR 永远 inconclusive)。
                # 严格域样本不足时回退 campaign 域(同代码+数据, 不限切点)——
                # 多重检验总体的语义是"同研究预算下的候选分布", 切点不改变
                # 候选集本身。回退在 dsr_note 中显式标注, 不静默放宽。
                _dsr_domain_note = ""
                if trials_icir_series is not None and len(trials_icir_series) < 5:
                    _fb = _tl.read_icir_series(
                        code_manifest_hash=_code_h or None,
                        data_manifest_hash=_data_h or None)
                    if len(_fb) >= 5:
                        trials_icir_series = _fb
                        _dsr_domain_note = (f"DSR横截面回退campaign域"
                                            f"(n={len(_fb)})")
                # R2 修复: n_trials 与 ICIR 横截面同一口径 —— 只统计本 campaign
                # (同协议+代码+数据)内已入 process_entry 的试验数, 而非全局计数。
                # 此前用全局 n_trials_shared 会把 ws_play 调试/其他 campaign 的
                # 探索计入 DSR 零界, 使正式因子被无关试验拖死(829 全局 vs 1 有效)。
                # F5 修复(2026-09-07 num_trials 审计): 协议域计数可被"换协议"重置
                # —— 实锤: 63 个候选跨协议重跑、71 个 campaign 把 12019 次尝试切碎,
                # 最狠的 404b 域独占 9837。多重检验总体的正确语义是"同一份数据上
                # 总共看过多少次", 与阈值无关。现取双口径较大值:
                #   协议域(原口径, 防跨研究混用) vs code+data 域(换协议重跑不豁免)。
                _evts = _tl.read_events()
                _n_own = sum(1 for e in _evts
                             if e.get("event_type") == "process_entry"
                             and e.get("protocol_hash") == self._protocol_hash
                             and (e.get("campaign_id") or "") == self._campaign_id())
                _n_cd = sum(1 for e in _evts
                            if e.get("event_type") == "process_entry"
                            and (e.get("code_manifest_hash") or "") == (_code_h or "")
                            and (e.get("data_manifest_hash") or "") == (_data_h or ""))
                _n_trials_domain = "protocol+campaign"
                if _n_own >= 1:
                    dsr_n_trials = max(_n_own, 2)   # ppf 域要求 n_trials>=2
                if _n_cd > dsr_n_trials:
                    dsr_n_trials = _n_cd
                    _n_trials_domain = "code+data(F5 加严: 协议切换不重置试验计数)"
                record.setdefault("stages", {})["dsr_trial_domain"] = {
                    "n_protocol_campaign": _n_own, "n_code_data": _n_cd,
                    "used": int(dsr_n_trials), "domain": _n_trials_domain,
                }
            except _tl.LedgerError:
                raise
            except Exception:  # noqa: BLE001
                trials_icir_series = None

        # ---- ③b 规范网格报告(预筛后/全检前; R18/R20: 方向一致率+敏感性+盈亏平衡成本) ----
        # 结果只记录(报告器), 不参与判定闸门; 不抛异常阻断主流程。
        if self.cfg.spec_grid:
            try:
                from .spec_grid_report import spec_grid_report as _sgr
                _sg_cost = None
                _sg_gross = None
                if self.cfg.cost_model:
                    try:
                        _sg_cost = _cost.loc[fwd_eval.index]
                        _sg_gross = _gross_fwd_full.loc[fwd_eval.index]
                    except (NameError, AttributeError, KeyError):
                        pass
                _sg_rep = _sgr(spec, feature_history, fwd_eval,
                              cost_matrix=_sg_cost,
                              gross_forward_returns=_sg_gross,
                              family_returns=param_family_returns)
                record["stages"]["spec_grid"] = _sg_rep.to_dict()
            except Exception as _sge:  # noqa: BLE001
                record["stages"]["spec_grid"] = {"error": str(_sge)[:200]}

        fc = full_check(factor_train, fwd_eval,
            n_trials=dsr_n_trials,
            param_family_returns=param_family_returns,
            dsr_pass=self.cfg.dsr_pass,
            wf_icir_pass=self.cfg.wf_icir_pass,
            worst_seg_z_pass=self.cfg.worst_seg_z_pass,
            pbo_max=self.cfg.pbo_max,
            trials_icir_series=trials_icir_series,
            horizon=int(spec.label.horizon), direction=spec.params.get("direction", 1))
        spec.oos.walk_forward_icir = fc["walk_forward"]["wf_icir"]
        spec.oos.dsr = fc["dsr"]["probability"]
        spec.oos.param_family_size = int(fc["pbo"]["n_configs"]) if fc["pbo"] else 0
        spec.oos.pbo = fc["pbo"]["pbo"] if fc["pbo"] else None
        record["stages"]["fullcheck"] = fc
        # R2: DSR 样本分层 —— 报告 raw/evaluable/prescreen_passed/DSR 样本数,
        # 使"试验个数"与"SR/ICIR 离散度样本"两个集合的关系可回溯。
        if self.cfg.use_global_trial_ledger:
            try:
                from . import trial_ledger as _tl
                _evts = _tl.read_events()
                _evals = [e for e in _evts
                          if e.get("event_type") == "icir_observed"
                          and e.get("protocol_hash") == self._protocol_hash]
                record["stages"]["dsr_population"] = {
                    "raw_trials": int(self.cfg.n_trials_shared),
                    "evaluable_trials": len(_evals),
                    "prescreen_passed_trials": len(_evals),
                    "dsr_sample_size": len(trials_icir_series or []),
                    "protocol_hash": self._protocol_hash,
                    "campaign_id": self._campaign_id(),
                    # 读数升级 #2: 新旧口径对照 —— 口径统一后横截面=全尝试分布;
                    # 幸存者口径(仅预筛通过≈近似)的 std 与新口径并列, 修复影响可回溯。
                    "trials_sr_std": round(float(np.std(trials_icir_series, ddof=1)), 4)
                                     if trials_icir_series is not None
                                     and len(trials_icir_series) > 1 else None,
                    "trials_sr_std_survivor_approx": round(float(np.std(
                        [e.get("icir", 0.0) for e in _evals
                         if e.get("icir") is not None], ddof=1)), 4)
                        if len(_evals) > 1 else None,
                    # 读数升级 #7: 试验预算消耗率 —— 本 campaign 消耗的试验数 /
                    # DSR 检验力下限(文献 n≥30)。低于 1 → 多重检验修正证据不足。
                    # (用本块 _evts 重算, 不依赖前置 try 块的 _n_own, 防路径间 NameError)
                    "trial_budget_ratio": round(sum(
                        1 for e in _evts
                        if e.get("event_type") == "process_entry"
                        and e.get("protocol_hash") == self._protocol_hash
                        and (e.get("campaign_id") or "") == self._campaign_id()) / 30.0, 2),
                    "trial_budget_min_required": 30,
                }
            except Exception:  # noqa: BLE001
                pass

        # ---- ④b 工程级组合执行证据 ---------------------------------------
        # 只在统一 PIT 状态与公司行动显式到位时计算；缺件返回结构化“证据不足”，
        # 不回退到理想 close/open 组合。若启用 holdout，严格只消费 train_eval，
        # 避免组合读数提前查看封存区间。
        try:
            from .portfolio_execution import safe_portfolio_execution
            _pf = factor_train if split is not None else factor
            _pp = panel_eval if split is not None else panel
            _pm = (universe_mask.reindex(index=_pf.index, columns=_pf.columns,
                                         fill_value=False)
                   if universe_mask is not None else None)
            if _pm is not None and "universe_member" in \
                    _pp.columns.get_level_values(0):
                # 统一数据层的 universe_member 是权威来源；外部 mask 仅可收紧，
                # 不可把池外证券重新放回。修改副本，避免污染因子计算面板。
                _pp = _pp.copy()
                _pp.loc[:, ("universe_member", slice(None))] = (
                    _pp["universe_member"].astype(bool) & _pm).to_numpy()
            _ca = (None if corporate_actions is None else [
                r for r in corporate_actions
                if pd.Timestamp(r.get("ex_date")) <= pd.Timestamp(_pf.index.max())])
            record["stages"]["portfolio_execution"] = safe_portfolio_execution(
                _pf * sign, _pp, corporate_actions=_ca,
                history_panel=history_panel.iloc[:warmup].tail(20) if warmup else None,
                trading_design=spec.params.get("trading_design"))
        except Exception as _e:  # noqa: BLE001 — 组合证据不足不改变因子闸门结论
            record["stages"]["portfolio_execution"] = {
                "status": "INSUFFICIENT_EXECUTION_EVIDENCE",
                "reason": str(_e)[:500],
                "claim_boundary": "不得据此宣称扣成本组合有效。",
            }

        if getattr(self.cfg, "strict_backtest_data", False):
            from .backtest_data_guard import require_execution_evidence
            require_execution_evidence(record["stages"]["portfolio_execution"])

        from .statistical_validation import (InferencePolicy, statistical_report,
            bind_current_trial, apply_statistical_gates)
        _campaign = statistical_campaign or {}
        _current_ic = daily_rank_ic(factor_train, fwd_eval).reindex(factor_train.index)
        _journal = record["stages"]["portfolio_execution"].get("trade_journal")
        record["stages"]["statistical_report"] = statistical_report(
            _current_ic,
            direction=spec.params.get("direction"),
            policy=InferencePolicy(horizon=int(spec.label.horizon)),
            journal=_journal, roster=_campaign.get("roster"),
            records=_campaign.get("records"), target=spec.factor_id)
        _binding = bind_current_trial(_campaign, target=spec.factor_id,
            ic_series=_current_ic, direction=spec.params.get("direction"), journal=_journal)
        if _campaign:
            from .confirmation_evidence import validate_search_population
            try:
                record["stages"]["search_population"] = validate_search_population(_campaign)
            except (KeyError, TypeError, ValueError) as exc:
                _binding = {"status": "insufficient", "reason": str(exc)}
        apply_statistical_gates(fc, record["stages"]["statistical_report"], _binding,
            dsr_pass=self.cfg.dsr_pass, pbo_max=self.cfg.pbo_max)
        spec.oos.dsr = fc["dsr"].get("probability")
        spec.oos.pbo = fc["pbo"].get("pbo") if fc["pbo"] else None
        spec.oos.param_family_size = int(fc["pbo"].get("n_configs", 0)) if fc["pbo"] else 0

        # ---- ④c 旧尾部研究诊断(保留历史可比, 明确不作组合证据) ----
        # E-10/P1-2: 消费同一已处理净收益 forward_returns(含 universe/涨跌停/流动性/成本)
        # cost_scope 枚举: per_stock_net(cost_model 已扣成交成本) / raw_gross(未扣)
        selection_scores = factor * sign
        tail = tail_portfolio_metrics(selection_scores, panel, net_forward=forward_returns,
                                      cost_scope=("per_stock_net"
                                                  if self.cfg.cost_model
                                                  else "raw_gross"),
                                      universe_mask=(universe_mask if self.cfg.use_universe_mask else None))
        if tail:
            record["stages"]["tail_portfolio"] = tail
        # O2+O5: 平台口径复刻(Top-30/日频/open成交/买万2.5卖万2.5+千1)
        # 仅历史描述性诊断，不作为平台等价回测或正式组合证据。
        # §7.2 (2026-10-15 升级): 确认路径必须传同源 universe_mask —— 此前漏传,
        # 预筛路径传而确认路径不传 → 同一报告内平台复刻指标可能出自不同股票池。
        # 条件门与 L1243(评估协议)一字一致: use_universe_mask 开启且掩码存在才生效,
        # 否则 None 保持既有默认行为(含 D3 数字不变语义)。
        try:
            _psm = platform_style_metrics(
                selection_scores, panel,
                history_panel=history_panel.iloc[:warmup].tail(20) if warmup else None,
                universe_mask=(universe_mask
                               if (self.cfg.use_universe_mask
                                   and universe_mask is not None) else None))
            if _psm:
                record["stages"]["platform_replica"] = _psm
        except Exception as _e:  # noqa: BLE001 — 读数失败不阻塞
            record["stages"]["platform_replica"] = {"error": str(_e)[:120]}

        # 读数升级 #9: 成本侵蚀读数(gross vs net IC + 盈亏平衡持有期)。
        # 用扣成本前的快照 _gross_fwd_full 对读; 无成本模型时静默跳过。
        if self.cfg.cost_model:
            try:
                from .cost import ic_decay_after_cost
                _gfc = _gross_fwd_full.reindex(
                    index=factor.index, columns=factor.columns)
                record["stages"]["cost"]["ic_decay"] = ic_decay_after_cost(
                    selection_scores, _gfc, _cost)
            except Exception as _e:  # noqa: BLE001 — 读数失败不阻塞
                record["stages"]["cost"]["ic_decay_error"] = str(_e)[:120]

        if fc["suggest_verdict"] == "passed":
            spec.verdict = "passed"          # ← 回归修复: 状态机改造时曾遗漏此行
            trk.advance(FactorState.FULLCHECKED,
                        f"dsr={spec.oos.dsr} wf_icir={spec.oos.walk_forward_icir}")
        elif fc["suggest_verdict"] == "inconclusive":
            # F1 修复: 关键闸门(DSR)证据不足 → needs_revision, 绝不当作 passed。
            # 既不是 rejection(未证伪), 也不能入池(未证立) —— 诚实三态。
            inconc = [g for g, ok in fc["gates"].items() if ok == "inconclusive"]
            trk.advance(FactorState.FAILED_FULLCHECK, "inconclusive:" + ",".join(inconc))
            spec.verdict = "needs_revision"
            spec.reject_reason = "evidence_inconclusive: " + ",".join(inconc)
            self.log_rejection(spec.factor_id, family, "evidence_inconclusive",
                               spec.reject_reason)
            record.update(status="needs_revision", verdict="needs_revision",
                          reject_reason=spec.reject_reason,
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record
        else:
            failed = [g for g, ok in fc["gates"].items() if not ok]
            trk.advance(FactorState.FAILED_FULLCHECK, ",".join(failed))
            spec.verdict = "rejected"
            spec.reject_reason = "gate_fail: " + ",".join(failed)
            self.log_rejection(spec.factor_id, family, "gate_fail", spec.reject_reason)
            record.update(status="rejected", verdict="rejected",
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record

        # ---- ④c holdout 一次性终审(P0-3): 封存段方向 + |IC| 地板 ----
        if split is not None:
            # P0-② 修复: 冻结集已锁定时, 冻结集外的新候选不得复用旧 holdout 段
            # (那是"换候选集"的选择性数据挖掘通道, 与"换切点"同罪)。
            # 新候选需新 campaign(消费新 holdout 段), 判 needs_revision 拒绝复用旧段。
            if self.cfg.holdout_start:
                from .holdout import read_frozen_shortlist_candidates
                _frozen_cands = read_frozen_shortlist_candidates(self._protocol_hash)
                _cur_ast = canonical_ast_hash(spec.expression)
                if _frozen_cands is not None and _cur_ast not in _frozen_cands:
                    _reason = ("holdout 冻结集已锁定, 当前候选不在冻结集内 —— "
                               "新候选需新 campaign(新 holdout 段), 禁止复用旧段终审")
                    trk.advance(FactorState.FAILED_HOLDOUT, "frozen_set_mismatch")
                    spec.verdict = "needs_revision"
                    spec.reject_reason = _reason
                    self.log_rejection(spec.factor_id, family,
                                       "frozen_set_mismatch", _reason)
                    record["stages"]["holdout"] = {
                        "passed": False, "status": "inconclusive",
                        "reason": _reason, "candidate_in_frozen_set": False,
                    }
                    record.update(status="needs_revision", verdict="needs_revision",
                                  reject_reason=spec.reject_reason,
                                  state=trk.current.value,
                                  state_history=trk.history_payload())
                    self._append(record)
                    return record
            from .holdout import holdout_ic_check, sign_consistency
            hd = holdout_ic_check(
                factor.loc[split.holdout_dates(factor.index)],
                forward_returns.loc[split.holdout_dates(forward_returns.index)],
                min_abs_ic=self.cfg.holdout_min_abs_ic,
                direction=spec.params.get("direction"), horizon=int(spec.label.horizon))
            # holdout_ic_check reports raw descriptive moments alongside signed HAC.
            for key in ("mean_ic", "icir"):
                hd["raw_" + key] = hd.get(key)
                if hd.get(key) is not None:
                    hd[key] *= sign
            hd["train_mean_ic"] = spec.ic.mean_rankic
            hd["sign_consistent"] = sign_consistency(spec.ic.mean_rankic,
                                                     hd.get("mean_ic") or 0.0)
            hd["passed"] = bool(hd["passed"] and hd["sign_consistent"])
            # F2: watch 且方向不一致 → 降级 fail (方向反了不是"证据不足"是"反证")
            if hd.get("status") == "watch" and not hd["sign_consistent"]:
                hd["status"] = "fail"
                hd["reason"] += "; 且IC方向与train不一致, watch降级fail"
            if not hd["passed"]:
                hd["reason"] = (hd.get("reason") or "") + \
                    ("" if hd.get("sign_consistent") else "; IC方向与train不一致")
            # F3: 市场微观结构差异度 —— 失效时区分"过拟合"与"制度切换不适用"
            try:
                from .holdout import regime_shift_report
                _close = panel["close"] if "close" in panel.columns.get_level_values(0) else None
                _amt = None
                if isinstance(panel.columns, pd.MultiIndex) and "amount" in panel.columns.get_level_values(0):
                    _amt = panel["amount"]
                _rs = regime_shift_report(_close if _close is not None else panel, _amt,
                                          split.train_mask, split.holdout_mask)
                hd["regime_shift"] = _rs
                if (not hd["passed"]) and _rs.get("regime_shift_detected"):
                    hd["failure_class"] = "regime_shift_possible"
                    hd["reason"] += "; [F3] 训练/封存段市场结构差异>40%, 失效或为制度切换不适用而非过拟合, 建议重估"
                elif not hd["passed"]:
                    hd["failure_class"] = "overfit_or_decay"
            except Exception as _e:  # noqa: BLE001 — 读数失败不阻塞终审
                hd["regime_shift"] = {"error": str(_e)[:120]}
            record["stages"]["holdout"] = hd
            # F2: watch → 落观察名单(append-only哈希链), 裁决时点预注册
            if hd.get("status") == "watch":
                try:
                    from .holdout import append_watch_entry
                    append_watch_entry({
                        "factor_id": spec.factor_id,
                        "expression": spec.expression,
                        "family_id": family,
                        "entered_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                        "holdout": {k: hd.get(k) for k in
                                    ("mean_ic", "z_hac", "n", "train_mean_ic")},
                        "power": hd.get("power"),
                        "regime_shift": hd.get("regime_shift"),
                        "verdict_rule": "single-shot on data strictly after seal_end; "
                                        "no re-judging on consumed holdout",
                    })
                    hd["watchlisted"] = True
                except Exception as _we:  # noqa: BLE001
                    hd["watchlist_error"] = str(_we)[:120]
            if not hd["passed"]:
                trk.advance(FactorState.FAILED_HOLDOUT,
                            f"holdout: {hd.get('reason') or '未过'}")
                spec.verdict = "rejected"
                spec.reject_reason = "holdout_fail: " + (hd.get("reason") or "未过封存终审")
                self.log_rejection(spec.factor_id, family, "holdout_fail", spec.reject_reason)
                record.update(status="rejected", verdict="rejected",
                              state=trk.current.value,
                              state_history=trk.history_payload())
                self._append(record)
                return record

        # ---- 入池(族哈希+|corr|>0.6 硬闸; 池相关用 train 段IC序列, 不偷看holdout) ----
        ics = daily_rank_ic(train_scores, fwd_eval)
        adm = self.pool.try_admit(spec, ics)
        record["stages"]["pool"] = {"admitted": adm.admitted, "reason": adm.reason,
                                    "max_abs_corr": adm.max_abs_corr}
        if not adm.admitted:
            trk.advance(FactorState.FAILED_POOL, f"{adm.reason} vs {adm.corr_with}")
            spec.verdict, spec.reject_reason = "rejected", f"pool: {adm.reason} vs {adm.corr_with}"
            self.log_rejection(spec.factor_id, family, adm.reason, spec.reject_reason)
            record.update(status="rejected", verdict="rejected",
                          state=trk.current.value,
                          state_history=trk.history_payload())
            self._append(record)
            return record
        trk.advance(FactorState.IN_POOL)

        self.pool.to_ledger(str(self.pool_path))
        record["stages"]["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        record.update(status="passed", verdict="passed",
                      cert_json=spec.to_json(),
                      state=trk.current.value,
                      state_history=trk.history_payload())
        self._append(record)
        return record

    # ------------------------------------------------------------------
    def run_batch(
        self,
        specs_and_panels: list[tuple[FactorSpec, pd.DataFrame, pd.DataFrame]],
        hypothesis_note: Optional[str] = None,
    ) -> list[dict]:
        """批量跑。开头注入 rejection 统计摘要(不是逐条叙事)。"""
        summary = self.rejection_summary()
        note = hypothesis_note or ""
        print(f"[orchestrator] rejection摘要注入假设生成端: {json.dumps(summary, ensure_ascii=False)}\n{note}")
        results = []
        for spec, panel, fwd in specs_and_panels:
            r = self.process(spec, panel, fwd)
            print(f"[orchestrator] {spec.factor_id}: {r.get('status')} ({list(r.get('stages', {}).keys())})")
            results.append(r)
        return results

    # ------------------------------------------------------------------
    def run_agent_loop(
        self,
        agent,
        panel: pd.DataFrame,
        forward_returns: pd.DataFrame,
        n_rounds: int = 5,
        query: str = "A股截面因子挖掘 因子构建 异象",
        param_family_fn: Optional[Callable[[FactorSpec], Optional[pd.DataFrame]]] = None,
    ) -> list[dict]:
        """自主闭环 (P0-1): LLM 提假设 → 全链验证 → 回注淘汰统计 → 再迭代.

        agent: 实现 ``propose(rejection_log_rows, seq, query) -> FactorSpec`` 的对象
               (HypothesisAgent 或任何兼容实现; ScriptedClient 为离线保底轨)。
        每轮:
          1. 读 rejection_log(原始行) → agent.build_context 只喂统计摘要
          2. agent.propose 产出假设(带 RAG 引用)
          3. process 全链验证(过闸入池 / 淘汰入档)
          4. 下一轮自动读到本轮淘汰统计 → 生成端避开高失败率家族
        propose 合同失败(如空 rationale)不崩溃: 记 propose_fail 后继续,
        保证现场 LLM 抽风时闭环不中断。
        """
        if self.cfg.holdout_start and param_family_fn is not None:
            # 先阻断回调本身，不能等它读完全样本后才在 process 拒绝结果。
            raise ValueError(
                "sealed confirmation forbids external param_family_fn; "
                "use the internal train_eval family builder")
        from .llm_adapter import read_rejection_log
        results: list[dict] = []
        prior_candidates: list[dict] = []   # 已提候选(expression/family), 抑制同质微调
        lf = self.live_feed   # 实时落盘(可选): 每轮事件即时写 workdir, None 时零开销
        # R2: 把编排器的严格 RAG 开关注入 agent, 使"知识库不可用/无证据"时阻断而非降级
        try:
            agent.rag_strict = bool(self.cfg.rag_strict)
        except Exception:  # noqa: BLE001
            pass
        # QuantaAlpha 式方向分化(R18): 开局把研究方向展开为正交子方向,
        # 逐轮轮换检索焦点(离线轨/失败自动回退原 query, 不阻塞闭环)。
        planned: list[str] | None = None
        if n_rounds >= 3:
            try:
                planned = agent.plan_directions(query)
            except Exception:  # noqa: BLE001
                planned = None
            if planned and len(planned) >= 2:
                print(f"[agent_loop] 方向分化: {planned}")
        for seq in range(1, n_rounds + 1):
            if lf is not None:
                lf.round_start(seq)
            rows = read_rejection_log(str(self.reject_log_path))
            round_query = (planned[(seq - 1) % len(planned)]
                           if planned else query)
            try:
                # 修复: 累积传 prior_candidates(每轮已提候选的表达式/家族),
                # 让 build_context 的"禁止同质微调"约束真正生效——此前从不传,
                # LLM 无法感知历史提案, 反复提出同构因子(如连续两轮同窗反转)。
                # 兼容旧式 propose(rows, seq, query) 签名桩(测试/第三方 agent):
                # 不支持 prior_candidates 参数时不传, 不因签名差异中断闭环。
                try:
                    spec = agent.propose(rows, seq=seq, query=round_query,
                                         prior_candidates=prior_candidates)
                except TypeError as _te:
                    if "prior_candidates" in str(_te):
                        spec = agent.propose(rows, seq=seq, query=round_query)
                    else:
                        raise
            except Exception as e:  # noqa: BLE001 — 生成端故障不中断闭环
                # P0 任务3: propose_fail 也算"一次假设尝试", 计入全局 trial ledger
                if self.cfg.use_global_trial_ledger:
                    from . import trial_ledger as _tl
                    _tl.increment(label=f"propose_fail_{seq:03d}", event_type="propose_fail",
                                  seed=self.cfg.seed)
                    self.cfg.n_trials_shared = _tl.sync_n_trials(self.cfg.n_trials_shared)
                else:
                    self.cfg.n_trials_shared += 1
                self.log_rejection(f"agent_propose_{seq:03d}", "agent",
                                   "propose_fail", str(e)[:200])
                results.append({"status": "propose_failed", "seq": seq,
                                "error": str(e)[:200]})
                if lf is not None:
                    lf.emit(results[-1])
                print(f"[agent_loop] round {seq}: propose 失败({str(e)[:80]}) → 记 rejection 继续")
                continue
            pf = param_family_fn(spec) if param_family_fn else None
            # 累积已提候选(下一轮 build_context 用它抑制同族重复)
            prior_candidates.append({
                "expression": spec.expression,
                "family": str(spec.params.get("family", "")),
            })
            # R3: 把生成端模型版本留痕带入 process → 写入 trial ledger
            model_meta = {
                "provider": getattr(agent, "last_provider", "unknown"),
                "model": getattr(agent, "last_model", "unknown"),
                "temperature": getattr(agent, "last_temperature", None),
                "prompt_hash": getattr(agent, "last_prompt_hash", ""),
            }
            r = self.process(spec, panel, forward_returns,
                             param_family_returns=pf, model_meta=model_meta)
            st = list(r.get("stages", {}).keys())
            print(f"[agent_loop] round {seq}: {spec.factor_id} -> {r.get('status')} stages={st}")
            # 可观测性: 被拒因子的提案详情也落进结果(台账 rejection 路径不存表达式)
            r["proposed"] = {
                "factor_id": spec.factor_id,
                "hypothesis": spec.hypothesis,
                "expression": spec.expression,
                "params": spec.params,
                "kb_docs": spec.source.kb_docs,
            }
            results.append(r)
            if lf is not None:
                lf.emit(r)   # 回测一完成即落盘, 不等整轮结束
        return results
