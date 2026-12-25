# -*- coding: utf-8 -*-
"""受限 DSL AST 变异/交叉 (裁定顺序第8项: GP=受限 DSL AST 变异交叉, 非任意 Python 生成)。

词表与模板层完全同源 (dsl.py 同一批字段/窗口/算子, 不新增算子 = 不改协议);
每个提议子必须过 static_check (深度/复杂度上限) 才能出闸, 过不了就返回 None
由调用方回退模板参数路径 — fail-closed, 不放行越限表达式。

只做三类安全变异: ①窗口字面量在协议窗口集内步进 ②同族同签名算子互换
③字段同族互换/整体 rank 包裹-拆解; 交叉 = 同名算子子树替换。全程 rng 种子化。
"""
import ast
import random

from . import dsl
from .static_checks import static_check, MAX_DEPTH  # noqa: F401

FIELDS = ("close", "open", "high", "low", "volume", "amount")
FIELD_SWAP = (("close", "open"), ("volume", "amount"))
# 同签名算子族 — 每组 (src, dst) 使 src 可换为 dst 且 dst 可换为 src。
# 当同一 src 有多个 dst 时, _m_op 从中随机选一个。
OP_SWAP: tuple[tuple[str, str], ...] = (
    ("ts_mean", "ts_std"),
    ("ts_max", "ts_min"),   # 双极值互换
    ("ts_max", "abs"),      # ts_max 也可换为 abs
    ("ts_sum", "ts_rank"),
    ("ts_sum", "ts_mean"),
)
WINDOW_OPS = {"ts_mean", "ts_std", "ts_delta", "delay", "ts_rank", "ts_max", "ts_min",
              "ts_sum", "wma", "resi", "corr"}
# 全词表 (静态核验用): 模板层出现过的全部算子 + 字段
ALLOWED_CALLS = set(WINDOW_OPS) | {"rank", "abs"}
ALLOWED_NAMES = set(FIELDS)


def _ok(expr: str) -> bool:
    sc = static_check(expr)
    return bool(sc.get("ok"))


def _calls(tree: ast.AST) -> list:
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]


def _to_src(tree: ast.AST) -> str:
    return ast.unparse(tree)


def _m_window(tree: ast.AST, rng: random.Random):
    """窗口字面量在协议窗口集内步进 (只动窗口算子的整型末参)。"""
    wset = list(dsl.W)
    cands = [n for n in _calls(tree)
             if n.func.id in WINDOW_OPS and n.args
             and isinstance(n.args[-1], ast.Constant)
             and isinstance(n.args[-1].value, int)
             and not isinstance(n.args[-1].value, bool)
             and int(n.args[-1].value) in wset]
    if not cands:
        return None
    node = rng.choice(cands)
    i = wset.index(int(node.args[-1].value))
    node.args[-1] = ast.Constant(value=wset[(i + rng.choice([1, -1])) % len(wset)])
    return tree


def _m_op(tree: ast.AST, rng: random.Random):
    """同族同签名算子互换 (ts_mean↔ts_std 等, 只换函数名, 不动结构)。

    当同一算子有多个交换目标时 (如 ts_max↔ts_min, ts_max↔abs),
    随机选一个可达目标进行互换。
    """
    # 构建多值映射: src -> [dst1, dst2, ...]
    swap_map: dict[str, set[str]] = {}
    for a, b in OP_SWAP:
        swap_map.setdefault(a, set()).add(b)
        swap_map.setdefault(b, set()).add(a)
    cands = [n for n in _calls(tree) if n.func.id in swap_map]
    if not cands:
        return None
    node = rng.choice(cands)
    targets = list(swap_map[node.func.id])
    node.func = ast.Name(id=rng.choice(targets), ctx=ast.Load())
    return tree


def _m_field(tree: ast.AST, rng: random.Random):
    """同族字段互换: close↔open / volume↔amount。"""
    m = {a: b for a, b in FIELD_SWAP} | {b: a for a, b in FIELD_SWAP}
    cands = [n for n in ast.walk(tree)
             if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
             and n.id in m and not isinstance(n, ast.Call)]
    if not cands:
        return None
    node = rng.choice(cands)
    node.id = m[node.id]
    return tree


def _m_rank(tree: ast.AST, rng: random.Random):
    """整体 rank 包裹 / 顶层 rank 拆解。"""
    if (isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
            and tree.func.id == "rank" and rng.random() < 0.5):
        return tree.args[0]                                  # 拆
    return ast.Call(func=ast.Name(id="rank", ctx=ast.Load()),
                    args=[tree], keywords=[])                # 包


_MUTATORS = (_m_window, _m_op, _m_field, _m_rank)


def mutate(expression: str, rng: random.Random, trials: int = 24):
    """变异 → 过 static_check 才返回; 全部失败返回 None (调用方回退模板路径)。"""
    for _ in range(trials):
        try:
            tree = ast.parse(str(expression), mode="eval").body
        except SyntaxError:
            return None
        fn = rng.choice(_MUTATORS)
        try:
            out = fn(tree, rng)
        except (ValueError, IndexError, TypeError):
            continue
        if out is None:
            continue
        try:
            src = _to_src(out)
        except Exception:
            continue
        if src != str(expression) and _ok(src):
            return src
    return None


def crossover(expr1: str, expr2: str, rng: random.Random, trials: int = 24):
    """同名算子子树替换交叉 → 过 static_check 才返回; 失败返回 None。"""
    for _ in range(trials):
        try:
            t1 = ast.parse(str(expr1), mode="eval").body
            t2 = ast.parse(str(expr2), mode="eval").body
        except SyntaxError:
            return None
        donor = [n for n in _calls(t2)]
        host = [n for n in _calls(t1)]
        shared = {n.func.id for n in donor} & {n.func.id for n in host}
        if not shared:
            continue
        d = rng.choice([n for n in donor if n.func.id in shared])
        h = rng.choice([n for n in host if n.func.id in shared])
        # 把 h 替换为 d 的拷贝
        try:
            donor_sub = ast.parse(_to_src(d), mode="eval").body
        except Exception:
            continue
        parent = {id(c): c for c in ast.walk(t1) if isinstance(c, ast.AST)}
        replaced = _replace_node(t1, h, donor_sub)
        if replaced is None:
            continue
        try:
            src = _to_src(t1)
        except Exception:
            continue
        if src not in (str(expr1), str(expr2)) and _ok(src):
            return src
        del parent
    return None


def _replace_node(tree: ast.AST, target, new_sub) -> bool:
    """把 tree 中与 target 相同 id 的节点换成 new_sub (直接子节点位)。"""
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if value is target:
                setattr(node, field, new_sub)
                return True
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if item is target:
                        value[i] = new_sub
                        return True
    return None


def propose(pop_exprs: list, rng: random.Random, allow_crossover: bool = True):
    """从种群表达式产生 AST 子: 随机变异或交叉; 全失败返回 None。"""
    exprs = [e for e in pop_exprs if isinstance(e, str) and e]
    if not exprs:
        return None
    if allow_crossover and len(exprs) >= 2 and rng.random() < 0.5:
        a, b = rng.sample(exprs, 2)
        child = crossover(a, b, rng)
        if child:
            return child, "ast_crossover"
    src = mutate(rng.choice(exprs), rng)
    if src:
        return src, "ast_mutate"
    return None


def mutate_for_failure(expression: str, codes: list[str], rng: random.Random):
    """Suggest a bounded repair direction; never assume it improves economics."""
    try:
        tree = ast.parse(str(expression), mode="eval").body
    except SyntaxError:
        return None
    codes = set(codes)
    if "F07" in codes or "F04" in codes:
        # Slower windows are only a hypothesis for high turnover / instability.
        candidates = [n for n in _calls(tree) if n.func.id in WINDOW_OPS
                      and n.args and isinstance(n.args[-1], ast.Constant)
                      and n.args[-1].value in dsl.W]
        if candidates:
            node = rng.choice(candidates)
            larger = [w for w in dsl.W if w > node.args[-1].value]
            if larger:
                node.args[-1] = ast.Constant(value=larger[0])
    elif codes & {"F03", "F05", "F06"}:
        tree = _m_field(tree, rng)
    elif codes & {"F08", "F09"} and isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == "rank":
        tree = tree.args[0]
    else:
        return None
    if tree is None:
        return None
    src = _to_src(tree)
    return src if src != expression and _ok(src) else None


def assert_whitelist(expression: str) -> None:
    """审计用: 表达式只准出现词表白名单内的算子/字段, 越界即 AssertionError。

    额外检查窗口算子的末参为字面量 (防动态窗口/变量参数混入);
    对 ts_quantile 额外检查分位数参数 (第二参) 为合法字面量。
    """
    tree = ast.parse(str(expression), mode="eval")
    for n in _calls(tree):
        assert n.func.id in ALLOWED_CALLS, f"越界算子 {n.func.id}"
        if n.func.id in WINDOW_OPS and n.args:
            assert isinstance(n.args[-1], ast.Constant), (
                f"{n.func.id} 末参必须为字面量")
            if n.func.id == "ts_quantile" and len(n.args) >= 2:
                assert isinstance(n.args[1], ast.Constant), (
                    "ts_quantile 分位数参数必须为字面量")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            assert n.id in ALLOWED_NAMES or n.id in ALLOWED_CALLS, f"越界名字 {n.id}"
        if isinstance(n, ast.Attribute) or isinstance(n, (ast.Lambda, ast.ListComp,
                                                          ast.DictComp, ast.Subscript)):
            raise AssertionError(f"越界 AST 节点 {type(n).__name__}")


__all__ = ["mutate", "crossover", "propose", "assert_whitelist",
           "mutate_for_failure", "ALLOWED_CALLS", "ALLOWED_NAMES"]
