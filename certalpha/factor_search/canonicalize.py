# -*- coding: utf-8 -*-
"""表达式规范化与查重 (v2: 补结合律归一)。

canonical: AST 递归重建字符串 —
  * 「交换律 + 结合律」纯算术节点 (Add, Mult): 递归打平同类节点, 子节点 canonical
    表示排序后以 n 元形式重建 ⇒ 任意二叉括号化与运算次序归一 (用户 2026-10-10 裁定);
  * 双重一元负号折叠 (-(-x) → x) 按 **AST 结构** 判定 —— v1 用字符串前缀推断
    (inner.startswith("-(") + 切片), 在 n 元表示下会丢括号;
  * 浮点统一 repr; 括号由结构决定, 与书写无关;
  * **不做**结合律/交换律处理: Sub, Div, Mod, Pow 及其余一切算子
    (时序/rank/窗口/比较/逻辑) —— 它们不可交换, 或括号化会改变语义。
canonical_hash = sha256(canonical)[:16]。
"""
import ast
import hashlib
import math
from dataclasses import dataclass

# 同时满足交换律与结合律 ⇒ 可安全打平并排序重建
_ASSOC_COMMUTATIVE = (ast.Add, ast.Mult)
_OPNAME = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
           ast.Mod: "%", ast.Pow: "**"}


def _flatten(node: ast.AST, optype) -> list:
    """递归打平同类节点: (a+b)+c 与 a+(b+c) 都得到 [a, b, c]。"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, optype):
        return _flatten(node.left, optype) + _flatten(node.right, optype)
    return [node]


def _canon(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _canon(node.body)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            raise ValueError("布尔常量禁止")
        return repr(float(v)) if isinstance(v, float) else str(int(v))
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.op, ast.UAdd):
            return _canon(node.operand)
        inner = node.operand
        # -(-x) → x: 按 AST 结构折叠, 不做字符串前缀推断
        if isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.USub):
            return _canon(inner.operand)
        return "-" + _canon(inner)      # BinOp 结果恒自带括号, 无歧义
    if isinstance(node, ast.BinOp):
        op = _OPNAME[type(node.op)]
        if isinstance(node.op, _ASSOC_COMMUTATIVE):
            # 打平 → 子节点 canonical 排序 → n 元重建
            parts = sorted(_canon(x) for x in _flatten(node, type(node.op)))
            return "(" + op.join(parts) + ")"
        l, r = _canon(node.left), _canon(node.right)
        return f"({l}{op}{r})"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("canonical 仅支持具名算子调用")
        args = ",".join(_canon(a) for a in node.args)
        return f"{node.func.id}({args})"
    raise ValueError(f"canonical 不支持节点 {type(node).__name__}")


def canonicalize(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"语法错误: {e}") from e
    return _canon(tree)


def canonical_hash(expression: str) -> str:
    return hashlib.sha256(canonicalize(expression).encode("utf-8")).hexdigest()[:16]


def _number(node: ast.AST) -> float | int | None:
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
        return None
    if isinstance(node.value, (int, float)) and math.isfinite(float(node.value)):
        return node.value
    return None


def _constant(value: float | int) -> ast.Constant:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("constant fold produced a non-finite value")
    return ast.Constant(value=int(value) if value.is_integer() else value)


def _same_ast(left: ast.AST, right: ast.AST) -> bool:
    return ast.dump(left, include_attributes=False) == ast.dump(
        right, include_attributes=False)


class _AlgebraicNormalizer(ast.NodeTransformer):
    """Conservative identities only; never rewrites data-dependent calls."""

    def visit_UnaryOp(self, node: ast.UnaryOp):  # noqa: N802
        node = self.generic_visit(node)
        if isinstance(node.op, ast.UAdd):
            return node.operand
        if isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.UnaryOp) and isinstance(
                    node.operand.op, ast.USub):
                return node.operand.operand
            value = _number(node.operand)
            if value is not None:
                return _constant(-value)
        return node

    def visit_Call(self, node: ast.Call):  # noqa: N802
        node = self.generic_visit(node)
        if not isinstance(node.func, ast.Name):
            return node
        name = node.func.id
        # delay(delay(x,a),b) == delay(x,a+b), for literal non-negative lags.
        if name == "delay" and len(node.args) == 2:
            inner, outer_window = node.args
            if (isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Name)
                    and inner.func.id == "delay" and len(inner.args) == 2):
                a, b = _number(inner.args[1]), _number(outer_window)
                if a is not None and b is not None and a >= 0 and b >= 0:
                    return ast.Call(func=ast.Name(id="delay", ctx=ast.Load()),
                                    args=[inner.args[0], _constant(a + b)],
                                    keywords=[])
        return node

    def visit_BinOp(self, node: ast.BinOp):  # noqa: N802
        node = self.generic_visit(node)
        left, right = node.left, node.right
        lv, rv = _number(left), _number(right)
        if lv is not None and rv is not None:
            try:
                if isinstance(node.op, ast.Add):
                    return _constant(lv + rv)
                if isinstance(node.op, ast.Sub):
                    return _constant(lv - rv)
                if isinstance(node.op, ast.Mult):
                    return _constant(lv * rv)
                if isinstance(node.op, ast.Div) and rv != 0:
                    return _constant(lv / rv)
                if isinstance(node.op, ast.Mod) and rv != 0:
                    return _constant(lv % rv)
                if isinstance(node.op, ast.Pow):
                    return _constant(lv ** rv)
            except (ArithmeticError, OverflowError, ValueError):
                pass

        if isinstance(node.op, ast.Add):
            if lv == 0:
                return right
            if rv == 0:
                return left
        elif isinstance(node.op, ast.Sub):
            if rv == 0:
                return left
            if _same_ast(left, right):
                return _constant(0)
        elif isinstance(node.op, ast.Mult):
            if lv == 0 or rv == 0:
                return _constant(0)
            if lv == 1:
                return right
            if rv == 1:
                return left
            if lv == -1:
                return ast.UnaryOp(op=ast.USub(), operand=right)
            if rv == -1:
                return ast.UnaryOp(op=ast.USub(), operand=left)
        elif isinstance(node.op, ast.Div):
            if rv == 1:
                return left
            # ts_sum(x,w)/w == ts_mean(x,w), only when both literal windows agree.
            if (isinstance(left, ast.Call) and isinstance(left.func, ast.Name)
                    and left.func.id == "ts_sum" and len(left.args) == 2
                    and rv is not None and rv > 0
                    and _number(left.args[1]) == rv):
                return ast.Call(func=ast.Name(id="ts_mean", ctx=ast.Load()),
                                args=list(left.args), keywords=[])
        return node


def _normalise_algebraic_tree(expression: str) -> ast.Expression:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"语法错误: {exc}") from exc
    # Some rewrites expose a second identity (for example 1*(-(-x))).  Iterate
    # to a stable AST with a hard cap, rather than relying on transformer order.
    prior = None
    for _ in range(8):
        tree = _AlgebraicNormalizer().visit(tree)
        ast.fix_missing_locations(tree)
        dumped = ast.dump(tree, include_attributes=False)
        if dumped == prior:
            break
        prior = dumped
    return tree


def algebraic_canonicalize(expression: str) -> str:
    """Second-layer canonical form without changing the historical AST hash.

    It adds constant folding, neutral-element removal and registered equivalent
    window rewrites.  The original :func:`canonicalize` remains the immutable
    layer-1 identity used by historical evidence.
    """
    tree = _normalise_algebraic_tree(expression)
    return canonicalize(ast.unparse(tree))


def algebraic_hash(expression: str) -> str:
    return hashlib.sha256(
        algebraic_canonicalize(expression).encode("utf-8")).hexdigest()


def _strip_affine(node: ast.AST) -> tuple[ast.AST, int]:
    """Strip only strictly monotone affine wrappers; return base and direction."""
    orientation = 1
    while True:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            node = node.operand
            continue
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            orientation *= -1
            node = node.operand
            continue
        if isinstance(node, ast.BinOp):
            lv, rv = _number(node.left), _number(node.right)
            if isinstance(node.op, ast.Add):
                if lv is not None:
                    node = node.right
                    continue
                if rv is not None:
                    node = node.left
                    continue
            if isinstance(node.op, ast.Sub):
                if rv is not None:
                    node = node.left
                    continue
                if lv is not None:
                    orientation *= -1
                    node = node.right
                    continue
            if isinstance(node.op, ast.Mult):
                scalar, other = ((lv, node.right) if lv is not None
                                 else (rv, node.left))
                if scalar is not None and scalar != 0:
                    orientation *= 1 if scalar > 0 else -1
                    node = other
                    continue
            if isinstance(node.op, ast.Div) and rv is not None and rv != 0:
                orientation *= 1 if rv > 0 else -1
                node = node.left
                continue
        break
    return node, orientation


@dataclass(frozen=True)
class RankSemanticIdentity:
    canonical: str
    sha256: str
    orientation: int


def rank_semantic_identity(expression: str) -> RankSemanticIdentity:
    """Order-equivalence identity for rank-based evaluation.

    ``rank(x)``, ``rank(2*x+5)``, ``scale(rank(x))`` and ``2*x+5`` share an
    order key.  Negative monotone transforms retain the same key with
    ``orientation=-1``.  This layer is explicitly *not* algebraic equality.
    ``scale`` is stripped only as a positive cross-sectional rescaling wrapper.
    """
    tree = _normalise_algebraic_tree(expression)
    node, orientation = _strip_affine(tree.body)
    while (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id in {"rank", "scale"} and len(node.args) == 1
           and not node.keywords):
        node = node.args[0]
        node, sign = _strip_affine(node)
        orientation *= sign
    base = algebraic_canonicalize(ast.unparse(node))
    canonical = f"order({base})"
    return RankSemanticIdentity(
        canonical=canonical,
        sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        orientation=1 if orientation >= 0 else -1,
    )


def semantic_identity(expression: str) -> dict[str, str | int]:
    exact = canonicalize(expression)
    algebraic = algebraic_canonicalize(expression)
    rank_order = rank_semantic_identity(expression)
    return {
        "exact_canonical": exact,
        "exact_hash": hashlib.sha256(exact.encode("utf-8")).hexdigest(),
        "algebraic_canonical": algebraic,
        "algebraic_hash": hashlib.sha256(algebraic.encode("utf-8")).hexdigest(),
        "rank_semantic_canonical": rank_order.canonical,
        "rank_semantic_hash": rank_order.sha256,
        "rank_semantic_orientation": rank_order.orientation,
    }


__all__ = [
    "RankSemanticIdentity", "algebraic_canonicalize", "algebraic_hash",
    "canonical_hash", "canonicalize", "rank_semantic_identity",
    "semantic_identity",
]
