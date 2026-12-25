"""Bounded structural comparison for paper chat, independent of evaluation gates.

All identities refer to the common defined domain. Universe, data availability,
effective trading direction and predictive increment require separate evidence.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from typing import NamedTuple

from .factor_search.canonicalize import canonicalize, semantic_identity
from .formula_validation import _dependencies, _simplify, validate_formula
from .orchestrator import DSL_WINDOW_ARGS
from .rag_fields import formula_key


# Local controls from workspace_server.DEMO_FACTORS, mine_r24 core families
# and benchmark_routes. Do not import executable scripts or search trial results.
_CONTROLS = {
    "低波动": "rank(-ts_std(close/delay(close,1)-1,20))",
    "价格差分反转": "rank(-ts_delta(close,21))",
    "收益动量": "rank(close/delay(close,22)-1)",
    "收益反转": "rank(-(close/delay(close,21)-1))",
    "均线乖离": "rank(close/ts_mean(close,20)-1)",
    "相对成交量": "rank(volume/ts_mean(volume,20))",
    "相对成交额": "rank(amount/ts_mean(amount,20))",
    "量价相关": "rank(corr(close,volume,20))",
    "账面市值比": "rank(1/pb)",
    "低市净率": "rank(-pb)",
    "低市盈率": "rank(-pe_ttm)",
    "小市值": "rank(-total_mv)",
    "ROE": "rank(roe)",
}
_KINDS = (
    "exact",
    "algebraic",
    "same_order",
    "opposite_order",
    "window_only",
    "parameter_only",
    "distinct",
)


class _Keys(NamedTuple):
    exact: str
    algebraic: str
    rank: str
    direction: int
    windows: str
    parameters: str


def _patterns(order: str) -> tuple[str, str]:
    """Mask only registered lookbacks, then all numeric parameters."""
    tree = ast.parse(order, mode="eval")
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and call.func.id in DSL_WINDOW_ARGS:
            for i in DSL_WINDOW_ARGS[call.func.id][0]:
                call.args[i] = ast.Name(id="_window", ctx=ast.Load())
    windows = canonicalize(ast.unparse(tree))
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant):
            n.value = 0
    return windows, canonicalize(ast.unparse(tree))


class _IdentityTree(ast.NodeTransformer):
    """Keep powers opaque. Restore outer affine literals after n-ary sorting."""

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(
                func=ast.Name(id="_pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[]
            )
        if isinstance(node.op, (ast.Add, ast.Mult)):
            # canonicalize may sort 2+x+y with the scalar first. Its parsed
            # tree is (2+x)+y, hiding the affine wrapper from the rank key.
            a, b = node.left, node.right
            if isinstance(a, ast.Constant):
                node.left, node.right = b, a
            elif (
                isinstance(a, ast.BinOp)
                and type(a.op) is type(node.op)
                and isinstance(a.right, ast.Constant)
            ):
                a.right, node.right = b, a.right
        return node


def _positive_rank_root(order: str):
    """Strip a strict transform of one positive rank only at the scoring root."""
    root = ast.parse(order, mode="eval").body.args[0]

    def call(node, name):
        return isinstance(node, ast.Call) and node.func.id == name

    if call(root, "_pow"):
        x, power = root.args
        if call(x, "rank") and isinstance(power, ast.Constant) and power.value > 0:
            return x
    if isinstance(root, ast.BinOp) and isinstance(root.op, ast.Mult):
        for x, y in ((root.left, root.right), (root.right, root.left)):
            # sign(rank(y)) is one for valid ranks. A different y could mask
            # names with missing data, so require exactly the same input.
            other = y.args[0] if call(y, "sign") else y
            if call(x, "rank") and ast.dump(x) == ast.dump(other):
                return x
    return None


@lru_cache(maxsize=128)
def _identity(expr: str) -> _Keys:
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 512:
        raise ValueError("表达式过大，未完成静态比较")
    # Internal identity only. Never execute this representation.
    # Preserve the distinction between (-rank(x))**2 and -(rank(x)**2)
    # before canonical strings are round-tripped through the parser.
    if any(isinstance(n, ast.Pow) for n in ast.walk(tree)):
        expr = ast.unparse(_IdentityTree().visit(tree))
    exact = canonicalize(expr)
    # Normalize the return rewrite (x-y)/y == x/y-1 on the defined domain.
    ordered = ast.parse(formula_key(expr) or exact, mode="eval")
    identity = semantic_identity(ast.unparse(_IdentityTree().visit(ordered)))
    base = _positive_rank_root(identity["rank_semantic_canonical"])
    rank = semantic_identity(ast.unparse(base)) if base is not None else identity
    direction = identity["rank_semantic_orientation"]
    if base is not None:
        direction *= rank["rank_semantic_orientation"]
    return _Keys(
        exact,
        identity["algebraic_hash"],
        rank["rank_semantic_hash"],
        direction,
        *_patterns(rank["rank_semantic_canonical"]),
    )


def _relation(a: _Keys, b: _Keys):
    if a.exact == b.exact:
        return "exact"
    if a.algebraic == b.algebraic:
        return "algebraic"
    if a.rank == b.rank:
        return "same_order" if a.direction == b.direction else "opposite_order"
    if a.direction == b.direction:
        if a.windows == b.windows:
            return "window_only"
        if a.parameters == b.parameters:
            return "parameter_only"
    return "distinct"


def _best(identity, controls, *, classic=False):
    # Name momentum/reversal by direction even when the opposite baseline has
    # the exact same lookback. For explicit references preserve that match.
    def priority(kind):
        return kind == "distinct", classic and kind == "opposite_order", _KINDS.index(kind)

    best, name = "distinct", ""
    for label, expr in controls.items():
        kind = _relation(identity, _identity(expr))
        if priority(kind) < priority(best):
            best, name = kind, label
    return best, name


def _redundancy(expr: str, fields: list[str]) -> list[str]:
    tree = ast.parse(expr, mode="eval")
    notes = []
    cancelled = sorted(set(fields) - set(_dependencies(_simplify(tree.body))))
    if cancelled:
        notes.append("化简后无贡献字段 " + ", ".join(cancelled))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            arg = node.args[0]
            if (
                node.func.id in {"rank", "abs", "sign"}
                and isinstance(arg, ast.Call)
                and arg.func.id == node.func.id
            ):
                notes.append("重复套用 " + node.func.id)
            if node.func.id in {"ts_mean", "ts_sum", "ts_min", "ts_max", "wma"} and _simplify(
                node.args[1]
            ) == ("const", 1):
                notes.append("单日窗口重复输入 " + node.func.id)
        elif isinstance(node, ast.BinOp):
            left = getattr(node.left, "value", None)
            right = getattr(node.right, "value", None)
            if (
                (isinstance(node.op, ast.Add) and left == 0)
                or (isinstance(node.op, (ast.Add, ast.Sub)) and right == 0)
                or (isinstance(node.op, ast.Mult) and 1 in (left, right))
                or (isinstance(node.op, (ast.Div, ast.Pow)) and right == 1)
            ):
                notes.append("包含加减零、乘除一或一次幂等中性运算")
            if isinstance(node.op, ast.Add) and ast.dump(node.left) == ast.dump(node.right):
                notes.append("重复相加同一项，相当于改变权重")
        elif (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.UnaryOp)
            and isinstance(node.operand.op, ast.USub)
        ):
            notes.append("双重负号抵消")
    return list(dict.fromkeys(notes))


def compare_formula(expression: str, references: dict[str, str]) -> dict:
    """Compare to supplied references and separately identify local controls.

    A distinct result only means no supported rewrite matched those references.
    """
    if not isinstance(references, dict) or len(references) > 64:
        raise ValueError("本轮静态比较最多支持 64 条对照")
    try:
        candidate = validate_formula(expression)
        expr = candidate["expression"]
        refs = {k: validate_formula(v)["expression"] for k, v in references.items()}
        identity = _identity(expr)
        kind, match = _best(identity, refs)
        relation, classic = _best(identity, _CONTROLS, classic=True)
        if relation == "opposite_order":
            classic += "（反向）"
        return dict(
            kind=kind, match=match, classic=classic, redundancy=_redundancy(expr, candidate["fields"])
        )
    except (RecursionError, ArithmeticError, TypeError, SyntaxError) as exc:
        raise ValueError("表达式无法可靠地进行静态比较") from exc
