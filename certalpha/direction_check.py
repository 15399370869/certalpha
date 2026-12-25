"""假设-公式方向检查(方案 §3.3「加入假设-公式方向检查」——可信审计闭环升级 2026-10-15)。

纯规则、零 LLM。三个信息源做一致性比对:
1) 文本声明(机制/假设)→ 动量 vs 反转;
2) 公式结构 → 过去收益项(ts_delta / x/delay(x,1)-1)的净符号 → 动量型/反转型;
3) expected_sign 声明方向(与 hypothesis_evidence_gate._VALID_SIGN 同枚举)。

判定:
- conflict     = 规则可判且不一致 → 必须修订/明确反向使用(阻止正式晋级);
- needs_human  = 语义无法由规则判定 → 待人工确认(不许模型自签通过, 也不自动拦截);
- pass         = 各信息源一致。
"""
from __future__ import annotations

import ast as _ast

_REVERSAL_KW = ("反转", "超跌", "均值回复", "均值回归", "过度反应", "reversal",
                "mean reversion", "overreaction", "超买")
_MOMENTUM_KW = ("动量", "趋势延续", "延续", "追涨", "momentum", "continuation")
_INVERSION_KW = ("做空", "对冲", "反向使用", "反用", "反向构建", "inverse use", "short")
_VALID_SIGN_POS = {"positive", "1", "+1", 1}
_VALID_SIGN_NEG = {"negative", "-1", -1}


def _declared_family(text: str) -> str | None:
    t = (text or "").lower()
    rev = any(k in t for k in _REVERSAL_KW)
    mom = any(k in t for k in _MOMENTUM_KW)
    if rev and mom:
        return "ambiguous"
    if rev:
        return "reversal"
    if mom:
        return "momentum"
    return None


def _is_neg_literal(node: _ast.AST) -> bool:
    if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
        return node.value < 0
    if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
        inner = node.operand
        return (isinstance(inner, _ast.Constant)
                and isinstance(inner.value, (int, float)) and inner.value > 0)
    return False


def _return_terms(expression: str) -> list[int]:
    """只识别可保守证明方向的价格收益结构；其他结构返回待人工确认。

    支持 rank、正负号、非零数值常数乘法，以及可识别收益项之间的加减。
    一般乘除、非线性变换和非价格字段无法证明单调方向，不向内猜测。
    """
    tree = _ast.parse(expression, mode="eval")

    def positive_integer(node):
        return (isinstance(node, _ast.Constant) and isinstance(node.value, int)
                and not isinstance(node.value, bool) and node.value > 0)

    def numeric(node):
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
            v = numeric(node.operand)
            return -v if v is not None else None
        return None

    def price(node):
        return isinstance(node, _ast.Name) and node.id == "close"

    def walk(node, sign):
        if isinstance(node, _ast.UnaryOp):
            if isinstance(node.op, _ast.USub):
                return walk(node.operand, -sign)
            if isinstance(node.op, _ast.UAdd):
                return walk(node.operand, sign)
            return None
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name):
            if node.func.id == "rank" and len(node.args) == 1 and not node.keywords:
                return walk(node.args[0], sign)
            if (node.func.id == "ts_delta" and len(node.args) == 2 and not node.keywords
                    and price(node.args[0]) and positive_integer(node.args[1])):
                return [sign]
            return None
        if isinstance(node, _ast.BinOp):
            if isinstance(node.op, _ast.Mult):
                left, right = numeric(node.left), numeric(node.right)
                if left is not None and left != 0:
                    return walk(node.right, sign if left > 0 else -sign)
                if right is not None and right != 0:
                    return walk(node.left, sign if right > 0 else -sign)
                return None
            if isinstance(node.op, _ast.Sub):
                div = node.left
                if (numeric(node.right) == 1 and isinstance(div, _ast.BinOp)
                        and isinstance(div.op, _ast.Div) and price(div.left)
                        and isinstance(div.right, _ast.Call)
                        and isinstance(div.right.func, _ast.Name)
                        and div.right.func.id in ("delay", "ts_delay")
                        and len(div.right.args) == 2 and not div.right.keywords
                        and price(div.right.args[0]) and positive_integer(div.right.args[1])):
                    return [sign]
            if isinstance(node.op, (_ast.Add, _ast.Sub)):
                left = walk(node.left, sign)
                right = walk(node.right, -sign if isinstance(node.op, _ast.Sub) else sign)
                if left is not None and right is not None:
                    return left + right
            return None
        return None

    return walk(tree.body, 1) or []


def _expr_family(terms: list[int]) -> str | None:
    if not terms:
        return None
    if all(s > 0 for s in terms):
        return "momentum"
    if all(s < 0 for s in terms):
        return "reversal"
    return "mixed"


def _norm_sign(raw) -> int | None:
    if raw is None or raw == "":
        return None
    if raw in _VALID_SIGN_POS or str(raw).strip() in _VALID_SIGN_POS:
        return 1
    if raw in _VALID_SIGN_NEG or str(raw).strip() in _VALID_SIGN_NEG:
        return -1
    return -2  # 非法枚举


def check_direction(expression: str, mechanism: str = "", hypothesis: str = "",
                    expected_sign=None, family: str = "") -> dict:
    """返回 {verdict, reasons, detected}。verdict ∈ pass|conflict|needs_human。"""
    reasons: list[str] = []
    text = " ".join(x for x in (mechanism or "", hypothesis or "", family or "") if x)
    declared = _declared_family(text)
    try:
        terms = _return_terms(expression or "")
        expr_f = _expr_family(terms)
    except SyntaxError:
        return {"verdict": "needs_human",
                "reasons": ["表达式语法错误, 方向检查未执行(交由静态检查处理)"],
                "detected": {"declared_family": declared, "expr_family": None,
                             "return_terms": [], "expected_sign_norm": None}}
    sign = _norm_sign(expected_sign)
    inversion_words = any(k in text.lower() for k in _INVERSION_KW)
    detected = {"declared_family": declared, "expr_family": expr_f,
                "return_terms": terms, "expected_sign_norm": sign,
                "inversion_words": inversion_words}

    # 规则 1: 文本声明 × 公式结构 —— 唯一构成硬冲突的规则(§3.3 验收用例 1)
    if declared in ("reversal", "momentum") and expr_f in ("reversal", "momentum") \
            and declared != expr_f:
        reasons.append(
            f"声明机制为「{declared}」, 但公式结构为「{expr_f}」型"
            f"(过去收益项净符号 {terms})——假设与公式方向冲突")
        return {"verdict": "conflict", "reasons": reasons, "detected": detected}
    if declared == "ambiguous":
        reasons.append("机制文本同时含动量与反转表述, 语义冲突须人工澄清")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}
    if expr_f == "mixed":
        reasons.append("公式内过去收益项净符号不一致(正负混合), 用途须人工说明")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}

    # 规则 2: expected_sign 枚举
    if sign == -2:
        reasons.append(f"expected_sign 非法枚举: {expected_sign!r}")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}

    # 规则 3: 方向声明为负但未标注反向使用语 → 须人工确认(不自签通过)
    if sign == -1 and not inversion_words:
        reasons.append("expected_sign 为负但机制文本未标注做空/对冲/反向使用, 用途须人工确认")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}

    # 信息不足(如基本面/量价背离类无过去收益结构) → 待人工确认
    if declared is None and expr_f is None:
        reasons.append("机制文本与公式结构均无动量/反转信息, 方向无法由规则判定")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}
    if declared is None or expr_f is None:
        missing = "公式结构" if expr_f is None else "机制文本"
        reasons.append(f"{missing}缺少方向信息, 单侧不足以判定")
        return {"verdict": "needs_human", "reasons": reasons, "detected": detected}

    reasons.append(f"声明与公式方向一致({declared})")
    return {"verdict": "pass", "reasons": reasons, "detected": detected}
