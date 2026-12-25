"""Exact, same-chunk finance field lookup. Values are source mentions only."""
from collections import defaultdict
import ast
import math
import re

_ALIASES = {
    "股票池": "股票池", "指标": "指标", "公式": "公式", "因子表达式": "公式",
    "作者": "作者", "机构": "机构", "标题": "标题", "原始文献": "标题",
    "日期": "日期", "发表日期": "日期", "区间": "区间", "样本区间": "区间",
    "成本": "成本", "交易成本": "成本", "实验编号": "实验编号", "因子": "因子",
    "中性化": "中性化", "持有期": "持有期", "文献编号": "文献编号",
    "RankIC": "rankic", "ICIR": "icir", "换手率": "换手率",
    "等价公式": "等价公式",
}
_NAMES = "|".join(sorted(_ALIASES, key=len, reverse=True))
_CLAUSE = re.compile(rf'({_NAMES})\s*[:：]\s*(?:"([^"]+)"|“([^”]+)”|([^\s；;]+))')
_FIELD = re.compile(rf"(?:^|[；;|，,])\s*[-*#\s]*({_NAMES})[* ]*[:：]\s*([^；;|，]+)")
_METRIC = re.compile(r"(?<![a-z0-9_])(Rank\s*IC|ICIR|IC|Sharpe|DSR|换手率|最大回撤)(?![a-z0-9_])", re.I)
_POOL = re.compile(r"(?:沪深\s*300|中证\s*(?:500|1000|2000)|上证\s*50)(?!\d)")
_VALUE = re.compile(r"(?<![a-z0-9_])(Rank\s*IC|ICIR|换手率)\s*[:：=]\s*"
                    r"([+−-]?\d+(?:\.\d+)?(?:[%％]|bp)?)(?![.\d%％a-z])", re.I)


def _normal(value):
    return re.sub(r"\s+", "", value).casefold().replace("−", "-").replace("％", "%")


def formula_key(value):
    """Conservative structural search, never execute or change historical identities."""
    from .factor_search.canonicalize import canonicalize
    if len(value) > 512:
        return None
    try:
        tree = ast.parse(value.strip(" \t" + chr(96)), mode="eval")
        nodes = list(ast.walk(tree))
        if len(nodes) > 100 or not any(isinstance(n, ast.Name) for n in nodes):
            return None
        if any(isinstance(n, ast.Call) and n.keywords for n in nodes):
            return None
        if any(isinstance(n, ast.Constant) and (type(n.value) not in (int, float)
               or not math.isfinite(n.value)) for n in nodes):
            return None
        # Match (x-y)/y and x/y-1 only for structurally identical denominators.
        for node in ast.walk(tree):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                    and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Sub)
                    and ast.dump(node.left.right) == ast.dump(node.right)):
                node.left = ast.BinOp(node.left.left, ast.Div(), node.right)
                node.op, node.right = ast.Sub(), ast.Constant(1)
        return canonicalize(ast.unparse(tree))
    except (SyntaxError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        return None


def parse_fields(query):
    """Require a complete sequence of explicit key:value clauses. Do not discard qualifiers."""
    text = query.strip()
    filters = []
    while text:
        match = _CLAUSE.match(text)
        if not match:
            return None
        key, *values = match.groups()
        raw = next(v for v in values if v)
        value = formula_key(raw) if key == "等价公式" else _normal(raw)
        if key == "等价公式" and value is None:
            return [("等价公式", "")]
        if not value:
            return None
        filters.append((_ALIASES[key], value))
        text = text[match.end():].lstrip(" ;；\t\n")
    return filters or None


def _fields(line):
    for key, value in _FIELD.findall(line):
        if _ALIASES[key] == "公式":
            canonical = formula_key(value)
            if canonical:
                yield "等价公式", canonical
        if key == "等价公式":
            continue
        if _ALIASES[key] not in ("rankic", "icir", "换手率"):
            yield _ALIASES[key], _normal(value.strip(" *\t"))
    for metric, value in _VALUE.findall(line):
        yield _normal(metric), _normal(value)
    for metric in _METRIC.findall(line):
        yield "指标", _normal(metric)
    for pool in _POOL.findall(line):
        yield "股票池", _normal(pool)


class FieldIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.by_value = defaultdict(dict)
        for i, chunk in enumerate(chunks):
            offset = chunk.char_start
            for line in chunk.text.splitlines(keepends=True):
                start = offset + len(line) - len(line.lstrip())
                offset += len(line)
                for key in _fields(line.strip()):
                    self.by_value[key].setdefault(i, (start, line.strip()))

    def find(self, filters, budget):
        """Return exact lines and decoded-text offsets from the same versioned chunk."""
        matches = [self.by_value.get(key, {}) for key in filters]
        for i in sorted(set.intersection(*(set(m) for m in matches))):
            chunk = self.chunks[i]
            evidence = sorted({m[i] for m in matches})
            if sum(len(line) + 1 for _, line in evidence) - 1 > budget:
                continue
            fragments = [dict(text=line, char_start=start, char_end=start+len(line),
                              heading=chunk.heading) for start, line in evidence]
            yield chunk, fragments
