"""Reproducible offline extraction from a pinned open-access paper. No execution of raw PDF text."""
import ast
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd

from .orchestrator import compile_expression

PROFILE = Path(__file__).resolve().parents[1]/"profiles/free_research/alpha101.json"
PDF = "https://arxiv.org/pdf/1601.00991v3"
PDF_SHA = "1f9c21afe32dcb3ee77b31548acdaea00451fbfa1c0ee10c907867bcc736fce9"
# v3 announced 18 March. Use the next full day, never v1's earlier timestamp.
AVAILABLE = "2016-03-19T00:00:00+00:00"
FIELDS = {"open", "high", "low", "close", "volume"}
OPS = {"correlation":"corr", "delta":"ts_delta", "stddev":"ts_std", "sum":"ts_sum",
       **{k:k for k in ("delay","ts_min","ts_max","abs","sign","rank")}}
# Topic tags are editorial hints, not verified replications.
TAGS = {"reversal":(12,53), "trend":(101,37), "volume":(6,3,12), "low_vol":(40,22)}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def translate(text):
    if len(text)>900 or not re.fullmatch(r"[a-zA-Z0-9_.,()+*/ \-]+", text):
        raise ValueError("语法或条件运算待核")
    tree = ast.parse(text,mode="eval")
    fields = set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            if not isinstance(node.func,ast.Name) or node.func.id not in OPS or node.keywords:
                raise ValueError("算子待核")
            node.func.id = OPS[node.func.id]
        elif isinstance(node,ast.Name):
            if node.id in FIELDS:
                fields.add(node.id)
            elif node.id not in OPS.values():
                raise ValueError("字段或单位待核")
        elif not isinstance(node,(ast.Expression,ast.Load,ast.Constant,ast.BinOp,ast.UnaryOp,
                                  ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,ast.UAdd)):
            raise ValueError("表达式结构待核")
    if not fields:
        raise ValueError("缺少行情字段")
    expr=ast.unparse(tree)
    # The standard DSL performs the final window, arity, and syntax checks.
    compile_expression(SimpleNamespace(expression=expr),pd.DataFrame())
    return expr,sorted(fields)


def extract(raw, *, extended=False):
    if sha(raw)!=PDF_SHA:
        raise ValueError("论文版本校验失败")
    import pymupdf
    rows=[]
    with pymupdf.open(stream=raw,filetype="pdf") as doc:
        if "101 Formulaic Alphas" not in doc[0].get_text():
            raise ValueError("论文题名不一致")
        for page in doc:
            text=page.get_text()
            parts=re.split(r"Alpha\s*#(\d+):",text)
            for n,block in zip(parts[1::2],parts[2::2]):
                if n=="101":
                    block=block.strip().splitlines()[0]
                block=" ".join(block.split())
                row=dict(number=int(n),page=page.number+1,source_hash=sha(block.encode()))
                try:
                    expr,fields=translate(block)
                    row.update(expression=expr,fields=fields)
                except (SyntaxError,ValueError,TypeError) as exc:
                    msg=str(exc)
                    row.update(reason=msg if msg.endswith("待核") else "窗口或语法待核")
                    if extended:
                        from .paper_runtime import normalize
                        try:
                            expr,fields=normalize(block)
                            row.pop("reason")
                            row.update(expression=expr,fields=fields,engine="paper")
                        except (SyntaxError,ValueError,TypeError) as issue:
                            reason=str(issue)
                            if reason.startswith(("行业","负数","成交","复合","窗口","缺少","算子")):
                                row.update(reason=reason)
                rows.append(row)
    if [r["number"] for r in rows]!=list(range(1,102)):
        raise ValueError("论文公式编号不完整")
    return dict(title="101 Formulaic Alphas",version="1601.00991v3",url=PDF,
                available_at=AVAILABLE,sha256=PDF_SHA,rows=rows)


def paper(*,extended=False):
    path=PROFILE.with_name("alpha101_research.json") if extended else PROFILE
    raw=path.read_bytes().replace(b"\r\n", b"\n")
    if sha(raw)!=(EXTENDED_SHA if extended else PROFILE_SHA):
        raise ValueError("公式索引指纹不一致")
    return json.loads(raw)


EXTENDED_SHA = "3b508e4105e68fe469e4897165a03723a48f9a9b934564d7a66b7cea2bbb4153"
PROFILE_SHA = "8e384824cba4e99d2942ee43ccc3703b6ce2e1df7280c944604a60f509720122"
