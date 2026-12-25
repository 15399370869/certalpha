"""Shared factor identities and cross-sectional guards for research and paper trading."""
from __future__ import annotations

import ast
import hashlib
import json
import math

import numpy as np


def direction_of(factor):
    params = factor.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("因子参数必须是对象")
    signs = [obj["direction"] for obj in (factor, params) if obj.get("direction") is not None]
    if any(type(d) not in (int, float) or d not in (-1, 1) for d in signs) or len(set(signs)) > 1:
        raise ValueError("direction 必须是 ±1，且与参数方向一致")
    return int(signs[0]) if signs else 1


def validate_factors(factors, *, require_id=False, signed_weights=False):
    ids, formulas, weights = set(), set(), []
    for f in factors:
        if not isinstance(f, dict):
            raise TypeError("因子必须为对象")
        if require_id and ("factor_id" not in f or "expression" not in f):
            raise KeyError("缺少 factor_id 或 expression")
        if "factor_id" in f or "id" in f:
            fid = f.get("factor_id", f.get("id"))
            if not isinstance(fid, str) or not fid.strip() or fid.strip().casefold() in ids:
                raise ValueError("因子编号为空或重复")
            ids.add(fid.strip().casefold())
        expr = f.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("因子表达式不能为空")
        try:
            key = ast.dump(ast.parse(expr.strip(), mode="eval"))
        except SyntaxError as exc:
            raise ValueError("因子表达式语法错误") from exc
        if key in formulas:
            raise ValueError("组合中存在重复公式")
        formulas.add(key)
        direction_of(f)
        w = f.get("weight", 1.)
        if type(w) not in (int, float) or not math.isfinite(w) or (not signed_weights and w <= 0):
            raise ValueError("因子 weight 必须为正数且有限")
        weights.append(abs(w))
    if not weights or not math.isfinite(sum(weights)) or sum(weights) <= 0:
        raise ValueError("权重和必须为有限正数")


def definition_hash(factor):
    """Bind the signed formula and parameters independently of allocation weights."""
    body = [factor["expression"].strip(), direction_of(factor), factor.get("params", {})]
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


class FlatSignal(ValueError):
    pass


def require_spread(scores):
    valid = scores.dropna()
    if len(valid) and (not np.isfinite(valid).all() or valid.std(ddof=0) < 1e-10):
        raise FlatSignal("合成因子缺乏有效截面差异，无法选股")
