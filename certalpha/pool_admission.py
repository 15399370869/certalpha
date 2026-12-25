# -*- coding: utf-8 -*-
"""因子入池判定（只读派生）。

目标：预筛通过（prescreen_passed）或严格确认通过（confirm_passed）的记录，
无需人工搬运即可被多因子池识别。判定规则与 status_model 保持一致：

- 已落库的 ``research_verdict`` 视为权威判定（人工/流水线的明确结论），直接沿用；
- 未落库时按 ``derive_research_verdict`` 的同一状态机在读取侧派生；
- ``admissible`` = 有效判定属于 (prescreen_passed, confirm_passed)。

本模块不写 history、不改原判定；调用方只把结果附加到返回体。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime

from .status_model import derive_research_verdict

ADMISSIBLE_VERDICTS = ("prescreen_passed", "confirm_passed")
_VERDICT_INPUTS = ("kind", "status", "execution_state", "error_class", "evaluated")


def verdict_view(rec: dict) -> dict:
    """返回 {effective, zh, source, admissible}。"""
    rec = rec or {}
    stored = str(rec.get("research_verdict") or "")
    if stored:
        return {
            "effective": stored,
            "zh": str(rec.get("research_verdict_zh") or ""),
            "source": "stored",
            "admissible": stored in ADMISSIBLE_VERDICTS,
        }
    derived = derive_research_verdict({k: rec.get(k) for k in _VERDICT_INPUTS})
    verdict = str(derived["verdict"])
    return {
        "effective": verdict,
        "zh": str(derived.get("zh") or verdict),
        "source": "derived_on_read",
        "admissible": verdict in ADMISSIBLE_VERDICTS,
    }


def annotate(rec: dict) -> dict:
    """把判定视图附加到记录上（原地修改并返回，字段均为只读派生）。"""
    view = verdict_view(rec)
    rec["research_verdict_effective"] = view["effective"]
    if view["zh"]:
        rec["research_verdict_zh_effective"] = view["zh"]
    rec["verdict_source"] = view["source"]
    rec["multifactor_admissible"] = (view["admissible"]
                                      and rec.get("multifactor_admissible", True) is True
                                      and rec.get("direction_check") != "conflict")
    factor = rec.get("factor") or {}
    if factor.get("expression"):
        from .multifactor_contract import definition_hash
        try:
            rec["definition_sha256"] = definition_hash(factor)
        except (TypeError, ValueError):
            rec["multifactor_admissible"] = False
    rec["universe_norm"] = normalize_universe(rec.get("data_universe"))
    comp = comparability(rec)
    rec["comparability"] = comp["level"]
    rec["comparability_missing"] = comp["missing"]
    return rec


_UNIVERSE_ALIASES = {
    "hs300": "hs300", "hs300snapshot": "hs300", "沪深300": "hs300",
    "zz1000": "zz1000", "zz1000snapshot": "zz1000", "中证1000": "zz1000",
    "a500": "a500", "a500snapshot": "a500", "中证a500": "a500",
    "all": "all", "全市场": "all",
}


def normalize_universe(value: object) -> str:
    """股票池名称归一（只做名称映射，不推断未知来源）。"""
    raw = str(value or "").strip().lower().replace("-", "").replace(" ", "")
    if not raw:
        return ""
    for suffix in ("_snapshot", "_pit", "_static", "snapshot"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    return _UNIVERSE_ALIASES.get(raw, raw)


def normalize_expression(expression: object) -> str:
    return re.sub(r"\s+", "", str(expression or "")).lower()


def factor_identity(expression: object) -> str:
    norm = normalize_expression(expression)
    if not norm:
        return ""
    return "fid_" + hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def comparability(rec: dict) -> dict:
    """三级可比性：complete 全部已知；partial 部分已知；unknown 关键口径缺失。"""
    missing: list[str] = []
    if not normalize_universe((rec or {}).get("data_universe")):
        missing.append("universe")
    window = (rec or {}).get("dateRange") or {}
    has_window = False
    if isinstance(window, dict):
        has_window = bool(window.get("start") and window.get("end"))
    elif window:
        has_window = True
    if not has_window:
        missing.append("sample_period")
    label = ((rec or {}).get("factor") or {}).get("label") or {}
    if not (isinstance(label, dict) and label.get("horizon")):
        missing.append("horizon")
    if not missing:
        level = "complete"
    elif len(missing) == 3:
        level = "unknown"
    else:
        level = "partial"
    return {"level": level, "missing": missing}


def _epoch(value: object) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def annotate_identity(rows: list[dict]) -> list[dict]:
    """表达式身份与重复变体（只读派生，不删除任何历史记录）。

    - factor_identity：规范化表达式哈希，完全相同才算同一身份；
    - duplicate_count / variant_rank / duplicate_of：同身份内的保留顺序；
    - 组内优先保留有指标、覆盖率高、时间新的记录，其余标为变体。
    """
    groups: dict[str, list[dict]] = {}
    for rec in rows or []:
        ident = factor_identity((rec.get("factor") or {}).get("expression"))
        rec["factor_identity"] = ident
        if ident:
            groups.setdefault(ident, []).append(rec)
    for ident, group in groups.items():
        def _rank_key(rec: dict) -> tuple:
            metrics = rec.get("metrics") or {}
            has_metrics = 0 if (metrics.get("rankic") is not None
                                or metrics.get("icir") is not None) else 1
            coverage = metrics.get("coverage")
            cov = -(coverage if isinstance(coverage, (int, float)) else -1.0)
            return (has_metrics, cov, -_epoch(rec.get("startedAt")))
        group.sort(key=_rank_key)
        best = group[0].get("runId") or ""
        for rank, rec in enumerate(group):
            rec["duplicate_count"] = len(group)
            rec["variant_rank"] = rank
            rec["is_duplicate"] = rank > 0
            rec["duplicate_of"] = None if rank == 0 else best
    for rec in rows or []:
        rec.setdefault("duplicate_count", 1)
        rec.setdefault("variant_rank", 0)
        rec.setdefault("is_duplicate", False)
        rec.setdefault("duplicate_of", None)
    return rows or []
