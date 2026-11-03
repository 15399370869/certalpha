"""As-of targets and explicit incompleteness for non-executable diagnostics.

These helpers never infer eligibility from a forward label.  They describe
targets, not fills; missing selected labels invalidate the whole return path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCOPE = "historical_descriptive_only_not_execution_evidence"
BOUNDARY = "历史描述性诊断；非成交账本，不支持可交易收益、正式夏普或回撤结论。"


def asof_target(scores: pd.Series, top_n: int, *, minimum_extra: int = 10) -> list:
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    if scores.index.has_duplicates:
        raise ValueError("duplicate security identifiers in diagnostic scores")
    finite = scores[np.isfinite(scores)]
    if len(finite) < top_n + minimum_extra:
        return []
    # Stable tie-break independent of input column order and any future value.
    ordered = sorted(finite.index, key=lambda code: str(code))
    return finite.loc[ordered].sort_values(ascending=False, kind="stable").iloc[:top_n].index.tolist()


def target_record(day, selected: list, returns: pd.Series) -> dict:
    labels = returns.reindex(selected)
    missing = labels.index[~np.isfinite(labels)].tolist()
    return {
        "signal_date": str(pd.Timestamp(day).date()),
        "target_weights": {str(code): 1.0 / len(selected) for code in selected},
        "unavailable_return_codes": [str(code) for code in missing],
        "valuation_status": "LABEL_MISSING_OR_NONFINITE" if missing else "LABEL_AVAILABLE",
        "missing_reason": ("标签不可计算；不能据此推断停牌/退市或递补股票" if missing else None),
    }


def diagnostic_metadata(records: list[dict]) -> dict:
    incomplete = sum(bool(row["unavailable_return_codes"]) for row in records)
    return {
        "evidence_scope": SCOPE,
        "claim_boundary": BOUNDARY,
        "eligible_for_formal_returns": False,
        "selection_rule": "finite_asof_score_only; no future-label filtering or replacement",
        "missing_return_policy": "invalidate_entire_return_path; no zero fill, dropping or renormalization",
        "status": "INCOMPLETE_SELECTED_RETURNS" if incomplete else "DESCRIPTIVE_ONLY",
        "unresolved_periods": incomplete,
        "target_history": records,
    }
