"""Importable adversarial factor functions for isolated lookahead-v2 tests."""
from __future__ import annotations


def _close(panel):
    if getattr(panel.columns, "nlevels", 1) > 1:
        return panel.xs("close", axis=1, level="field")
    return panel


def clean(panel):
    close = _close(panel)
    return close / close.shift(2) - 1.0


def tiny_leak(panel):
    close = _close(panel)
    lead = close.shift(-1)
    return close + 1e-8 * lead.where(lead.notna(), close)


def sparse_rows(panel):
    return _close(panel).iloc[::2]


def missing_column(panel):
    return _close(panel).iloc[:, :-1]


def reordered_columns(panel):
    return _close(panel).iloc[:, ::-1]
