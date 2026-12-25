# -*- coding: utf-8 -*-
"""因子身份、去重变体与可比性标记（只读派生）。"""
from certalpha.pool_admission import (annotate, annotate_identity, comparability,
                                      factor_identity, normalize_universe)


def row(run_id: str, expr: str, **extra):
    rec = {"runId": run_id, "factor": {"expression": expr}}
    rec.update(extra)
    return rec


def test_identity_normalizes_whitespace_and_case():
    assert factor_identity("rank( close )") == factor_identity("RANK(close)")


def test_same_expression_grouped_and_best_variant_kept():
    rows = [row("r1", "rank(close)"), row("r2", "rank( close )"),
            row("r3", "rank(close)", metrics={"rankic": 0.01})]
    annotate_identity(rows)
    assert {r["duplicate_count"] for r in rows} == {3}
    by_id = {r["runId"]: r for r in rows}
    assert by_id["r3"]["variant_rank"] == 0
    assert by_id["r3"]["duplicate_of"] is None
    assert by_id["r1"]["duplicate_of"] == "r3"
    assert by_id["r1"]["is_duplicate"] is True


def test_distinct_expressions_are_not_grouped():
    rows = [row("a", "rank(close)"), row("b", "rank(volume)")]
    annotate_identity(rows)
    assert all(r["duplicate_count"] == 1 and r["variant_rank"] == 0 for r in rows)


def test_comparability_levels():
    assert comparability({})["level"] == "unknown"
    assert comparability({"data_universe": "hs300"})["level"] == "partial"
    full = {"data_universe": "hs300", "dateRange": {"start": "2024-01-02", "end": "2024-06-28"},
            "factor": {"label": {"horizon": 5}}}
    assert comparability(full)["level"] == "complete"


def test_universe_alias_normalized():
    assert normalize_universe("hs300_snapshot") == "hs300"
    assert normalize_universe("  zz1000 ") == "zz1000"
    assert normalize_universe("") == ""


def test_annotate_exposes_verdict_and_comparability():
    rec = {"execution_state": "succeeded", "kind": "run"}
    annotate(rec)
    assert rec["verdict_source"] == "derived_on_read"
    assert rec["comparability"] == "unknown"
    assert "universe" in rec["comparability_missing"]