# -*- coding: utf-8 -*-
"""暴露报告与约束分配器（纯函数）。"""
import numpy as np
import pandas as pd
import pytest

from certalpha.factor_exposure import (constrained_solution, constrained_weights, exposure_report,
                                       make_panel_allocator)


def panel_piece():
    codes = [f"{i:06d}" for i in range(1, 7)]
    close = pd.Series([10, 11, 12, 13, 14, 15], index=codes, dtype=float)
    industry = pd.Series(["银行", "银行", "银行", "医药", "医药", "地产"], index=codes)
    total_mv = pd.Series([100, 200, 300, 400, 500, 600], index=codes, dtype=float)
    amount = pd.Series([1, 2, 3, 4, 5, 6], index=codes, dtype=float)
    member = pd.Series(True, index=codes)
    scores = pd.Series([6, 5, 4, 3, 2, 1], index=codes, dtype=float)
    return codes, close, industry, total_mv, amount, member, scores


def test_constrained_weights_respect_caps_and_sum():
    codes, _, industry, _, _, _, scores = panel_piece()
    bench = industry.value_counts(normalize=True)
    w = constrained_weights(scores, industry, bench, top_n=5, max_weight=0.3,
                            industry_deviation=0.2)
    assert len(w) == 5
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.3 + 1e-9


def test_exposure_report_tables():
    codes, close, industry, total_mv, amount, member, scores = panel_piece()
    out = exposure_report(close=close, industry=industry, total_mv=total_mv,
                          amount=amount, member=member, scores=scores, top_n=4,
                          max_weight=0.3, industry_deviation=0.2)
    assert out["n_names"] == 4
    assert out["concentration"]["max_weight"] == pytest.approx(0.25)
    assert out["concentration"]["effective_n"] == pytest.approx(4.0)
    total = sum(r["portfolio"] for r in out["industries"])
    assert total == pytest.approx(1.0, abs=1e-4)
    assert out["size"]["portfolio_pct"] is not None
    assert 0 <= out["size"]["portfolio_pct"] <= 1
    assert out["constrained"]["limits"]["max_weight"] == 0.3


def test_constrained_solution_moves_off_equal():
    codes = [f"A{i}" for i in range(5)] + [f"B{i}" for i in range(3)] + [f"C{i}" for i in range(2)]
    industry = pd.Series(["A"] * 5 + ["B"] * 3 + ["C"] * 2, index=codes)
    scores = pd.Series(range(10, 0, -1), index=codes, dtype=float)
    bench = pd.Series({"A": 0.3, "B": 0.4, "C": 0.3})
    w, info = constrained_solution(scores, industry, bench, top_n=10, max_weight=0.2,
                                   industry_deviation=0.05)
    assert info["feasible"] is True
    assert w.sum() == pytest.approx(1.0)
    assert w.groupby(industry).sum()["A"] <= 0.35 + 1e-4
    assert w.max() <= 0.2 + 1e-6


def test_allocator_rejects_infeasible_caps():
    codes = [f"{i:06d}" for i in range(1, 7)]
    industry = pd.Series(["银行"] * 3 + ["医药"] * 3, index=codes)
    scores = pd.Series([6, 5, 4, 1, 2, 3], index=codes, dtype=float)
    ind = pd.DataFrame([industry.values], index=pd.to_datetime(["2026-01-05"]), columns=codes)
    alloc = make_panel_allocator(ind, top_n=3, max_weight=0.05, industry_deviation=0.01)
    with pytest.raises(ValueError, match="不可行"):
        alloc(date=pd.Timestamp("2026-01-05"), scores=scores, previous={},
              eligible=frozenset(codes), initial=True)


def test_allocator_returns_full_weights():
    codes, _, industry, _, _, _, scores = panel_piece()
    dates = pd.to_datetime(["2026-01-05"])
    ind = pd.DataFrame([industry.values], index=dates, columns=codes)
    alloc = make_panel_allocator(ind, top_n=4, max_weight=0.3, industry_deviation=0.2)
    weights, audit = alloc(date=dates[0], scores=scores, previous={}, eligible=frozenset(codes),
                           initial=True)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert max(weights.values()) <= 0.3 + 1e-9
    assert audit["n_names"] == 4