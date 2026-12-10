# -*- coding: utf-8 -*-
"""公司行动诊断适配器：同日多笔分配的窄口径调和。"""
import pandas as pd
import pytest

from certalpha.corporate_action_quality import prepare_diagnostic_events


def mk(finyear=2025, disye=2, cash=0.1, perspt=None, pertran=None, rank=1, ex="2026-06-01"):
    return dict(code="002043", ex_date=pd.Timestamp(ex), Finyear=finyear, Disye=disye,
                Rank=rank, Perspt=perspt, Pertran=pertran,
                Atperdiv=cash, Btperdiv=cash)


def test_same_day_cash_from_different_years_is_allowed():
    out, quality = prepare_diagnostic_events(pd.DataFrame([mk(2025, 2, 0.132), mk(2026, 4, 0.180)]))
    assert len(out) == 2
    assert quality["same_day_cash_groups_merged"] == 1


def test_same_day_different_share_legs_rejected():
    with pytest.raises(ValueError, match="same-day distributions"):
        prepare_diagnostic_events(pd.DataFrame([mk(2025, 2, 0.132), mk(2026, 4, 0.180, perspt=0.5)]))


def test_conflicting_versions_rejected():
    with pytest.raises(ValueError, match="conflicting corporate action versions"):
        prepare_diagnostic_events(pd.DataFrame([mk(2025, 2, 0.132), mk(2025, 2, 0.180)]))


def test_single_row_untouched():
    out, quality = prepare_diagnostic_events(pd.DataFrame([mk()]))
    assert len(out) == 1
    assert quality["same_day_cash_groups_merged"] == 0


def test_pure_share_distribution_assumes_zero_cash():
    row = mk(cash=None)
    row["Pertran"] = 0.5
    out, quality = prepare_diagnostic_events(pd.DataFrame([row]))
    assert float(out.iloc[0]["Atperdiv"]) == 0.0
    assert quality["missing_cash_assumed_zero_share_only"] == 1


def test_missing_cash_without_share_legs_rejected():
    with pytest.raises(ValueError, match="unknown cash entitlement"):
        prepare_diagnostic_events(pd.DataFrame([mk(cash=None)]))