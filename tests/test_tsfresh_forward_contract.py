from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from certalpha.tsfresh_forward_contract import (
    ForwardContractError, paired_acceptance, validate_calendar, verify_contract,
)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "certalpha_runs/tsfresh_stability_search_20261023/v1"
METHOD = ROOT / "profiles/pku_certalpha/tsfresh_forward_method_addendum_v1.json"


@pytest.mark.history
def test_frozen_forward_contract_binding():
    contract = verify_contract(RUN / "prospective_forward_contract.json", model_dir=RUN)
    method = json.loads(METHOD.read_text(encoding="utf-8"))
    assert method["parent_contract_sha256"] == contract["contract_sha256"]


def test_forward_calendar_rejects_immature_and_nonfirst_dates():
    dates = [date(2026, 10, 26) + timedelta(days=i) for i in range(126)]
    calendar = [date(2026, 10, 26) + timedelta(days=i) for i in range(131)]
    with pytest.raises(ForwardContractError, match="start has not occurred"):
        validate_calendar(dates, dates, verified_trading_calendar=calendar,
                          verified_eligible_dates=dates,
                          today=date(2026, 10, 24))
    with pytest.raises(ForwardContractError, match="first verified"):
        validate_calendar(calendar[1:127], calendar[1:127],
                          verified_trading_calendar=calendar,
                          verified_eligible_dates=calendar[1:127],
                          today=date(2027, 6, 1))
    with pytest.raises(ForwardContractError, match=r"complete t\+5"):
        validate_calendar(dates, dates[:-1], verified_trading_calendar=calendar,
                          verified_eligible_dates=dates,
                          today=date(2027, 6, 1))


def test_paired_acceptance_uses_all_five_checks_and_rejects_missing():
    method = json.loads(METHOD.read_text(encoding="utf-8"))
    baseline = np.full(126, 0.02)
    candidate = np.full(126, 0.05)
    result = paired_acceptance(baseline, candidate, method=method)
    assert result["status"] == "PASS"
    assert all(result["checks"].values())
    bad = candidate.copy()
    bad[50] = np.nan
    with pytest.raises(ForwardContractError, match="cannot be dropped"):
        paired_acceptance(baseline, bad, method=method)
    assert paired_acceptance(candidate, baseline, method=method)["status"] == "FAIL"
