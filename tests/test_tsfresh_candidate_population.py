from __future__ import annotations

from pathlib import Path

import pytest

from scripts.audit_tsfresh_candidate_population import audit


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.history
def test_frozen_ga_population_reconciles_failures_and_duplicates():
    rows, report = audit(ROOT / "certalpha_runs/tsfresh_stability_search_20261023/v1")
    assert len(rows) == 1719
    assert report["evaluated_attempt_count"] == 672
    assert report["engineering_rejection_count"] == 1047
    assert report["distinct_evaluated_ast_count"] == 646
    assert report["registration_chronology"]["registered_before_training_completion"] is False
    assert len({row["attempt_id"] for row in rows}) == len(rows)
    assert report["statistical_inputs"]["per_candidate_aligned_net_return_series"] is False
