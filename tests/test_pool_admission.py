# -*- coding: utf-8 -*-
"""因子入池判定：预筛/确认通过的记录必须能被多因子池识别。"""
from __future__ import annotations

from certalpha.pool_admission import annotate, verdict_view


def test_derived_prescreen_pass_is_admissible():
    rec = {"kind": "prescreen", "status": "success",
           "execution_state": "succeeded", "evaluated": True}
    view = verdict_view(rec)
    assert view["effective"] == "prescreen_passed"
    assert view["source"] == "derived_on_read"
    assert view["admissible"] is True


def test_derived_confirm_pass_is_admissible():
    rec = {"kind": "confirm", "status": "success",
           "execution_state": "succeeded", "evaluated": True}
    view = verdict_view(rec)
    assert view["effective"] == "confirm_passed"
    assert view["admissible"] is True


def test_execution_failure_never_admissible():
    rec = {"kind": "prescreen", "status": "failed",
           "execution_state": "data_error", "evaluated": False}
    view = verdict_view(rec)
    assert view["effective"] == "not_evaluated"
    assert view["admissible"] is False


def test_duplicate_is_not_admissible():
    rec = {"kind": "prescreen", "status": "duplicate",
           "execution_state": "succeeded", "evaluated": True}
    assert verdict_view(rec)["admissible"] is False


def test_stored_rejection_stays_authoritative():
    """已落库的人工/流水线结论优先，不因 status=success 被改判入池。"""
    rec = {"kind": "prescreen", "status": "success",
           "execution_state": "succeeded", "evaluated": True,
           "research_verdict": "prescreen_rejected"}
    view = verdict_view(rec)
    assert view["source"] == "stored"
    assert view["effective"] == "prescreen_rejected"
    assert view["admissible"] is False


def test_annotate_attaches_read_only_fields():
    rec = {"kind": "prescreen", "status": "success",
           "execution_state": "succeeded", "evaluated": True}
    out = annotate(dict(rec))
    assert out["research_verdict_effective"] == "prescreen_passed"
    assert out["multifactor_admissible"] is True
    assert out["verdict_source"] == "derived_on_read"
    assert "research_verdict" not in out or out["research_verdict"] is None
