# -*- coding: utf-8 -*-
"""收盘后自动推进：到点判断、结果记录与拒绝原因留痕。"""
from __future__ import annotations

import json
from datetime import datetime

import certalpha.paper_auto_advance as pa
from certalpha.paper_trading import PaperTrading


def test_run_once_records_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "STATE_PATH", tmp_path / "state.json")
    sched = pa.PaperAdvanceScheduler(at="15:40")

    class Store:
        def listing(self):
            return [
                {"id": "a1", "name": "甲", "status": "WAITING_DATA"},
                {"id": "a2", "name": "乙", "status": "OBSERVING"},
                {"id": "a3", "name": "丙", "status": "PAUSED"},
                {"id": "a4", "name": "丁", "status": "BLOCKED_CODE_DRIFT"},
            ]

    def advance(ident):
        if ident == "a2":
            raise ValueError("LIMIT_STATE_UNKNOWN: 2026-11-06")
        return {"advanced": 3}

    st = sched.run_once(store=Store(), advance=advance)
    by_id = {r["id"]: r for r in st["results"]}
    assert by_id["a1"]["outcome"] == "ADVANCED"
    assert by_id["a1"]["advanced"] == 3
    assert by_id["a2"]["outcome"] == "REJECTED"
    assert "LIMIT_STATE_UNKNOWN" in by_id["a2"]["reason"]
    assert by_id["a3"]["outcome"] == "SKIPPED"
    assert by_id["a3"]["reason"] == "账户已暂停"
    assert by_id["a4"]["outcome"] == "SKIPPED"
    assert "代码版本已变" in by_id["a4"]["reason"]
    assert st["last_run_date"] == datetime.now().astimezone().date().isoformat()
    on_disk = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert len(on_disk["results"]) == 4


def test_run_once_zero_days_is_no_new_data(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "STATE_PATH", tmp_path / "state.json")
    sched = pa.PaperAdvanceScheduler()

    class Store:
        def listing(self):
            return [{"id": "a1", "name": "甲", "status": "OBSERVING"}]

    st = sched.run_once(store=Store(), advance=lambda ident: {"advanced": 0})
    assert st["results"][0]["outcome"] == "NO_NEW_DATA"


def test_due_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "STATE_PATH", tmp_path / "s.json")
    s = pa.PaperAdvanceScheduler(at="15:40")
    assert s._due(datetime(2026, 12, 2, 15, 0)) is False   # 未到点
    assert s._due(datetime(2026, 12, 2, 15, 45)) is True   # 工作日收盘后
    assert s._due(datetime(2026, 12, 5, 16, 0)) is False   # 周六
    monkeypatch.setattr(pa, "_now", lambda: datetime(2026, 12, 2, 16, 30))
    s.run_once(store=type("S", (), {"listing": lambda self: []})(),
               advance=lambda ident: {"advanced": 0})
    assert s._due(datetime(2026, 12, 2, 16, 30)) is False  # 当天已跑过


def test_fingerprint_covers_only_result_code(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    import certalpha.paper_trading as pt

    src = Path(pt.__file__).parent
    pkg = tmp_path / "certalpha"
    pkg.mkdir()
    for name in pt.CODE_FILES:
        shutil.copy(src / name, pkg / name)
    monkeypatch.setattr(pt, "ROOT", tmp_path)
    base = pt.fingerprint()
    (pkg / "paper_auto_advance.py").write_text("x=1", encoding="utf-8")
    assert pt.fingerprint() == base
    (pkg / "paper_trading.py").write_text("x=2", encoding="utf-8")
    assert pt.fingerprint() != base


def test_last_attempt_reads_latest_audit(tmp_path):
    store = PaperTrading(tmp_path / "p.sqlite3")
    with store.db() as db:
        store.audit(db, "x", "ADVANCE_REJECTED", "boom")
        store.audit(db, "x", "ADVANCE", "2")
    assert store.last_attempt("x")["action"] == "ADVANCE"
    assert store.last_attempt("x")["detail"] == "2"
