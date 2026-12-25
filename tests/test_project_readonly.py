# -*- coding: utf-8 -*-
"""project_readonly 只读工具的最小合同测试。"""
import json
from pathlib import Path

from datetime import datetime

from certalpha.project_readonly import (find_factors, get_factor, get_data_manifest,
                                        search_project, read_project_source,
                                        get_runtime_evidence, _runtime_verdict)


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "accepted_factor_library").mkdir(parents=True)
    (root / "accepted_factor_library" / "index.json").write_text(json.dumps({
        "factors": [{"name": "vol_reversal", "expression": "rank(-ts_delta(close,5))"}]},
        ensure_ascii=False), encoding="utf-8")
    card = root / "external_factor_registry" / "source_cards"
    card.mkdir(parents=True)
    (card / "momentum.json").write_text(json.dumps({
        "name": "mom20", "expression": "rank(close/delay(close,20)-1)"}), encoding="utf-8")
    run = root / "certalpha_runs" / "expression_backtests" / "bt_1"
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"status": "COMPLETED", "stage": "完成"}),
                                     encoding="utf-8")
    (run / "request.json").write_text(json.dumps({
        "factors": [{"expression": "rank(volume)"}], "universe": "hs300"}), encoding="utf-8")
    (run / "result.json").write_text(json.dumps({"rank_ic": 0.03, "coverage": 0.91}),
                                    encoding="utf-8")
    (root / "certalpha").mkdir()
    (root / "certalpha" / "demo.py").write_text(
        "def turnover_ratio():\n    return 0.5  # 基于目标权重\n", encoding="utf-8")
    return root


def test_find_and_get_factor(tmp_path):
    root = _repo(tmp_path)
    out = json.loads(find_factors("vol_reversal", root=root))
    assert out["status"] == "ok"
    assert out["data"][0]["name"] == "vol_reversal"
    assert out["source"]

    miss = json.loads(find_factors("不存在的东西", root=root))
    assert miss["status"] == "not_found"
    assert miss["missing"]

    exact = json.loads(get_factor("mom20", root=root))
    assert exact["status"] == "ok"
    assert exact["data"][0]["expression"].startswith("rank(close")


def test_data_manifest(tmp_path):
    root = _repo(tmp_path)
    out = json.loads(get_data_manifest(root=root))
    assert out["status"] == "not_found"          # 未造清单目录 → 不得编造
    assert out["missing"]


def test_runtime_verdict_marks_stale_and_unknown():
    start = datetime(2026, 12, 6, 13, 27, 22)
    verdict = _runtime_verdict(start, [("old.py", datetime(2026, 12, 6, 12, 0)),
                                        ("new.py", datetime(2026, 12, 6, 14, 0))])
    assert verdict["fresh"] == ["old.py"]
    assert verdict["stale"] == ["new.py"]
    assert verdict["unknown"] == []
    assert _runtime_verdict(None, [("a.py", datetime(2026, 12, 6, 12, 0))])["unknown"] == ["a.py"]


def test_runtime_evidence_reports_missing_port(tmp_path):
    out = json.loads(get_runtime_evidence(59999, root=tmp_path))
    assert out["status"] == "not_found"
    assert out["missing"]


def test_search_and_read_source(tmp_path):
    root = _repo(tmp_path)
    hit = json.loads(search_project("turnover_ratio", root=root))
    assert hit["status"] == "ok"
    assert hit["data"][0]["path"].endswith("demo.py")

    read = json.loads(read_project_source("certalpha/demo.py", root=root))
    assert read["status"] == "ok"
    assert read["data"]["total_lines"] == 2

    escape = json.loads(read_project_source("../outside.py", root=root))
    assert escape["status"] == "error"

    bad_ext = json.loads(read_project_source("certalpha/demo.exe", root=root))
    assert bad_ext["status"] == "error"
