"""Validate each identifier in its own namespace using real registry bindings."""
import pytest

from certalpha import kb_indexer as kb
from certalpha.branch_memory import scope_key
from certalpha.evaluation_protocol import bind_protocol, content_hash, default_protocol_ref
from certalpha.orchestrator import OrchestratorConfig, protocol_hash
from certalpha.prescreen_options import resolve_options
from certalpha.run_fingerprint import build_run_certificate, summary
from test_memory_exclusions import pair, write_history


def bound_pair(tmp_path, preset="default"):
    row, snap = pair("allowed", 20)
    (tmp_path / "source.py").write_text("x = 1")
    (tmp_path / "panel.txt").write_text("synthetic")
    cert = build_run_certificate(tmp_path, tmp_path, {"test":1},
                                 code_scopes=["source.py"], data_scopes=["panel.txt"])
    fp = summary(cert)
    selection = resolve_options({"preset":preset, "rationale":"测试独立预筛政策"})
    b = bind_protocol(default_protocol_ref("prescreen"), universe_id="hs300", universe_type="point_in_time",
                      data_source="csmar", date_start="2020-02-01", date_end="2020-05-12",
                      code_hash=fp["code"], data_hash=fp["data"])
    b["runtime"]["prescreen_selection"] = selection
    b["binding_hash"] = content_hash({k:v for k,v in b.items() if k != "binding_hash"})
    cfg = OrchestratorConfig()
    cfg.evaluation_protocol_hash = b["protocol_hash"]
    cfg.prescreen_selection_hash = "" if selection["is_default_policy"] else selection["policy_hash"]
    short = protocol_hash(cfg)
    row.pop("fingerprints")
    snap["fingerprints"] = dict(fp, legacy_protocol_short=short,
                                protocol_name="workspace_prescreen",protocol_version="v2.7")
    snap["evaluation_protocol"] = b
    for item in (row, snap):
        item["protocol_hash"] = short
        item["research_memory"]["comparison"] = scope_key("csmar", "hs300", selection)
    return row, snap


@pytest.mark.parametrize("preset", ["default", "explore"])
def test_protocol_identifiers_are_not_interchangeable(tmp_path, preset):
    row, snap = bound_pair(tmp_path, preset)
    path = tmp_path / "history.jsonl"
    write_history(path, [(row,snap)])
    assert row["protocol_hash"] != snap["fingerprints"]["protocol"]
    assert kb.record_denial(row,snap) == ""
    observation, = kb.build_profile(history_path=path)["experiment_observations"]
    assert observation["context"]["protocol_hash"] == row["protocol_hash"]


@pytest.mark.parametrize("key, reason", [
    ("code_hash", "RUN_CODE_DRIFT"), ("data_hash", "RUN_DATA_DRIFT"),
    ("universe_id", "INCONSISTENT_DATA_SCOPE"), ("date_end", "INCONSISTENT_PROTOCOL_WINDOW"),
    ("binding_hash", "INVALID_PROTOCOL_BINDING"), ("protocol", "INVALID_RUN_FINGERPRINT"),
    ("policy", "INCONSISTENT_PROTOCOL"), ("short", "INCONSISTENT_PROTOCOL"),
    ("missing", "INVALID_PROTOCOL_BINDING"),
])
def test_drift_isolated_with_the_specific_reason(tmp_path, key, reason):
    row, snap = bound_pair(tmp_path)
    b = snap["evaluation_protocol"]
    if key == "binding_hash":
        b[key] = "bad"
    elif key == "protocol":
        snap["fingerprints"][key] = "0"*64
    elif key == "short":
        row["protocol_hash"] = "0"*16
    elif key == "missing":
        del snap["evaluation_protocol"]
    elif key == "policy":
        for item in row,snap:
            item["research_memory"]["comparison"]["policy"] = "0"*64
    else:
        b["runtime"][key] = {"date_end":"2020-05-03", "universe_id":"all"}.get(key, "0"*64)
        b["binding_hash"] = content_hash({k:v for k,v in b.items() if k != "binding_hash"})
    assert kb.record_denial(row, snap) == reason


def test_scope_and_time_bound_exclusion_counts_do_not_enter_cases(tmp_path):
    from certalpha.branch_memory import iteration_references
    row, snap = bound_pair(tmp_path)
    path = tmp_path / "history.jsonl"
    b = snap["evaluation_protocol"]
    b["runtime"]["code_hash"] = "0"*64
    b["binding_hash"] = content_hash({k:v for k,v in b.items() if k != "binding_hash"})
    write_history(path, [(row, snap)])
    for _ in range(2):
        preview = iteration_references(path, "csmar", "hs300")[2]
        assert preview["exclusions"] == {"RUN_CODE_DRIFT":1}
        assert not preview["cases"]
        assert "exclusions" not in iteration_references(path, "csmar", "zz1000")[2]
        assert "exclusions" not in iteration_references(path, "csmar", "hs300", asof="2020-05-11")[2]


def test_denial_cache_rechecks_content_even_when_size_and_mtime_match(tmp_path, monkeypatch):
    import os
    from unittest.mock import Mock
    row, snap = bound_pair(tmp_path)
    from copy import deepcopy
    good = deepcopy(snap)
    b = snap["evaluation_protocol"]
    b["runtime"]["data_hash"] = "0"*64
    b["binding_hash"] = content_hash({k:v for k,v in b.items() if k != "binding_hash"})
    path = tmp_path / "history.jsonl"
    report = tmp_path / row["runId"] / "report_snapshot.json"
    write_history(path, [(row, snap)])
    stat = report.stat()
    monkeypatch.setattr(kb, "_DENIALS", {})
    decode = Mock(wraps=kb._parse_snapshot)
    monkeypatch.setattr(kb, "_parse_snapshot", decode)
    for _ in range(2):
        assert kb.build_profile(history_path=path)["quarantined_observations"][0]["reason"] == "RUN_DATA_DRIFT"
    assert decode.call_count == 1
    write_history(path, [(row, good)])
    assert report.stat().st_size == stat.st_size
    os.utime(report, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert kb.build_profile(history_path=path)["experiment_observations"][0]["run_id"] == row["runId"]
    assert decode.call_count == 2
    row["evaluation_only"] = True
    write_history(path, [(row, good)])
    assert kb.build_profile(history_path=path)["quarantined_observations"][0]["reason"] == "EVALUATION_ONLY"
